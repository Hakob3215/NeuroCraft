package com.neurocraft.lockstep;

import com.google.gson.*;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;

import java.io.*;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Synchronous localhost TCP JSON-lines RPC bridge between Python batched PPO trainer
 * and the zero-sleep Mojang 1.20.4 Fabric server thread.
 */
public class LockstepBridge {
    private static final LockstepBridge INSTANCE = new LockstepBridge();
    private static volatile boolean enabled = false;
    private static volatile int port = 25600;

    private ServerSocket serverSocket;
    private Socket clientSocket;
    private BufferedReader reader;
    private BufferedWriter writer;

    private ArenaManager arenaManager;
    private boolean stepPending = false;
    private int ticksRemainingInChunk = 0;
    private int currentTickInChunk = 0;
    private double[][][] pendingActions; // [arena][tick][10]

    private LockstepBridge() {}

    public static LockstepBridge getInstance() {
        return INSTANCE;
    }

    public static void configure(boolean isEnabled, int listenPort) {
        enabled = isEnabled;
        port = listenPort;
    }

    public static boolean isLockstepEnabled() {
        return enabled;
    }

    public void onServerReady(MinecraftServer server) {
        this.arenaManager = new ArenaManager(server);
        try {
            this.serverSocket = new ServerSocket(port, 4, InetAddress.getByName("127.0.0.1"));
            LockstepMod.LOGGER.info("[NeuroCraft Lockstep] READY on 127.0.0.1:{} (waiting for Python trainer)", port);
        } catch (IOException e) {
            LockstepMod.LOGGER.error("[NeuroCraft Lockstep] Failed to bind port {}", port, e);
            server.halt(false);
        }
    }

    private void ensureClientConnected() throws IOException {
        if (clientSocket != null && !clientSocket.isClosed()) return;
        clientSocket = serverSocket.accept();
        clientSocket.setTcpNoDelay(true);
        reader = new BufferedReader(new InputStreamReader(clientSocket.getInputStream(), StandardCharsets.UTF_8), 65536);
        writer = new BufferedWriter(new OutputStreamWriter(clientSocket.getOutputStream(), StandardCharsets.UTF_8), 65536);
        LockstepMod.LOGGER.info("[NeuroCraft Lockstep] Python trainer connected!");
    }

    public void onLockstepBarrier(MinecraftServer server) {
        if (serverSocket == null || !server.isRunning()) return;

        // Mid-chunk: return immediately with zero sleep so next tick executes at 100% CPU speed
        if (ticksRemainingInChunk > 0) {
            return;
        }

        try {
            ensureClientConnected();

            // If we just finished an 8-tick STEP chunk, send observations + rewards back to Python
            if (stepPending) {
                stepPending = false;
                sendStepResponse(server);
            }

            // Block for next command from Python until we receive STEP or SHUTDOWN
            while (server.isRunning()) {
                String line = reader.readLine();
                if (line == null) {
                    LockstepMod.LOGGER.info("[NeuroCraft Lockstep] Client disconnected; shutting down server.");
                    server.halt(false);
                    return;
                }
                JsonObject req = JsonParser.parseString(line).getAsJsonObject();
                String cmd = req.get("cmd").getAsString();

                if ("INIT".equals(cmd)) {
                    JsonArray arr = req.getAsJsonArray("arenas");
                    List<String> types = new ArrayList<>();
                    for (JsonElement el : arr) types.add(el.getAsString());
                    arenaManager.initArenas(types);
                    sendObsOnlyResponse(server, "OK");
                } else if ("RESET".equals(cmd)) {
                    JsonArray ids = req.getAsJsonArray("arena_ids");
                    JsonArray types = req.has("arena_types") ? req.getAsJsonArray("arena_types") : null;
                    for (int i = 0; i < ids.size(); i++) {
                        int aid = ids.get(i).getAsInt();
                        String atype = (types != null && i < types.size())
                            ? types.get(i).getAsString()
                            : arenaManager.getArenas().get(aid).arenaType;
                        arenaManager.resetArena(aid, atype);
                    }
                    sendObsOnlyResponse(server, "OK");
                } else if ("STEP".equals(cmd)) {
                    JsonArray actionsArr = req.getAsJsonArray("actions");
                    int n = actionsArr.size();
                    int ticks = req.has("ticks") ? req.get("ticks").getAsInt() : 8;
                    pendingActions = new double[n][ticks][10];
                    for (int i = 0; i < n; i++) {
                        JsonArray chunk = actionsArr.get(i).getAsJsonArray();
                        for (int t = 0; t < Math.min(ticks, chunk.size()); t++) {
                            JsonArray step = chunk.get(t).getAsJsonArray();
                            for (int k = 0; k < Math.min(10, step.size()); k++) {
                                pendingActions[i][t][k] = step.get(k).getAsDouble();
                            }
                        }
                    }
                    for (ArenaManager.ArenaSlot slot : arenaManager.getArenas()) {
                        slot.bot.resetChunkCounters();
                        slot.bot.captureTick0AimFrame();
                    }
                    currentTickInChunk = 0;
                    ticksRemainingInChunk = ticks;
                    stepPending = true;
                    return; // Release server thread to execute `ticks` zero-sleep Mojang ticks!
                } else if ("SHUTDOWN".equals(cmd)) {
                    sendSimpleOk("SHUTDOWN");
                    closeQuietly();
                    server.halt(false);
                    return;
                }
            }
        } catch (Exception e) {
            LockstepMod.LOGGER.error("[NeuroCraft Lockstep] Bridge error", e);
            closeQuietly();
            server.halt(false);
        }
    }

    public void onPreTick(MinecraftServer server) {
        if (!stepPending || ticksRemainingInChunk <= 0 || pendingActions == null) return;
        List<ArenaManager.ArenaSlot> arenas = arenaManager.getArenas();
        int t = currentTickInChunk;
        for (int i = 0; i < Math.min(arenas.size(), pendingActions.length); i++) {
            ArenaManager.ArenaSlot slot = arenas.get(i);
            if (slot.done) continue;
            double[] a = pendingActions[i][t];
            slot.bot.applyMotorStepAndTick(
                a[0], a[1], a[2], a[3],
                a[4] >= 0.5, a[5] >= 0.5, a[6] >= 0.5,
                a[7] >= 0.5, a[8] >= 0.5, a[9] >= 0.5
            );
        }
    }

    public void onPostTick(MinecraftServer server) {
        if (!stepPending || ticksRemainingInChunk <= 0) return;
        currentTickInChunk++;
        ticksRemainingInChunk--;
    }

    private void sendObsOnlyResponse(MinecraftServer server, String status) throws IOException {
        JsonObject resp = new JsonObject();
        resp.addProperty("status", status);
        resp.add("obs", encodeAllArenas(server.overworld(), false));
        writer.write(resp.toString());
        writer.newLine();
        writer.flush();
    }

    private void sendStepResponse(MinecraftServer server) throws IOException {
        JsonObject resp = new JsonObject();
        resp.addProperty("status", "OK");
        resp.add("obs", encodeAllArenas(server.overworld(), true));
        writer.write(resp.toString());
        writer.newLine();
        writer.flush();
    }

    private void sendSimpleOk(String status) throws IOException {
        JsonObject resp = new JsonObject();
        resp.addProperty("status", status);
        writer.write(resp.toString());
        writer.newLine();
        writer.flush();
    }

    private JsonArray encodeAllArenas(ServerLevel level, boolean evaluateReward) {
        JsonArray arr = new JsonArray();
        for (ArenaManager.ArenaSlot slot : arenaManager.getArenas()) {
            double reward = evaluateReward ? arenaManager.evaluateChunkAndUpdateDone(slot) : 0.0;
            JsonObject o = new JsonObject();
            o.addProperty("arena_id", slot.id);
            o.addProperty("arena_type", slot.arenaType);
            o.addProperty("tool_name", slot.toolName);
            o.addProperty("reward", Math.round(reward * 10000.0) / 10000.0);
            o.addProperty("done", slot.done);
            o.addProperty("passed", slot.passed);
            o.addProperty("damage_dealt", slot.bot.chunkDamageDealt);
            o.addProperty("blocks_placed", slot.bot.chunkBlocksPlaced);

            float[] proprio = StateEncoder.extractProprioception(level, slot.bot, slot.goalPos);
            JsonArray pArr = new JsonArray(24);
            for (float fv : proprio) pArr.add(fv);
            o.add("proprio24", pArr);

            int[] vox = StateEncoder.extractLocalVoxels(level, slot.bot);
            JsonArray vArr = new JsonArray(3375);
            for (int iv : vox) vArr.add(iv);
            o.add("voxels", vArr);

            float[][] radar = StateEncoder.extractEntityRadar(level, slot.bot);
            JsonArray rArr = new JsonArray(16);
            for (int i = 0; i < 16; i++) {
                JsonArray row = new JsonArray(12);
                for (int j = 0; j < 12; j++) row.add(radar[i][j]);
                rArr.add(row);
            }
            o.add("entities", rArr);
            arr.add(o);
        }
        return arr;
    }

    private void closeQuietly() {
        try { if (clientSocket != null) clientSocket.close(); } catch (Exception ignored) {}
        try { if (serverSocket != null) serverSocket.close(); } catch (Exception ignored) {}
    }
}
