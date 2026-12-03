package com.neurocraft.lockstep;

import com.google.gson.*;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;

import java.io.*;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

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
    private SurvivalManager survivalManager;
    private boolean survivalMode = false;
    private boolean stepPending = false;
    private int ticksRemainingInChunk = 0;
    private int currentTickInChunk = 0;
    private double[][][] pendingActions; // [slot][tick][10 or 12]
    private boolean recordFrames = false;
    private List<List<JsonObject>> chunkTickFrames = null;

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
        this.survivalManager = new SurvivalManager(server);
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
                    survivalMode = false;
                    JsonArray arr = req.getAsJsonArray("arenas");
                    List<String> types = new ArrayList<>();
                    for (JsonElement el : arr) types.add(el.getAsString());
                    List<Integer> diffs = null;
                    if (req.has("arena_difficulties") && req.get("arena_difficulties").isJsonArray()) {
                        diffs = new ArrayList<>();
                        for (JsonElement el : req.getAsJsonArray("arena_difficulties")) diffs.add(el.getAsInt());
                    }
                    arenaManager.initArenas(types, diffs);
                    sendObsOnlyResponse(server, "OK");
                } else if ("RESET".equals(cmd)) {
                    JsonArray ids = req.getAsJsonArray("arena_ids");
                    JsonArray types = req.has("arena_types") ? req.getAsJsonArray("arena_types") : null;
                    JsonArray diffs = req.has("arena_difficulties") && req.get("arena_difficulties").isJsonArray()
                        ? req.getAsJsonArray("arena_difficulties")
                        : null;
                    for (int i = 0; i < ids.size(); i++) {
                        int aid = ids.get(i).getAsInt();
                        String atype = (types != null && i < types.size())
                            ? types.get(i).getAsString()
                            : arenaManager.getArenas().get(aid).arenaType;
                        int adiff = (diffs != null && i < diffs.size())
                            ? diffs.get(i).getAsInt()
                            : arenaManager.getArenas().get(aid).difficulty;
                        arenaManager.resetArena(aid, atype, adiff);
                    }
                    sendObsOnlyResponse(server, "OK");
                } else if ("STEP".equals(cmd)) {
                    survivalMode = false;
                    JsonArray actionsArr = req.getAsJsonArray("actions");
                    int n = actionsArr.size();
                    int ticks = req.has("ticks") ? req.get("ticks").getAsInt() : 1;
                    pendingActions = parsePendingActions(actionsArr, n, ticks, 12);
                    recordFrames = req.has("record") && req.get("record").getAsBoolean();
                    initChunkTickBuffers(n, ticks);
                    for (ArenaManager.ArenaSlot slot : arenaManager.getArenas()) {
                        slot.bot.resetChunkCounters();
                    }
                    currentTickInChunk = 0;
                    ticksRemainingInChunk = ticks;
                    stepPending = true;
                    return; // Release server thread to execute `ticks` zero-sleep Mojang ticks!
                } else if ("INIT_SURVIVAL".equals(cmd)) {
                    survivalMode = true;
                    int numBots = req.has("num_bots") ? req.get("num_bots").getAsInt() : 8;
                    int stallChunks = req.has("stall_chunks") ? req.get("stall_chunks").getAsInt() : SurvivalManager.DEFAULT_STALL_CHUNKS;
                    List<String> goals = new ArrayList<>();
                    if (req.has("macro_goals")) {
                        for (JsonElement el : req.getAsJsonArray("macro_goals")) goals.add(el.getAsString());
                    }
                    survivalManager.initBots(numBots, goals, stallChunks);
                    sendObsOnlyResponse(server, "OK");
                } else if ("RESET_SURVIVAL".equals(cmd)) {
                    JsonArray ids = req.getAsJsonArray("bot_ids");
                    JsonArray goals = req.has("macro_goals") ? req.getAsJsonArray("macro_goals") : null;
                    for (int i = 0; i < ids.size(); i++) {
                        int bid = ids.get(i).getAsInt();
                        String goal = (goals != null && i < goals.size())
                            ? goals.get(i).getAsString()
                            : survivalManager.getSlots().get(bid).macroGoal;
                        survivalManager.resetBot(bid, goal);
                    }
                    sendObsOnlyResponse(server, "OK");
                } else if ("STEP_SURVIVAL".equals(cmd)) {
                    survivalMode = true;
                    JsonArray actionsArr = req.getAsJsonArray("actions");
                    int n = actionsArr.size();
                    int ticks = req.has("ticks") ? req.get("ticks").getAsInt() : 1;
                    pendingActions = parsePendingActions(actionsArr, n, ticks, 12);
                    recordFrames = req.has("record") && req.get("record").getAsBoolean();
                    initChunkTickBuffers(n, ticks);
                    for (SurvivalManager.SurvivalSlot slot : survivalManager.getSlots()) {
                        slot.bot.resetChunkCounters();
                    }
                    currentTickInChunk = 0;
                    ticksRemainingInChunk = ticks;
                    stepPending = true;
                    return;
                } else if ("TOOL_SURVIVAL".equals(cmd)) {
                    int botId = req.get("bot_id").getAsInt();
                    String toolName = req.get("tool_name").getAsString();
                    String targetItem = req.has("target_item") ? req.get("target_item").getAsString() : "";
                    String result = survivalManager.getSlots().get(botId).bot.executeGuiTool(toolName, targetItem);
                    JsonObject resp = new JsonObject();
                    resp.addProperty("status", "OK");
                    resp.addProperty("result", result);
                    writer.write(resp.toString());
                    writer.newLine();
                    writer.flush();
                } else if ("SNAPSHOT".equals(cmd)) {
                    int slotId = req.has("slot_id") ? req.get("slot_id").getAsInt() : 0;
                    int radius = req.has("radius") ? req.get("radius").getAsInt() : 22;
                    int yMin = req.has("y_min") ? req.get("y_min").getAsInt() : -8;
                    int yMax = req.has("y_max") ? req.get("y_max").getAsInt() : 18;
                    LockstepBotActor bot = survivalMode
                        ? survivalManager.getSlots().get(slotId).bot
                        : arenaManager.getArenas().get(slotId).bot;
                    JsonObject resp = encodeWorldSnapshot(server.overworld(), bot, radius, yMin, yMax);
                    writer.write(resp.toString());
                    writer.newLine();
                    writer.flush();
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

    private static double[][][] parsePendingActions(JsonArray actionsArr, int n, int ticks, int width) {
        double[][][] out = new double[n][ticks][width];
        for (int i = 0; i < n; i++) {
            JsonArray slotArr = actionsArr.get(i).getAsJsonArray();
            if (slotArr.size() > 0 && slotArr.get(0).isJsonPrimitive()) {
                // Fast 1-tick flat format: [dyaw, dpitch, mx, mz, jump, sprint, sneak, attack, use_item, dig, drop, hotbar]
                for (int k = 0; k < Math.min(width, slotArr.size()); k++) {
                    out[i][0][k] = slotArr.get(k).getAsDouble();
                }
                if (slotArr.size() < 12) out[i][0][11] = -1.0;
            } else {
                for (int t = 0; t < Math.min(ticks, slotArr.size()); t++) {
                    JsonArray step = slotArr.get(t).getAsJsonArray();
                    for (int k = 0; k < Math.min(width, step.size()); k++) {
                        out[i][t][k] = step.get(k).getAsDouble();
                    }
                    if (step.size() < 12) out[i][t][11] = -1.0;
                }
            }
        }
        return out;
    }

    public void onPreTick(MinecraftServer server) {
        if (!stepPending || ticksRemainingInChunk <= 0 || pendingActions == null) return;
        int t = currentTickInChunk;
        if (survivalMode) {
            List<SurvivalManager.SurvivalSlot> slots = survivalManager.getSlots();
            for (int i = 0; i < Math.min(slots.size(), pendingActions.length); i++) {
                SurvivalManager.SurvivalSlot slot = slots.get(i);
                if (slot.done) continue;
                double[] a = pendingActions[i][t];
                boolean digBlock = a.length > 9 && a[9] >= 0.5;
                boolean dropItem = a.length > 10 && a[10] >= 0.5;
                int hotbarCmd = a.length > 11 ? (int) Math.round(a[11]) : -1;
                slot.bot.applyMotorStepAndTick(
                    a[0], a[1], a[2], a[3],
                    a[4] >= 0.5, a[5] >= 0.5, a[6] >= 0.5,
                    a[7] >= 0.5, a[8] >= 0.5,
                    digBlock, dropItem, hotbarCmd
                );
            }
            return;
        }
        List<ArenaManager.ArenaSlot> arenas = arenaManager.getArenas();
        for (int i = 0; i < Math.min(arenas.size(), pendingActions.length); i++) {
            ArenaManager.ArenaSlot slot = arenas.get(i);
            if (slot.done) continue;
            double[] a = pendingActions[i][t];
            boolean digBlock = a.length > 9 && a[9] >= 0.5;
            boolean dropItem = a.length > 10 && a[10] >= 0.5;
            int hotbarCmd = a.length > 11 ? (int) Math.round(a[11]) : -1;
            slot.bot.applyMotorStepAndTick(
                a[0], a[1], a[2], a[3],
                a[4] >= 0.5, a[5] >= 0.5, a[6] >= 0.5,
                a[7] >= 0.5, a[8] >= 0.5,
                digBlock, dropItem, hotbarCmd
            );
        }
    }

    public void onPostTick(MinecraftServer server) {
        if (!stepPending || ticksRemainingInChunk <= 0) return;
        if (recordFrames && chunkTickFrames != null && pendingActions != null) {
            int t = currentTickInChunk;
            ServerLevel level = server.overworld();
            if (survivalMode) {
                List<SurvivalManager.SurvivalSlot> slots = survivalManager.getSlots();
                for (int i = 0; i < Math.min(slots.size(), chunkTickFrames.size()); i++) {
                    SurvivalManager.SurvivalSlot slot = slots.get(i);
                    double[] a = (i < pendingActions.length && t < pendingActions[i].length) ? pendingActions[i][t] : null;
                    chunkTickFrames.get(i).add(captureTickFrame(level, slot.bot, a));
                }
            } else {
                List<ArenaManager.ArenaSlot> arenas = arenaManager.getArenas();
                for (int i = 0; i < Math.min(arenas.size(), chunkTickFrames.size()); i++) {
                    ArenaManager.ArenaSlot slot = arenas.get(i);
                    double[] a = (i < pendingActions.length && t < pendingActions[i].length) ? pendingActions[i][t] : null;
                    chunkTickFrames.get(i).add(captureTickFrame(level, slot.bot, a));
                }
            }
        }
        currentTickInChunk++;
        ticksRemainingInChunk--;
    }

    private void initChunkTickBuffers(int n, int ticks) {
        if (!recordFrames) {
            chunkTickFrames = null;
            return;
        }
        chunkTickFrames = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            chunkTickFrames.add(new ArrayList<>(ticks));
        }
    }

    private static double r3(double v) { return Math.round(v * 1000.0) / 1000.0; }
    private static double r2(double v) { return Math.round(v * 100.0) / 100.0; }
    private static double r1(double v) { return Math.round(v * 10.0) / 10.0; }

    private static String itemPath(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return "";
        ResourceLocation k = BuiltInRegistries.ITEM.getKey(stack.getItem());
        return k != null ? k.getPath().toLowerCase(Locale.ROOT) : "";
    }

    private static JsonArray encodeLivingEquip(LivingEntity le, boolean includeMainHand) {
        String mh = includeMainHand ? itemPath(le.getItemBySlot(EquipmentSlot.MAINHAND)) : "";
        String oh = itemPath(le.getItemBySlot(EquipmentSlot.OFFHAND));
        String hd = itemPath(le.getItemBySlot(EquipmentSlot.HEAD));
        String ch = itemPath(le.getItemBySlot(EquipmentSlot.CHEST));
        String lg = itemPath(le.getItemBySlot(EquipmentSlot.LEGS));
        String ft = itemPath(le.getItemBySlot(EquipmentSlot.FEET));
        if (mh.isEmpty() && oh.isEmpty() && hd.isEmpty() && ch.isEmpty() && lg.isEmpty() && ft.isEmpty()) {
            return null;
        }
        JsonArray arr = new JsonArray(includeMainHand ? 6 : 5);
        if (includeMainHand) arr.add(mh);
        arr.add(oh); arr.add(hd); arr.add(ch); arr.add(lg); arr.add(ft);
        return arr;
    }

    private static JsonObject captureTickFrame(ServerLevel level, LockstepBotActor bot, double[] action) {
        JsonObject f = new JsonObject();
        int flags = 0;
        if (bot.isCrouching() || (action != null && action.length > 6 && action[6] >= 0.5)) flags |= 1;
        if (bot.isSprinting() || (action != null && action.length > 5 && action[5] >= 0.5)) flags |= 2;
        if (action != null && action.length > 7 && action[7] >= 0.5) flags |= 4;
        if (action != null && action.length > 8 && action[8] >= 0.5) flags |= 8;
        if (action != null && action.length > 10 && action[10] >= 0.5) flags |= 16;
        if (bot.onGround()) flags |= 32;
        if (bot.isUsingItem()) flags |= 64;

        String held = itemPath(bot.getMainHandItem());

        JsonArray b = new JsonArray(10);
        b.add(r3(bot.getX()));
        b.add(r3(bot.getY()));
        b.add(r3(bot.getZ()));
        b.add(r2(bot.getYRot()));
        b.add(r2(bot.getXRot()));
        b.add(r1(bot.getHealth()));
        b.add(bot.getFoodData().getFoodLevel());
        b.add(flags);
        b.add(held);
        JsonArray botEq = encodeLivingEquip(bot, false);
        if (botEq != null) b.add(botEq);
        f.add("b", b);

        AABB box = bot.getBoundingBox().inflate(22.0, 12.0, 22.0);
        List<Entity> nearby = level.getEntities(bot, box, e -> e.isAlive() && e != bot);
        nearby.sort((a, c) -> Double.compare(a.distanceToSqr(bot), c.distanceToSqr(bot)));
        JsonArray ents = new JsonArray();
        int cap = Math.min(16, nearby.size());
        for (int i = 0; i < cap; i++) {
            Entity e = nearby.get(i);
            ResourceLocation ek = BuiltInRegistries.ENTITY_TYPE.getKey(e.getType());
            String etype = ek != null ? ek.getPath().toLowerCase(Locale.ROOT) : "entity";
            double hp = 0.0, maxHp = 0.0;
            JsonArray eq = null;
            if (e instanceof LivingEntity le) {
                hp = le.getHealth();
                maxHp = le.getMaxHealth();
                eq = encodeLivingEquip(le, true);
            }
            double fuse = (e instanceof Creeper cr) ? cr.getSwelling(0.0f) : 0.0;
            JsonArray row = new JsonArray(10);
            row.add(e.getId());
            row.add(etype);
            row.add(r3(e.getX()));
            row.add(r3(e.getY()));
            row.add(r3(e.getZ()));
            row.add(r2(e.getYRot()));
            row.add(r1(hp));
            row.add(r1(maxHp));
            row.add(r2(fuse));
            if (eq != null) row.add(eq);
            ents.add(row);
        }
        f.add("e", ents);
        return f;
    }

    private void sendObsOnlyResponse(MinecraftServer server, String status) throws IOException {
        JsonObject resp = new JsonObject();
        resp.addProperty("status", status);
        resp.add("obs", survivalMode ? encodeAllSurvival(server.overworld(), false) : encodeAllArenas(server.overworld(), false));
        writer.write(resp.toString());
        writer.newLine();
        writer.flush();
    }

    private void sendStepResponse(MinecraftServer server) throws IOException {
        JsonObject resp = new JsonObject();
        resp.addProperty("status", "OK");
        resp.add("obs", survivalMode ? encodeAllSurvival(server.overworld(), true) : encodeAllArenas(server.overworld(), true));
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

    private static net.minecraft.world.phys.Vec3 resolveGoalTargetPos(ServerLevel level, LockstepBotActor bot, net.minecraft.world.phys.Vec3 explicitGoalPos) {
        if (explicitGoalPos != null) return explicitGoalPos;
        AABB search = bot.getBoundingBox().inflate(24.0);
        List<LivingEntity> mobs = level.getEntitiesOfClass(
            LivingEntity.class,
            search,
            e -> e != bot && e.isAlive() && !(e instanceof LockstepBotActor)
        );
        LivingEntity nearest = null;
        double bestD = Double.MAX_VALUE;
        for (LivingEntity m : mobs) {
            double d = m.distanceToSqr(bot);
            if (d < bestD) {
                bestD = d;
                nearest = m;
            }
        }
        return nearest != null ? nearest.position() : null;
    }

    private static void appendSensoryFields(
        JsonObject o,
        ServerLevel level,
        LockstepBotActor bot,
        String skillType,
        String targetName,
        net.minecraft.world.phys.Vec3 explicitGoalPos
    ) {
        JsonArray posArr = new JsonArray(3);
        posArr.add(r3(bot.getX()));
        posArr.add(r3(bot.getY()));
        posArr.add(r3(bot.getZ()));
        o.add("bot_pos", posArr);

        net.minecraft.world.phys.Vec3 resolvedGoalPos = resolveGoalTargetPos(level, bot, explicitGoalPos);
        JsonObject goalSpec = StateEncoder.buildGoalSpecJson(skillType, targetName, bot.position(), resolvedGoalPos);
        o.add("goal_spec", goalSpec);
        int targetBlockId = goalSpec.get("target_block_id").getAsInt();

        float[] proprio = StateEncoder.extractProprioception20(level, bot, targetBlockId);
        JsonArray pArr = new JsonArray(20);
        for (float fv : proprio) pArr.add(fv);
        o.add("proprio20", pArr);

        int[] vox = StateEncoder.extractLocalVoxels(level, bot);
        o.addProperty("voxels_b64", StateEncoder.encodeVoxelsU16Base64(vox));

        float[][] radar = StateEncoder.extractEntityRadar(level, bot);
        JsonArray rArr = new JsonArray(16);
        for (int i = 0; i < 16; i++) {
            JsonArray row = new JsonArray(12);
            for (int j = 0; j < 12; j++) row.add(radar[i][j]);
            rArr.add(row);
        }
        o.add("entities", rArr);
    }

    private JsonArray encodeAllArenas(ServerLevel level, boolean evaluateReward) {
        JsonArray arr = new JsonArray();
        List<ArenaManager.ArenaSlot> slots = arenaManager.getArenas();
        for (int i = 0; i < slots.size(); i++) {
            ArenaManager.ArenaSlot slot = slots.get(i);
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
            appendSensoryFields(o, level, slot.bot, slot.goalSkillType, slot.goalTargetName, slot.goalPos);
            if (evaluateReward && recordFrames && chunkTickFrames != null && i < chunkTickFrames.size()) {
                JsonArray tf = new JsonArray();
                for (JsonObject fr : chunkTickFrames.get(i)) tf.add(fr);
                o.add("tick_frames", tf);
            }
            arr.add(o);
        }
        if (evaluateReward) {
            chunkTickFrames = null;
            recordFrames = false;
        }
        return arr;
    }

    private JsonArray encodeAllSurvival(ServerLevel level, boolean evaluateReward) {
        JsonArray arr = new JsonArray();
        List<SurvivalManager.SurvivalSlot> slots = survivalManager.getSlots();
        for (int i = 0; i < slots.size(); i++) {
            SurvivalManager.SurvivalSlot slot = slots.get(i);
            double reward = evaluateReward ? survivalManager.evaluateChunkAndUpdateDone(slot) : 0.0;
            JsonObject o = new JsonObject();
            o.addProperty("bot_id", slot.id);
            o.addProperty("arena_type", "open_world_survival");
            o.addProperty("tool_name", "gather_resource");
            o.addProperty("reward", Math.round(reward * 10000.0) / 10000.0);
            o.addProperty("done", slot.done);
            o.addProperty("passed", slot.passed);
            o.addProperty("damage_dealt", slot.bot.chunkDamageDealt);
            o.addProperty("blocks_placed", slot.bot.chunkBlocksPlaced);
            o.addProperty("blocks_mined", slot.bot.chunkBlocksMined);
            o.add("survival", survivalManager.encodeSurvivalSummary(slot));
            appendSensoryFields(o, level, slot.bot, "explore", null, null);
            if (evaluateReward && recordFrames && chunkTickFrames != null && i < chunkTickFrames.size()) {
                JsonArray tf = new JsonArray();
                for (JsonObject fr : chunkTickFrames.get(i)) tf.add(fr);
                o.add("tick_frames", tf);
            }
            arr.add(o);
        }
        if (evaluateReward) {
            chunkTickFrames = null;
            recordFrames = false;
        }
        return arr;
    }

    private static JsonObject encodeWorldSnapshot(ServerLevel level, LockstepBotActor bot, int radius, int yMin, int yMax) {
        int bx = (int) Math.floor(bot.getX());
        int by = (int) Math.floor(bot.getY());
        int bz = (int) Math.floor(bot.getZ());

        Map<String, Integer> paletteMap = new HashMap<>();
        JsonArray paletteArr = new JsonArray();
        paletteArr.add("air");
        JsonArray blocksArr = new JsonArray();

        BlockPos.MutableBlockPos p = new BlockPos.MutableBlockPos();
        BlockPos.MutableBlockPos np = new BlockPos.MutableBlockPos();
        int[][] dirs = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};

        for (int dy = yMin; dy <= yMax; dy++) {
            int wy = by + dy;
            for (int dz = -radius; dz <= radius; dz++) {
                int wz = bz + dz;
                for (int dx = -radius; dx <= radius; dx++) {
                    int wx = bx + dx;
                    p.set(wx, wy, wz);
                    BlockState st = level.getBlockState(p);
                    if (st.isAir()) continue;

                    // Cull completely occluded opaque underground blocks
                    if (st.canOcclude()) {
                        boolean exposed = false;
                        for (int[] d : dirs) {
                            np.set(wx + d[0], wy + d[1], wz + d[2]);
                            if (!level.getBlockState(np).canOcclude()) {
                                exposed = true;
                                break;
                            }
                        }
                        if (!exposed) continue;
                    }

                    ResourceLocation key = BuiltInRegistries.BLOCK.getKey(st.getBlock());
                    String name = key != null ? key.getPath().toLowerCase(Locale.ROOT) : "stone";
                    Integer pid = paletteMap.get(name);
                    if (pid == null) {
                        pid = paletteArr.size();
                        paletteMap.put(name, pid);
                        paletteArr.add(name);
                    }
                    JsonArray row = new JsonArray(4);
                    row.add(dx);
                    row.add(dy);
                    row.add(dz);
                    row.add(pid);
                    blocksArr.add(row);
                }
            }
        }

        JsonObject resp = new JsonObject();
        resp.addProperty("status", "OK");
        JsonArray anc = new JsonArray(3);
        anc.add(bx); anc.add(by); anc.add(bz);
        resp.add("anchor", anc);
        resp.add("palette", paletteArr);
        resp.add("blocks", blocksArr);
        return resp;
    }

    private void closeQuietly() {
        try { if (clientSocket != null) clientSocket.close(); } catch (Exception ignored) {}
        try { if (serverSocket != null) serverSocket.close(); } catch (Exception ignored) {}
    }
}
