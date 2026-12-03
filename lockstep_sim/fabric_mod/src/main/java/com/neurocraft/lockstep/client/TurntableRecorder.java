package com.neurocraft.lockstep.client;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.authlib.GameProfile;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.pipeline.TextureTarget;
import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.RemotePlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.Difficulty;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.client.CameraType;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import net.minecraft.world.level.levelgen.presets.WorldPresets;

import java.io.BufferedOutputStream;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.zip.GZIPInputStream;

/**
 * Automated Minecraft 1.20.4 client renderer that loads recorded Lockstep episodes
 * inside a flat singleplayer world and captures:
 *   1. A 4x4 16-angle 360-degree turntable orbit video (<id>_orbit.mp4, 2560x1440 = 16 x 640x360)
 *   2. A crisp 1280x720 1st-person POV video (<id>_pov.mp4)
 *   3. A synced <id>.telemetry.json sidecar for the browser Neural Inspector HUD.
 */
public final class TurntableRecorder {
    private static final int NUM_ANGLES = 16;
    private static final int GRID_COLS = 4;
    private static final int TILE_W = 640;
    private static final int TILE_H = 360;
    private static final int ORBIT_W = TILE_W * GRID_COLS; // 2560
    private static final int ORBIT_H = TILE_H * GRID_COLS; // 1440
    private static final int POV_W = 1280;
    private static final int POV_H = 720;
    private static final double BASE_Y = 64.0;

    public static volatile double camX = 0.0;
    public static volatile double camY = 70.0;
    public static volatile double camZ = 0.0;
    public static volatile float camYaw = 0.0f;
    public static volatile float camPitch = 25.0f;

    private static volatile boolean cameraOverrideActive = false;
    private static volatile RenderTarget overrideTarget = null;

    private static boolean configured = false;
    private static Path jobPath = null;
    private static boolean startedWorld = false;
    private static boolean finishedAll = false;
    private static int warmupTicks = 0;

    private static JsonObject jobSpec = null;
    private static JsonArray episodesArray = null;
    private static int episodeCursor = 0;

    // Active episode state
    private static EpisodeRunner activeRunner = null;
    private static boolean stageInitialized = false;

    private TurntableRecorder() {}

    public static void init(String pathStr) {
        jobPath = Path.of(pathStr);
        configured = true;
    }

    public static boolean hasCameraOverride() {
        return cameraOverrideActive;
    }

    public static RenderTarget getOverrideTarget() {
        return overrideTarget;
    }

    public static void onClientTick(Minecraft mc) {
        if (!configured || finishedAll) return;

        // 1. From initial screen (TitleScreen or AccessibilityOnboardingScreen), create a fresh flat singleplayer world once
        if (!startedWorld) {
            if (mc.level == null && mc.screen != null && mc.getOverlay() == null) {
                TurntableClientMod.LOGGER.info("[Turntable] Launching flat stage world from screen: {}", mc.screen.getClass().getSimpleName());
                mc.options.onboardAccessibility = false;
                startedWorld = true;
                try {
                    loadJobSpec();
                    deleteOldStageWorld(mc);
                    String worldName = "neurocraft_turntable_stage";
                    GameRules rules = new GameRules();
                    LevelSettings settings = new LevelSettings(
                        worldName,
                        GameType.SPECTATOR,
                        false,
                        Difficulty.PEACEFUL,
                        true,
                        rules,
                        WorldDataConfiguration.DEFAULT
                    );
                    WorldOptions options = new WorldOptions(0L, false, false);
                    mc.createWorldOpenFlows().createFreshLevel(
                        worldName,
                        settings,
                        options,
                        reg -> reg.registryOrThrow(Registries.WORLD_PRESET)
                            .getHolderOrThrow(WorldPresets.FLAT)
                            .value()
                            .createWorldDimensions(),
                        mc.screen
                    );
                    TurntableClientMod.LOGGER.info("[Turntable] Launching flat stage world...");
                } catch (Exception e) {
                    TurntableClientMod.LOGGER.error("[Turntable] Failed to create stage world", e);
                    finishAndStop(mc);
                }
            }
            return;
        }

        // Wait until both client level & integrated server level are loaded
        if (mc.level == null || mc.player == null || !mc.hasSingleplayerServer() || mc.getSingleplayerServer() == null) {
            return;
        }

        if (!stageInitialized) {
            stageInitialized = true;
            ServerLevel srvLevel = mc.getSingleplayerServer().overworld();
            GameRules gr = srvLevel.getGameRules();
            gr.getRule(GameRules.RULE_DAYLIGHT).set(false, mc.getSingleplayerServer());
            gr.getRule(GameRules.RULE_WEATHER_CYCLE).set(false, mc.getSingleplayerServer());
            gr.getRule(GameRules.RULE_DOMOBSPAWNING).set(false, mc.getSingleplayerServer());
            gr.getRule(GameRules.RULE_RANDOMTICKING).set(0, mc.getSingleplayerServer());
            srvLevel.setDayTime(6000L);
            srvLevel.setWeatherParameters(6000, 0, false, false);
            mc.options.hideGui = true;
            mc.options.setCameraType(CameraType.THIRD_PERSON_BACK);
            // Clear Screen overlay if any modal (pause/chat) appeared
            if (mc.screen != null) {
                mc.setScreen(null);
            }
            mc.player.setInvisible(true);
            mc.player.getAbilities().flying = true;
            mc.player.noPhysics = true;
            warmupTicks = 30;
            return;
        }

        if (warmupTicks > 0) {
            warmupTicks--;
            return;
        }

        try {
            if (activeRunner == null) {
                if (episodesArray == null || episodeCursor >= episodesArray.size()) {
                    TurntableClientMod.LOGGER.info("[Turntable] Completed all {} episode renders cleanly.", episodesArray != null ? episodesArray.size() : 0);
                    finishAndStop(mc);
                    return;
                }
                JsonObject epSpec = episodesArray.get(episodeCursor++).getAsJsonObject();
                activeRunner = new EpisodeRunner(mc, epSpec, jobSpec.get("ffmpegPath").getAsString(), Path.of(jobSpec.get("outputDir").getAsString()));
                activeRunner.prepareStage();
                return;
            }

            boolean hasMore = activeRunner.stepAndCapture();
            if (!hasMore) {
                activeRunner.finish();
                activeRunner = null;
            }
        } catch (Exception e) {
            TurntableClientMod.LOGGER.error("[Turntable] Episode render error", e);
            if (activeRunner != null) {
                activeRunner.abort();
                activeRunner = null;
            }
        }
    }

    private static void loadJobSpec() throws IOException {
        try (var reader = Files.newBufferedReader(jobPath, StandardCharsets.UTF_8)) {
            jobSpec = JsonParser.parseReader(reader).getAsJsonObject();
            episodesArray = jobSpec.getAsJsonArray("episodes");
        }
    }

    private static void deleteOldStageWorld(Minecraft mc) {
        Path worldDir = mc.getLevelSource().getLevelPath("neurocraft_turntable_stage");
        if (Files.exists(worldDir)) {
            try (var walk = Files.walk(worldDir)) {
                walk.sorted((a, b) -> b.compareTo(a)).forEach(p -> {
                    try { Files.deleteIfExists(p); } catch (IOException ignored) {}
                });
            } catch (IOException ignored) {}
        }
    }

    private static void finishAndStop(Minecraft mc) {
        finishedAll = true;
        cameraOverrideActive = false;
        overrideTarget = null;
        mc.options.hideGui = false;
        mc.stop();
    }

    private static final class EpisodeRunner {
        private final Minecraft mc;
        private final JsonObject epSpec;
        private final String ffmpegPath;
        private final Path outDir;
        private final String epId;
        private final String cameraMode;

        private JsonObject episodeJson;
        private JsonArray chunks;
        private final List<TickFrame> frames = new ArrayList<>();
        private final Set<BlockPos> placedStageBlocks = new HashSet<>();
        private double stageCenterX = 0.5;
        private double stageCenterY = BASE_Y + 1.2;
        private double stageCenterZ = 0.5;
        private double stageRadius = 13.0;
        private int frameIdx = 0;
        private int settleTicks = 8;

        private RemotePlayer botActor = null;
        private float lastBotHp = 20.0f;
        private static int nextBotEntityId = -90001;
        private final Map<Integer, LivingActor> mobActors = new HashMap<>();
        private static int nextMobRenderId = -95000;

        private Process orbitProc = null;
        private OutputStream orbitIn = null;
        private Process povProc = null;
        private OutputStream povIn = null;

        private TextureTarget orbitTarget = null;
        private TextureTarget povTarget = null;
        private final byte[] orbitAtlasRgba = new byte[ORBIT_W * ORBIT_H * 4];
        private final byte[] povRgba = new byte[POV_W * POV_H * 4];

        EpisodeRunner(Minecraft mc, JsonObject epSpec, String ffmpegPath, Path outDir) {
            this.mc = mc;
            this.epSpec = epSpec;
            this.ffmpegPath = ffmpegPath;
            this.outDir = outDir;
            this.epId = epSpec.get("id").getAsString();
            this.cameraMode = epSpec.has("cameraMode") ? epSpec.get("cameraMode").getAsString() : "isometric";
        }

        void prepareStage() throws Exception {
            Files.createDirectories(outDir);
            Path inPath = Path.of(epSpec.get("inputJsonGz").getAsString());
            try (var gz = new GZIPInputStream(new FileInputStream(inPath.toFile()));
                 var r = new InputStreamReader(gz, StandardCharsets.UTF_8)) {
                episodeJson = JsonParser.parseReader(r).getAsJsonObject();
            }

            ClientLevel cl = mc.level;
            ServerLevel sl = mc.getSingleplayerServer().overworld();
            // Flag 2 | 16 (UPDATE_CLIENTS | UPDATE_KNOWN_SHAPE) prevents fluid/kelp neighbor cascade spillover
            final int SILENT_SET = 2 | 16;

            // 1. Clear full perimeter [-42..42, BASE_Y-26..BASE_Y+32, -42..42] cleanly with air inside inner arena pit
            // - Combat arenas get flat grass ground at BASE_Y-1.
            // - Open-world survival keeps pure air inside [-30..30] down to BASE_Y-26 so natural terrain/valleys aren't buried.
            // - Sky Parkour keeps pure open sky/void down to BASE_Y-26 (so islands float cleanly in air).
            // - Ravine Bridge keeps a deep ravine chasm inside [-28..28].
            BlockPos.MutableBlockPos mp = new BlockPos.MutableBlockPos();
            BlockState air = Blocks.AIR.defaultBlockState();
            BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
            BlockState dirt = Blocks.DIRT.defaultBlockState();
            String arenaType = episodeJson.has("arena_type") ? episodeJson.get("arena_type").getAsString() : "";
            boolean isSkyParkour = "agility_sky_parkour".equals(arenaType);
            boolean isRavine = "agility_ravine_bridge".equals(arenaType);
            boolean isSurvival = "open_world_survival".equals(arenaType);
            for (int x = -42; x <= 42; x++) {
                for (int z = -42; z <= 42; z++) {
                    boolean inner = Math.abs(x) <= 28 && Math.abs(z) <= 28;
                    for (int y = (int) BASE_Y - 26; y <= (int) BASE_Y + 32; y++) {
                        mp.set(x, y, z);
                        BlockState target = air;
                        if (isSkyParkour) {
                            // Open sky everywhere under islands; distant flat ground far below
                            if (!inner && y == (int) BASE_Y - 1) target = grass;
                            else if (!inner && y < (int) BASE_Y - 1) target = dirt;
                        } else if (isRavine) {
                            if (inner) {
                                if (y <= (int) BASE_Y - 16) target = Blocks.SMOOTH_STONE.defaultBlockState();
                            } else {
                                if (y == (int) BASE_Y - 1) target = grass;
                                else if (y < (int) BASE_Y - 1) target = dirt;
                            }
                        } else if (isSurvival) {
                            if (inner) {
                                if (y <= (int) BASE_Y - 24) target = dirt;
                            } else {
                                if (y == (int) BASE_Y - 1) target = grass;
                                else if (y < (int) BASE_Y - 1) target = dirt;
                            }
                        } else {
                            if (y == (int) BASE_Y - 1) target = grass;
                            else if (y < (int) BASE_Y - 1) target = dirt;
                        }
                        sl.setBlock(mp, target, SILENT_SET);
                        cl.setBlock(mp, target, 3);
                    }
                }
            }

            // 2. Place recorded blocks centered around (0, BASE_Y, 0) within [-28..28] stage bounds + compute spatial center
            JsonArray palette = episodeJson.getAsJsonArray("block_palette");
            JsonArray worldBlocks = episodeJson.getAsJsonArray("world_blocks");
            double sumX = 0, sumY = 0, sumZ = 0;
            int minBlockX = Integer.MAX_VALUE, maxBlockX = Integer.MIN_VALUE;
            int minBlockY = Integer.MAX_VALUE, maxBlockY = Integer.MIN_VALUE;
            int minBlockZ = Integer.MAX_VALUE, maxBlockZ = Integer.MIN_VALUE;
            int countPlaced = 0;
            for (JsonElement el : worldBlocks) {
                JsonArray row = el.getAsJsonArray();
                int rx = row.get(0).getAsInt();
                int ry = row.get(1).getAsInt() + (int) BASE_Y;
                int rz = row.get(2).getAsInt();
                if (Math.abs(rx) > 28 || Math.abs(rz) > 28 || ry < (int) BASE_Y - 22 || ry > (int) BASE_Y + 30) continue;
                int pid = row.get(3).getAsInt();
                if (pid <= 0 || pid >= palette.size()) continue;
                String bname = palette.get(pid).getAsString();
                if ("air".equals(bname) || "cave_air".equals(bname) || "void_air".equals(bname)) continue;
                ResourceLocation rl = ResourceLocation.tryParse(bname.contains(":") ? bname : "minecraft:" + bname);
                Block blk = rl != null ? BuiltInRegistries.BLOCK.get(rl) : Blocks.STONE;
                BlockState st = blk.defaultBlockState();
                BlockPos pos = new BlockPos(rx, ry, rz);
                sl.setBlock(pos, st, SILENT_SET);
                cl.setBlock(pos, st, 3);
                placedStageBlocks.add(pos);
                sumX += rx; sumY += ry; sumZ += rz; countPlaced++;
                if (rx < minBlockX) minBlockX = rx; if (rx > maxBlockX) maxBlockX = rx;
                if (ry < minBlockY) minBlockY = ry; if (ry > maxBlockY) maxBlockY = ry;
                if (rz < minBlockZ) minBlockZ = rz; if (rz > maxBlockZ) maxBlockZ = rz;
            }
            if (countPlaced > 0) {
                stageCenterX = 0.5 * (minBlockX + maxBlockX) + 0.5;
                stageCenterY = Math.max(BASE_Y + 1.0, 0.5 * (minBlockY + maxBlockY));
                stageCenterZ = 0.5 * (minBlockZ + maxBlockZ) + 0.5;
                stageRadius = Math.max(10.5, Math.min(18.0, 0.72 * Math.max(maxBlockX - minBlockX, maxBlockZ - minBlockZ)));
            } else {
                stageCenterX = 0.5;
                stageCenterY = BASE_Y + 1.2;
                stageCenterZ = 0.5;
                stageRadius = 13.0;
            }

            // 3. Parse chunks & tick frames (cap long survival episodes to 360 ticks = 18s so web videos stay compact)
            chunks = episodeJson.getAsJsonArray("chunks");
            int maxTicksCap = "follow".equals(cameraMode) ? 360 : 400;
            for (int ci = 0; ci < chunks.size() && frames.size() < maxTicksCap; ci++) {
                JsonObject ch = chunks.get(ci).getAsJsonObject();
                JsonArray ticks = ch.getAsJsonArray("ticks");
                JsonArray deltas = ch.has("block_deltas") ? ch.getAsJsonArray("block_deltas") : null;
                for (int ti = 0; ti < ticks.size() && frames.size() < maxTicksCap; ti++) {
                    TickFrame tf = new TickFrame();
                    tf.tickData = ticks.get(ti).getAsJsonObject();
                    tf.blockDeltas = (ti == 0) ? deltas : null;
                    frames.add(tf);
                }
            }

            // Keep spectator client player positioned near stage so chunks render and stay loaded
            mc.player.setPos(botActor != null ? botActor.getX() : 0.5, BASE_Y + 6.0, botActor != null ? botActor.getZ() : 0.5);
            mc.player.setOldPosAndRot();

            // Create RemotePlayer actor for NeuroAgent — set unique ID & UUID BEFORE cl.addEntity() so removal never leaks!
            int assignedBotId = nextBotEntityId--;
            GameProfile gp = new GameProfile(UUID.randomUUID(), "NeuroAgent");
            botActor = new RemotePlayer(cl, gp);
            botActor.setId(assignedBotId);
            cl.addEntity(botActor);

            // Spawn ffmpeg encoders
            orbitTarget = new TextureTarget(TILE_W, TILE_H, true, Minecraft.ON_OSX);
            povTarget = new TextureTarget(POV_W, POV_H, true, Minecraft.ON_OSX);

            Path orbitPath = outDir.resolve(epId + "_orbit.mp4");
            Path povPath = outDir.resolve(epId + "_pov.mp4");

            // Render 4x4 grid with libx264 crf=30 so 15 episodes stay well within GitHub Pages size limits
            orbitProc = new ProcessBuilder(
                ffmpegPath, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgba", "-s", ORBIT_W + "x" + ORBIT_H, "-r", "20", "-i", "-",
                "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "30",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                orbitPath.toString()
            ).redirectErrorStream(true).start();
            orbitIn = new BufferedOutputStream(orbitProc.getOutputStream(), 1 << 20);
            drainAsync(orbitProc);

            povProc = new ProcessBuilder(
                ffmpegPath, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgba", "-s", POV_W + "x" + POV_H, "-r", "20", "-i", "-",
                "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "27",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                povPath.toString()
            ).redirectErrorStream(true).start();
            povIn = new BufferedOutputStream(povProc.getOutputStream(), 1 << 20);
            drainAsync(povProc);

            // Apply initial frame pose so meshes settle cleanly during settleTicks
            if (!frames.isEmpty()) {
                applyTickFrame(frames.get(0));
            }
            mc.levelRenderer.allChanged();
            settleTicks = 6;
            TurntableClientMod.LOGGER.info("[Turntable] Prepared {} ({} ticks, {} blocks, mode={})", epId, frames.size(), placedStageBlocks.size(), cameraMode);
        }

        boolean stepAndCapture() throws Exception {
            if (settleTicks > 0) {
                settleTicks--;
                mc.player.setPos(botActor.getX(), botActor.getY() + 3.0, botActor.getZ());
                return true;
            }
            if (frameIdx >= frames.size()) {
                return false;
            }

            TickFrame tf = frames.get(frameIdx);
            applyTickFrame(tf);
            // Keep spectator near bot so frustum/lighting/chunk sections always stay active
            mc.player.setPos(botActor.getX(), botActor.getY() + 2.0, botActor.getZ());

            // 1. Render all 16 orbit angles into 4x4 grid (hideGUI=true, renderHand=false)
            botActor.setInvisible(false);
            mc.options.setCameraType(CameraType.THIRD_PERSON_BACK);
            mc.gameRenderer.setRenderHand(false);
            mc.gameRenderer.setRenderBlockOutline(false);

            // Follow camera orbits the moving agent; isometric orbits the stage center blended slightly toward bot so bot never leaves frame
            double anchorX = "follow".equals(cameraMode)
                ? botActor.getX()
                : (stageCenterX * 0.7 + botActor.getX() * 0.3);
            double anchorY = "follow".equals(cameraMode)
                ? (botActor.getY() + 1.1)
                : Math.max(BASE_Y + 1.2, botActor.getY() + 1.0);
            double anchorZ = "follow".equals(cameraMode)
                ? botActor.getZ()
                : (stageCenterZ * 0.7 + botActor.getZ() * 0.3);
            double radius = "follow".equals(cameraMode) ? 9.5 : Math.max(12.5, stageRadius);
            float pitchDeg = 32.0f;
            double pitchRad = Math.toRadians(pitchDeg);

            for (int a = 0; a < NUM_ANGLES; a++) {
                float yawDeg = a * (360.0f / NUM_ANGLES);
                double yawRad = Math.toRadians(yawDeg);
                double horizDist = radius * Math.cos(pitchRad);
                // Camera positioned on opposite side looking IN toward anchor:
                // Minecraft yaw=0 looks South (+Z), yaw=90 looks West (-X), yaw=180 North (-Z), yaw=-90 East (+X)
                // Look vector: (-sin(yaw), 0, +cos(yaw)) -> camera sits at anchor - dir * horizDist
                camX = anchorX + Math.sin(yawRad) * horizDist;
                camY = anchorY + radius * Math.sin(pitchRad);
                camZ = anchorZ - Math.cos(yawRad) * horizDist;
                camYaw = yawDeg;
                camPitch = pitchDeg;

                renderToTarget(orbitTarget, TILE_W, TILE_H);
                int col = a % GRID_COLS;
                int row = a / GRID_COLS;
                copyTargetToAtlasTile(orbitTarget, col * TILE_W, row * TILE_H);
            }
            orbitIn.write(orbitAtlasRgba);

            // 2. Render 1st-person POV (camera at bot eyes, sync mc.player pos/rot so vanilla 1st-person held item animates too!)
            botActor.setInvisible(true);
            mc.gameRenderer.setRenderHand(true);
            mc.options.setCameraType(CameraType.FIRST_PERSON);
            mc.player.setItemInHand(InteractionHand.MAIN_HAND, botActor.getMainHandItem().copy());
            mc.player.setItemInHand(InteractionHand.OFF_HAND, botActor.getOffhandItem().copy());
            mc.player.absMoveTo(botActor.getX(), botActor.getY(), botActor.getZ(), botActor.getYRot(), botActor.getXRot());
            mc.player.setOldPosAndRot();
            if (botActor.swinging && mc.player.swingTime == 0) {
                mc.player.swing(InteractionHand.MAIN_HAND);
            }
            mc.player.tickCount = botActor.tickCount;
            camX = botActor.getX();
            camY = botActor.getY() + 1.62;
            camZ = botActor.getZ();
            camYaw = botActor.getYRot();
            camPitch = botActor.getXRot();
            renderToTarget(povTarget, POV_W, POV_H);
            copyTargetToFlatBuffer(povTarget, povRgba, POV_W, POV_H);
            povIn.write(povRgba);

            mc.gameRenderer.setRenderHand(false);
            mc.options.setCameraType(CameraType.THIRD_PERSON_BACK);
            botActor.setInvisible(false);
            frameIdx++;
            return frameIdx < frames.size();
        }

        private void renderToTarget(RenderTarget target, int w, int h) {
            int origW = mc.getWindow().getWidth();
            int origH = mc.getWindow().getHeight();
            try {
                cameraOverrideActive = true;
                overrideTarget = target;
                mc.getWindow().setWidth(w);
                mc.getWindow().setHeight(h);
                target.bindWrite(true);
                RenderSystem.clear(org.lwjgl.opengl.GL11.GL_COLOR_BUFFER_BIT | org.lwjgl.opengl.GL11.GL_DEPTH_BUFFER_BIT, Minecraft.ON_OSX);
                PoseStack poseStack = new PoseStack();
                mc.gameRenderer.renderLevel(1.0f, System.nanoTime(), poseStack);
                target.unbindWrite();
            } finally {
                overrideTarget = null;
                cameraOverrideActive = false;
                mc.getWindow().setWidth(origW);
                mc.getWindow().setHeight(origH);
                mc.getMainRenderTarget().bindWrite(true);
            }
        }

        private void copyTargetToAtlasTile(RenderTarget target, int dstX, int dstY) {
            try (NativeImage img = net.minecraft.client.Screenshot.takeScreenshot(target)) {
                for (int y = 0; y < TILE_H; y++) {
                    int rowBase = ((dstY + y) * ORBIT_W + dstX) * 4;
                    for (int x = 0; x < TILE_W; x++) {
                        int abgr = img.getPixelRGBA(x, y);
                        int off = rowBase + x * 4;
                        orbitAtlasRgba[off] = (byte) (abgr & 0xFF);
                        orbitAtlasRgba[off + 1] = (byte) ((abgr >> 8) & 0xFF);
                        orbitAtlasRgba[off + 2] = (byte) ((abgr >> 16) & 0xFF);
                        orbitAtlasRgba[off + 3] = (byte) 0xFF;
                    }
                }
            }
        }

        private void copyTargetToFlatBuffer(RenderTarget target, byte[] dst, int w, int h) {
            try (NativeImage img = net.minecraft.client.Screenshot.takeScreenshot(target)) {
                for (int y = 0; y < h; y++) {
                    int rowBase = y * w * 4;
                    for (int x = 0; x < w; x++) {
                        int abgr = img.getPixelRGBA(x, y);
                        int off = rowBase + x * 4;
                        dst[off] = (byte) (abgr & 0xFF);
                        dst[off + 1] = (byte) ((abgr >> 8) & 0xFF);
                        dst[off + 2] = (byte) ((abgr >> 16) & 0xFF);
                        dst[off + 3] = (byte) 0xFF;
                    }
                }
            }
        }

        private void applyTickFrame(TickFrame tf) {
            ClientLevel cl = mc.level;
            ServerLevel sl = mc.getSingleplayerServer().overworld();

            // Block deltas
            if (tf.blockDeltas != null) {
                for (JsonElement de : tf.blockDeltas) {
                    JsonArray d = de.getAsJsonArray();
                    int rx = d.get(0).getAsInt();
                    int ry = d.get(1).getAsInt() + (int) BASE_Y;
                    int rz = d.get(2).getAsInt();
                    int semId = d.get(3).getAsInt();
                    BlockState st = semId == 0 ? Blocks.AIR.defaultBlockState() : Blocks.COBBLESTONE.defaultBlockState();
                    BlockPos pos = new BlockPos(rx, ry, rz);
                    sl.setBlock(pos, st, 2);
                    cl.setBlock(pos, st, 3);
                }
            }

            // Update bot actor
            JsonArray b = tf.tickData.getAsJsonArray("b");
            double bx = b.get(0).getAsDouble();
            double by = b.get(1).getAsDouble() + BASE_Y;
            double bz = b.get(2).getAsDouble();
            float yaw = b.get(3).getAsFloat();
            float pitch = b.get(4).getAsFloat();
            float hp = b.get(5).getAsFloat();
            int flags = b.get(7).getAsInt();
            String held = b.get(8).getAsString();
            JsonArray beq = b.size() > 9 && b.get(9).isJsonArray() ? b.get(9).getAsJsonArray() : null;

            double prevX = botActor.getX();
            double prevZ = botActor.getZ();
            botActor.absMoveTo(bx, by, bz, yaw, pitch);
            botActor.setOldPosAndRot();
            botActor.setYHeadRot(yaw);
            botActor.setYBodyRot(yaw);
            botActor.setSprinting((flags & 2) != 0);
            botActor.setShiftKeyDown((flags & 1) != 0);
            float distHoriz = (float) Math.hypot(bx - prevX, bz - prevZ);
            botActor.walkAnimation.setSpeed(Math.min(1.0f, distHoriz * 2.5f));
            botActor.walkAnimation.update(Math.min(1.0f, distHoriz * 2.5f), 0.4f);

            if ((flags & 4) != 0) {
                botActor.swing(InteractionHand.MAIN_HAND);
            }
            if ((flags & 64) != 0) {
                botActor.startUsingItem(InteractionHand.OFF_HAND);
            } else {
                botActor.stopUsingItem();
            }
            if (hp < lastBotHp - 0.1f) {
                botActor.hurtTime = 10;
                botActor.hurtDuration = 10;
            } else if (botActor.hurtTime > 0) {
                botActor.hurtTime--;
            }
            lastBotHp = hp;
            botActor.tickCount++;
            applyEquipment(botActor, held, beq, true);

            // Sync mobs
            Set<Integer> seen = new HashSet<>();
            JsonArray ents = tf.tickData.getAsJsonArray("e");
            if (ents != null) {
                for (JsonElement ee : ents) {
                    JsonArray row = ee.getAsJsonArray();
                    int rawId = row.get(0).getAsInt();
                    String etype = row.get(1).getAsString();
                    double ex = row.get(2).getAsDouble();
                    double ey = row.get(3).getAsDouble() + BASE_Y;
                    double ez = row.get(4).getAsDouble();
                    float eyaw = row.get(5).getAsFloat();
                    float ehp = row.get(6).getAsFloat();
                    JsonArray eeq = row.size() > 9 && row.get(9).isJsonArray() ? row.get(9).getAsJsonArray() : null;
                    seen.add(rawId);

                    LivingActor actor = mobActors.get(rawId);
                    if (actor == null) {
                        Entity created = spawnClientEntity(cl, etype, ex, ey, ez, eyaw);
                        if (created == null) continue;
                        actor = new LivingActor(created, ehp);
                        mobActors.put(rawId, actor);
                    }

                    double mdx = ex - actor.entity.getX();
                    double mdz = ez - actor.entity.getZ();
                    actor.entity.absMoveTo(ex, ey, ez, eyaw, 0.0f);
                    actor.entity.setOldPosAndRot();
                    actor.entity.setYHeadRot(eyaw);
                    actor.entity.setYBodyRot(eyaw);
                    actor.entity.tickCount++;

                    if (actor.entity instanceof LivingEntity le) {
                        float mSpeed = Math.min(1.0f, (float) Math.hypot(mdx, mdz) * 2.5f);
                        le.walkAnimation.setSpeed(mSpeed);
                        le.walkAnimation.update(mSpeed, 0.4f);
                        if (ehp < actor.lastHp - 0.1f) {
                            le.hurtTime = 10;
                            le.hurtDuration = 10;
                        } else if (le.hurtTime > 0) {
                            le.hurtTime--;
                        }
                        actor.lastHp = ehp;
                        String mobDefaultHand = "skeleton".equals(etype) ? "bow" : "";
                        applyEquipment(le, mobDefaultHand, eeq, false);
                    }
                }
            }

            // Despawn vanished mobs cleanly
            var it = mobActors.entrySet().iterator();
            while (it.hasNext()) {
                var entry = it.next();
                if (!seen.contains(entry.getKey())) {
                    cl.removeEntity(entry.getValue().entity.getId(), Entity.RemovalReason.DISCARDED);
                    it.remove();
                }
            }
        }

        private Entity spawnClientEntity(ClientLevel cl, String etype, double x, double y, double z, float yaw) {
            Optional<EntityType<?>> opt = EntityType.byString("minecraft:" + etype);
            Entity e = opt.isPresent() ? opt.get().create(cl) : null;
            if (e == null && "player".equals(etype)) {
                GameProfile gp = new GameProfile(UUID.randomUUID(), "SparringBot");
                e = new RemotePlayer(cl, gp);
            }
            if (e == null) return null;
            e.absMoveTo(x, y, z, yaw, 0.0f);
            e.setId(nextMobRenderId--);
            cl.addEntity(e);
            return e;
        }

        private void applyEquipment(LivingEntity le, String heldName, JsonArray eq, boolean botFiveSlot) {
            if (botFiveSlot) {
                le.setItemSlot(EquipmentSlot.MAINHAND, itemStackByName(heldName));
                if (eq != null && eq.size() >= 5) {
                    le.setItemSlot(EquipmentSlot.OFFHAND, itemStackByName(eq.get(0).getAsString()));
                    le.setItemSlot(EquipmentSlot.HEAD, itemStackByName(eq.get(1).getAsString()));
                    le.setItemSlot(EquipmentSlot.CHEST, itemStackByName(eq.get(2).getAsString()));
                    le.setItemSlot(EquipmentSlot.LEGS, itemStackByName(eq.get(3).getAsString()));
                    le.setItemSlot(EquipmentSlot.FEET, itemStackByName(eq.get(4).getAsString()));
                }
            } else {
                if (eq != null && eq.size() >= 6) {
                    String mh = eq.get(0).getAsString();
                    le.setItemSlot(EquipmentSlot.MAINHAND, itemStackByName(mh.isEmpty() ? heldName : mh));
                    le.setItemSlot(EquipmentSlot.OFFHAND, itemStackByName(eq.get(1).getAsString()));
                    le.setItemSlot(EquipmentSlot.HEAD, itemStackByName(eq.get(2).getAsString()));
                    le.setItemSlot(EquipmentSlot.CHEST, itemStackByName(eq.get(3).getAsString()));
                    le.setItemSlot(EquipmentSlot.LEGS, itemStackByName(eq.get(4).getAsString()));
                    le.setItemSlot(EquipmentSlot.FEET, itemStackByName(eq.get(5).getAsString()));
                } else if (heldName != null && !heldName.isEmpty()) {
                    le.setItemSlot(EquipmentSlot.MAINHAND, itemStackByName(heldName));
                }
            }
        }

        private static ItemStack itemStackByName(String raw) {
            if (raw == null || raw.isBlank()) return ItemStack.EMPTY;
            ResourceLocation rl = ResourceLocation.tryParse(raw.contains(":") ? raw : "minecraft:" + raw);
            if (rl == null) return ItemStack.EMPTY;
            Item item = BuiltInRegistries.ITEM.get(rl);
            return item == Items.AIR ? ItemStack.EMPTY : new ItemStack(item);
        }

        void finish() throws Exception {
            cleanupWorldEntities();
            if (orbitIn != null) { orbitIn.flush(); orbitIn.close(); }
            if (povIn != null) { povIn.flush(); povIn.close(); }
            if (orbitProc != null) orbitProc.waitFor();
            if (povProc != null) povProc.waitFor();
            if (orbitTarget != null) orbitTarget.destroyBuffers();
            if (povTarget != null) povTarget.destroyBuffers();

            writeTelemetrySidecar();
            TurntableClientMod.LOGGER.info("[Turntable] Finished {} ({} frames rendered)", epId, frameIdx);
        }

        void abort() {
            cleanupWorldEntities();
            try { if (orbitIn != null) orbitIn.close(); } catch (IOException ignored) {}
            try { if (povIn != null) povIn.close(); } catch (IOException ignored) {}
            if (orbitProc != null) orbitProc.destroyForcibly();
            if (povProc != null) povProc.destroyForcibly();
            if (orbitTarget != null) orbitTarget.destroyBuffers();
            if (povTarget != null) povTarget.destroyBuffers();
        }

        private void cleanupWorldEntities() {
            if (mc.level == null) return;
            if (botActor != null) {
                mc.level.removeEntity(botActor.getId(), Entity.RemovalReason.DISCARDED);
                botActor = null;
            }
            for (LivingActor la : mobActors.values()) {
                mc.level.removeEntity(la.entity.getId(), Entity.RemovalReason.DISCARDED);
            }
            mobActors.clear();
        }

        private void writeTelemetrySidecar() throws IOException {
            JsonObject out = new JsonObject();
            JsonObject meta = new JsonObject();
            meta.addProperty("id", epId);
            meta.addProperty("title", epSpec.has("title") ? epSpec.get("title").getAsString() : epId);
            meta.addProperty("tier", epSpec.has("tier") ? epSpec.get("tier").getAsString() : "partial");
            meta.addProperty("category", epSpec.has("category") ? epSpec.get("category").getAsString() : "combat");
            meta.addProperty("cameraMode", cameraMode);
            meta.addProperty("durationSec", frames.size() / 20.0);
            out.add("meta", meta);

            JsonArray thoughts = episodeJson.has("thoughts_log") ? episodeJson.getAsJsonArray("thoughts_log") : new JsonArray();
            int tCursor = 0;
            String curGoal = epSpec.has("title") ? epSpec.get("title").getAsString() : epId;
            String curThought = episodeJson.has("prompt") ? episodeJson.get("prompt").getAsString() : "";
            String curTool = "none";

            String[] actLabels = {"jump", "sprint", "sneak", "attack", "use_item", "swap_slot", "dig_block", "drop_item"};
            JsonArray outFrames = new JsonArray();
            int gTick = 0;

            for (int ci = 0; ci < chunks.size(); ci++) {
                JsonObject ch = chunks.get(ci).getAsJsonObject();
                while (tCursor < thoughts.size()) {
                    JsonObject th = thoughts.get(tCursor).getAsJsonObject();
                    int thTick = th.has("tick") ? th.get("tick").getAsInt() : 0;
                    if (thTick > gTick) break;
                    if (th.has("subgoal")) curGoal = th.get("subgoal").getAsString();
                    if (th.has("thought")) curThought = th.get("thought").getAsString();
                    if (th.has("toolCall") && !th.get("toolCall").isJsonNull()) {
                        curTool = th.get("toolCall").toString();
                    }
                    tCursor++;
                }
                if (ch.has("thought") && !ch.get("thought").getAsString().isEmpty()) {
                    curThought = ch.get("thought").getAsString();
                }

                double val = ch.has("value_v") ? ch.get("value_v").getAsDouble() : 0.0;
                double gate = ch.has("tool_gate_prob") ? ch.get("tool_gate_prob").getAsDouble() : 0.0;
                String topTool = ch.has("top_tool") ? ch.get("top_tool").getAsString() : "none";
                JsonArray actions = ch.getAsJsonArray("actions");
                JsonArray ticks = ch.getAsJsonArray("ticks");

                for (int lt = 0; lt < ticks.size(); lt++) {
                    JsonObject fr = new JsonObject();
                    fr.addProperty("t", gTick / 20.0);
                    fr.addProperty("tick", gTick);

                    JsonObject s2 = new JsonObject();
                    s2.addProperty("goal", curGoal);
                    s2.addProperty("thought", curThought);
                    s2.addProperty("toolCall", gate >= 0.5 ? topTool : curTool);
                    fr.add("sys2", s2);

                    JsonObject s1 = new JsonObject();
                    s1.addProperty("value", Math.round(val * 1000.0) / 1000.0);
                    s1.addProperty("toolGate", Math.round(gate * 1000.0) / 1000.0);
                    double dy = 0.0, dp = 0.0;
                    JsonArray activeActs = new JsonArray();
                    if (actions != null && lt < actions.size()) {
                        JsonArray row = actions.get(lt).getAsJsonArray();
                        if (row.size() > 1) {
                            dy = row.get(0).getAsDouble();
                            dp = row.get(1).getAsDouble();
                        }
                        for (int ai = 0; ai < actLabels.length && 4 + ai < row.size(); ai++) {
                            if (row.get(4 + ai).getAsDouble() >= 0.5) activeActs.add(actLabels[ai]);
                        }
                    }
                    s1.addProperty("aimDeltaYaw", Math.round(dy * 10.0) / 10.0);
                    s1.addProperty("aimDeltaPitch", Math.round(dp * 10.0) / 10.0);
                    s1.add("actions", activeActs);
                    fr.add("sys1", s1);
                    outFrames.add(fr);
                    gTick++;
                }
            }
            out.add("frames", outFrames);
            Path sidecarPath = outDir.resolve(epId + ".telemetry.json");
            Files.writeString(sidecarPath, out.toString(), StandardCharsets.UTF_8);
        }

        private static void drainAsync(Process p) {
            Thread t = new Thread(() -> {
                try (var is = p.getInputStream()) {
                    is.readAllBytes();
                } catch (IOException ignored) {}
            }, "ffmpeg-drain");
            t.setDaemon(true);
            t.start();
        }
    }

    private static final class TickFrame {
        JsonObject tickData;
        JsonArray blockDeltas;
    }

    private static final class LivingActor {
        final Entity entity;
        float lastHp;

        LivingActor(Entity entity, float lastHp) {
            this.entity = entity;
            this.lastHp = lastHp;
        }
    }
}
