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
import net.minecraft.client.CameraType;
import net.minecraft.client.CloudStatus;
import net.minecraft.client.GraphicsStatus;
import net.minecraft.client.Minecraft;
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
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.WorldOptions;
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
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.zip.GZIPInputStream;

/**
 * Automated Minecraft 1.20.4 client renderer that loads recorded Lockstep episodes
 * inside a flat singleplayer world and captures 3 crisp 1920x1080 (Full HD) streams:
 *   1. 3rd-Person Back (<id>_back.mp4): Minecraft F5-style behind-and-above follow camera
 *   2. Front Isometric (<id>_front.mp4): Elevated front-isometric camera
 *   3. 1st-Person Agent POV (<id>_pov.mp4): First-person eye-level view with held items
 *   4. Synced <id>.telemetry.json sidecar for the browser Neural Inspector HUD.
 */
public final class TurntableRecorder {
    private static final int FRAME_W = 1920;
    private static final int FRAME_H = 1080;
    private static final double BASE_Y = 100.0;

    public static volatile double camX = 0.0;
    public static volatile double camY = 106.0;
    public static volatile double camZ = 0.0;
    public static volatile float camYaw = 0.0f;
    public static volatile float camPitch = 25.0f;

    private static volatile boolean cameraOverrideActive = false;
    private static volatile boolean hidingLocalPlayer = false;
    private static volatile RenderTarget overrideTarget = null;

    private static boolean configured = false;
    private static Path jobPath = null;
    private static boolean startedWorld = false;
    private static boolean finishedAll = false;
    private static int warmupTicks = 0;

    private static JsonObject jobSpec = null;
    private static JsonArray episodesArray = null;
    private static int episodeCursor = 0;

    // Tracks all stage/delta blocks placed across episodes for fast, leak-free cleanup
    private static final Set<BlockPos> globalPlacedBlocks = new HashSet<>();
    private static final Set<BlockPos> globalFluidBlocks = new HashSet<>();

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

    public static boolean isHidingLocalPlayer() {
        return hidingLocalPlayer;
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

            // Deterministic crisp showcase render settings
            mc.options.hideGui = true;
            mc.options.graphicsMode().set(GraphicsStatus.FANCY);
            mc.options.bobView().set(false);
            mc.options.fov().set(70);
            mc.options.renderDistance().set(8);
            mc.options.cloudStatus().set(CloudStatus.OFF);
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
        hidingLocalPlayer = false;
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
        private boolean isSurvival = false;
        private int frameIdx = 0;
        private int settleTicks = 10;

        private RemotePlayer botActor = null;
        private float lastBotHp = 20.0f;
        private static int nextBotEntityId = -90001;
        private final Map<Integer, LivingActor> mobActors = new HashMap<>();
        private static int nextMobRenderId = -95000;

        private Process backProc = null;
        private OutputStream backIn = null;
        private Process frontProc = null;
        private OutputStream frontIn = null;
        private Process povProc = null;
        private OutputStream povIn = null;

        private TextureTarget frameTarget = null;
        private final byte[] frameRgba = new byte[FRAME_W * FRAME_H * 4];
        private float smoothBackYaw = 0.0f;
        private boolean hasSmoothYaw = false;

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
            BlockState air = Blocks.AIR.defaultBlockState();

            // 1. Fast, leak-free cleanup of all blocks and fluid spread placed by previous episodes
            for (BlockPos prevPos : globalPlacedBlocks) {
                sl.setBlock(prevPos, air, SILENT_SET);
                cl.setBlock(prevPos, air, 3);
            }
            globalPlacedBlocks.clear();
            if (!globalFluidBlocks.isEmpty()) {
                BlockPos.MutableBlockPos fmp = new BlockPos.MutableBlockPos();
                for (BlockPos fp : globalFluidBlocks) {
                    int fyMin = Math.max(-60, fp.getY() - 30);
                    int fyMax = Math.min(315, fp.getY() + 1);
                    for (int fx = fp.getX() - 4; fx <= fp.getX() + 4; fx++) {
                        for (int fz = fp.getZ() - 4; fz <= fp.getZ() + 4; fz++) {
                            for (int fy = fyMin; fy <= fyMax; fy++) {
                                fmp.set(fx, fy, fz);
                                sl.setBlock(fmp, air, SILENT_SET);
                                cl.setBlock(fmp, air, 3);
                            }
                        }
                    }
                }
                globalFluidBlocks.clear();
            }
            placedStageBlocks.clear();

            String arenaType = episodeJson.has("arena_type") ? episodeJson.get("arena_type").getAsString() : "";
            boolean isCombat = arenaType.startsWith("combat_") || "pvp_duel_melee".equals(arenaType);
            isSurvival = "open_world_survival".equals(arenaType);

            // 2. Parse chunks & tick frames FIRST so survival terrain bounds match the rendered trajectory
            chunks = episodeJson.getAsJsonArray("chunks");
            int maxTicksCap = "follow".equals(cameraMode) ? 360 : 400;
            double minBotX = Double.POSITIVE_INFINITY, maxBotX = Double.NEGATIVE_INFINITY;
            double minBotY = Double.POSITIVE_INFINITY, maxBotY = Double.NEGATIVE_INFINITY;
            double minBotZ = Double.POSITIVE_INFINITY, maxBotZ = Double.NEGATIVE_INFINITY;

            for (int ci = 0; ci < chunks.size() && frames.size() < maxTicksCap; ci++) {
                JsonObject ch = chunks.get(ci).getAsJsonObject();
                JsonArray ticks = ch.getAsJsonArray("ticks");
                JsonArray deltas = ch.has("block_deltas") ? ch.getAsJsonArray("block_deltas") : null;
                for (int ti = 0; ti < ticks.size() && frames.size() < maxTicksCap; ti++) {
                    TickFrame tf = new TickFrame();
                    tf.tickData = ticks.get(ti).getAsJsonObject();
                    tf.blockDeltas = (ti == 0) ? deltas : null;
                    frames.add(tf);

                    JsonArray b = tf.tickData.getAsJsonArray("b");
                    double bx = b.get(0).getAsDouble();
                    double by = b.get(1).getAsDouble() + BASE_Y;
                    double bz = b.get(2).getAsDouble();
                    if (bx < minBotX) minBotX = bx; if (bx > maxBotX) maxBotX = bx;
                    if (by < minBotY) minBotY = by; if (by > maxBotY) maxBotY = by;
                    if (bz < minBotZ) minBotZ = bz; if (bz > maxBotZ) maxBotZ = bz;
                }
            }
            if (frames.isEmpty()) {
                minBotX = 0.0; maxBotX = 0.0;
                minBotY = BASE_Y; maxBotY = BASE_Y;
                minBotZ = 0.0; maxBotZ = 0.0;
            }

            // 3. For combat arenas, lay a clean flat grass apron under the stone floor (no dirt-pit walls!)
            if (isCombat) {
                BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
                BlockState dirt = Blocks.DIRT.defaultBlockState();
                for (int x = -34; x <= 34; x++) {
                    for (int z = -34; z <= 34; z++) {
                        BlockPos gp1 = new BlockPos(x, (int) BASE_Y - 1, z);
                        BlockPos gp2 = new BlockPos(x, (int) BASE_Y - 2, z);
                        sl.setBlock(gp1, grass, SILENT_SET);
                        cl.setBlock(gp1, grass, 3);
                        sl.setBlock(gp2, dirt, SILENT_SET);
                        cl.setBlock(gp2, dirt, 3);
                        globalPlacedBlocks.add(gp1);
                        globalPlacedBlocks.add(gp2);
                    }
                }
            }

            // 4. Place recorded blocks cleanly (sky/ravine float in open air; survival spans full trajectory)
            int xLo = isSurvival ? (int) Math.floor(minBotX) - 26 : -28;
            int xHi = isSurvival ? (int) Math.ceil(maxBotX) + 26 : 28;
            int yLo = isSurvival ? Math.max(-55, (int) Math.floor(minBotY) - 18) : (int) BASE_Y - 22;
            int yHi = isSurvival ? Math.min(310, (int) Math.ceil(maxBotY) + 24) : (int) BASE_Y + 30;
            int zLo = isSurvival ? (int) Math.floor(minBotZ) - 26 : -28;
            int zHi = isSurvival ? (int) Math.ceil(maxBotZ) + 26 : 28;

            JsonArray palette = episodeJson.getAsJsonArray("block_palette");
            JsonArray worldBlocks = episodeJson.getAsJsonArray("world_blocks");
            int minBlockX = Integer.MAX_VALUE, maxBlockX = Integer.MIN_VALUE;
            int minBlockY = Integer.MAX_VALUE, maxBlockY = Integer.MIN_VALUE;
            int minBlockZ = Integer.MAX_VALUE, maxBlockZ = Integer.MIN_VALUE;
            int countPlaced = 0;

            for (JsonElement el : worldBlocks) {
                JsonArray row = el.getAsJsonArray();
                int rx = row.get(0).getAsInt();
                int ry = row.get(1).getAsInt() + (int) BASE_Y;
                int rz = row.get(2).getAsInt();
                if (rx < xLo || rx > xHi || rz < zLo || rz > zHi || ry < yLo || ry > yHi) continue;
                int pid = row.get(3).getAsInt();
                if (pid <= 0 || pid >= palette.size()) continue;
                String bname = palette.get(pid).getAsString();
                if ("air".equals(bname) || "cave_air".equals(bname) || "void_air".equals(bname)) continue;
                // Filter out any stale parkour goal blocks leaked into old combat or ravine recordings
                if (isCombat && ("gold_block".equals(bname) || "emerald_block".equals(bname))) continue;
                if ("agility_ravine_bridge".equals(arenaType) && row.get(1).getAsInt() >= 0
                    && ("gold_block".equals(bname) || "emerald_block".equals(bname))) continue;

                ResourceLocation rl = ResourceLocation.tryParse(bname.contains(":") ? bname : "minecraft:" + bname);
                Block blk = rl != null ? BuiltInRegistries.BLOCK.get(rl) : Blocks.STONE;
                BlockState st = blk.defaultBlockState();
                BlockPos pos = new BlockPos(rx, ry, rz);
                sl.setBlock(pos, st, SILENT_SET);
                cl.setBlock(pos, st, 3);
                placedStageBlocks.add(pos);
                globalPlacedBlocks.add(pos);
                if ("water".equals(bname) || "flowing_water".equals(bname) || "lava".equals(bname) || "flowing_lava".equals(bname)) {
                    globalFluidBlocks.add(pos);
                }
                countPlaced++;
                if (rx < minBlockX) minBlockX = rx; if (rx > maxBlockX) maxBlockX = rx;
                if (ry < minBlockY) minBlockY = ry; if (ry > maxBlockY) maxBlockY = ry;
                if (rz < minBlockZ) minBlockZ = rz; if (rz > maxBlockZ) maxBlockZ = rz;
            }
            if (countPlaced > 0) {
                stageCenterX = 0.5 * (minBlockX + maxBlockX) + 0.5;
                stageCenterY = Math.max(BASE_Y + 1.0, 0.5 * (minBlockY + maxBlockY));
                stageCenterZ = 0.5 * (minBlockZ + maxBlockZ) + 0.5;
                stageRadius = Math.max(11.5, Math.min(16.5, 0.72 * Math.max(maxBlockX - minBlockX, maxBlockZ - minBlockZ)));
            } else {
                stageCenterX = 0.5;
                stageCenterY = BASE_Y + 1.2;
                stageCenterZ = 0.5;
                stageRadius = 13.0;
            }

            // 5. Create RemotePlayer actor for NeuroAgent — set unique ID BEFORE cl.addEntity()
            int assignedBotId = nextBotEntityId--;
            GameProfile gp = new GameProfile(UUID.randomUUID(), "NeuroAgent");
            botActor = new RemotePlayer(cl, gp);
            botActor.setId(assignedBotId);
            cl.addEntity(botActor);

            // 6. Create shared 1920x1080 TextureTarget and spawn 3 native-20fps Full HD ffmpeg encoders
            frameTarget = new TextureTarget(FRAME_W, FRAME_H, true, Minecraft.ON_OSX);

            Path backPath = outDir.resolve(epId + "_back.mp4");
            Path frontPath = outDir.resolve(epId + "_front.mp4");
            Path povPath = outDir.resolve(epId + "_pov.mp4");

            backProc = spawnEncoder(ffmpegPath, backPath);
            backIn = new BufferedOutputStream(backProc.getOutputStream(), 1 << 20);
            drainAsync(backProc);

            frontProc = spawnEncoder(ffmpegPath, frontPath);
            frontIn = new BufferedOutputStream(frontProc.getOutputStream(), 1 << 20);
            drainAsync(frontProc);

            povProc = spawnEncoder(ffmpegPath, povPath);
            povIn = new BufferedOutputStream(povProc.getOutputStream(), 1 << 20);
            drainAsync(povProc);

            // 7. Apply initial frame pose, sync spectator player to bot position, and rebuild chunk meshes
            if (!frames.isEmpty()) {
                applyTickFrame(frames.get(0));
            }
            mc.player.setPos(botActor.getX(), botActor.getY() + 2.0, botActor.getZ());
            mc.player.setOldPosAndRot();
            mc.levelRenderer.allChanged();
            settleTicks = 10;
            TurntableClientMod.LOGGER.info("[Turntable] Prepared {} ({} ticks, {} blocks, mode={})", epId, frames.size(), placedStageBlocks.size(), cameraMode);
        }

        boolean stepAndCapture() throws Exception {
            if (settleTicks > 0) {
                settleTicks--;
                mc.player.setPos(botActor.getX(), botActor.getY() + 2.0, botActor.getZ());
                mc.player.setOldPosAndRot();
                return true;
            }
            if (frameIdx >= frames.size()) {
                return false;
            }

            TickFrame tf = frames.get(frameIdx);
            applyTickFrame(tf);
            // Keep spectator near bot so frustum/lighting/chunk sections always stay active
            mc.player.setPos(botActor.getX(), botActor.getY() + 2.0, botActor.getZ());
            mc.player.setOldPosAndRot();

            int origW = mc.getWindow().getWidth();
            int origH = mc.getWindow().getHeight();
            try {
                // Resize gameRenderer & LevelRenderer post-chains (entityTarget, transparencyChain) to exact 1920x1080
                mc.getWindow().setWidth(FRAME_W);
                mc.getWindow().setHeight(FRAME_H);
                mc.gameRenderer.resize(FRAME_W, FRAME_H);

                // Smoothly track bot yaw so 3rd-person back camera feels natural without melee spin whip
                float rawYaw = botActor.getYRot();
                if (!hasSmoothYaw) {
                    smoothBackYaw = rawYaw;
                    hasSmoothYaw = true;
                } else {
                    float diff = ((rawYaw - smoothBackYaw + 540.0f) % 360.0f) - 180.0f;
                    smoothBackYaw += diff * 0.25f;
                }

                // 1. Render 3rd-Person Back (MC F5-style behind & above the agent)
                hidingLocalPlayer = true;
                botActor.setInvisible(false);
                mc.options.setCameraType(CameraType.THIRD_PERSON_BACK);
                mc.gameRenderer.setRenderHand(false);
                mc.gameRenderer.setRenderBlockOutline(false);

                double backDist = isSurvival ? 5.5 : 4.8;
                float backPitch = 22.0f;
                double backPitchRad = Math.toRadians(backPitch);
                double backYawRad = Math.toRadians(smoothBackYaw);
                double backHoriz = backDist * Math.cos(backPitchRad);
                camX = botActor.getX() + Math.sin(backYawRad) * backHoriz;
                camY = botActor.getY() + 1.5 + backDist * Math.sin(backPitchRad);
                camZ = botActor.getZ() - Math.cos(backYawRad) * backHoriz;
                camYaw = smoothBackYaw;
                camPitch = backPitch;

                renderToTarget(frameTarget, FRAME_W, FRAME_H);
                copyTargetToFlatBuffer(frameTarget, frameRgba, FRAME_W, FRAME_H);
                backIn.write(frameRgba);

                // 2. Render Front Isometric (elevated front-iso view)
                double anchorX;
                double anchorY;
                double anchorZ;
                double frontDist;
                float frontPitch;
                float frontYaw;
                if ("follow".equals(cameraMode)) {
                    anchorX = botActor.getX();
                    anchorY = botActor.getY() + 1.1;
                    anchorZ = botActor.getZ();
                    frontDist = isSurvival ? 8.0 : 7.2;
                    frontPitch = 26.0f;
                    frontYaw = smoothBackYaw + 150.0f;
                } else {
                    anchorX = stageCenterX * 0.7 + botActor.getX() * 0.3;
                    anchorY = Math.max(BASE_Y + 1.2, botActor.getY() + 1.0);
                    anchorZ = stageCenterZ * 0.7 + botActor.getZ() * 0.3;
                    frontDist = Math.max(11.5, Math.min(16.5, stageRadius));
                    frontPitch = 30.0f;
                    frontYaw = 135.0f;
                }
                double frontPitchRad = Math.toRadians(frontPitch);
                double frontYawRad = Math.toRadians(frontYaw);
                double frontHoriz = frontDist * Math.cos(frontPitchRad);
                camX = anchorX + Math.sin(frontYawRad) * frontHoriz;
                camY = anchorY + frontDist * Math.sin(frontPitchRad);
                camZ = anchorZ - Math.cos(frontYawRad) * frontHoriz;
                camYaw = frontYaw;
                camPitch = frontPitch;

                renderToTarget(frameTarget, FRAME_W, FRAME_H);
                copyTargetToFlatBuffer(frameTarget, frameRgba, FRAME_W, FRAME_H);
                frontIn.write(frameRgba);

                // 3. Render 1st-person POV (1920x1080)
                hidingLocalPlayer = false;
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

                renderToTarget(frameTarget, FRAME_W, FRAME_H);
                copyTargetToFlatBuffer(frameTarget, frameRgba, FRAME_W, FRAME_H);
                povIn.write(frameRgba);
            } finally {
                hidingLocalPlayer = false;
                overrideTarget = null;
                cameraOverrideActive = false;
                mc.gameRenderer.setRenderHand(false);
                mc.options.setCameraType(CameraType.THIRD_PERSON_BACK);
                botActor.setInvisible(false);
                mc.getWindow().setWidth(origW);
                mc.getWindow().setHeight(origH);
                mc.gameRenderer.resize(origW, origH);
                mc.getMainRenderTarget().bindWrite(true);
            }

            frameIdx++;
            return frameIdx < frames.size();
        }

        private void renderToTarget(RenderTarget target, int w, int h) {
            try {
                cameraOverrideActive = true;
                overrideTarget = target;
                target.bindWrite(true);
                RenderSystem.viewport(0, 0, w, h);
                RenderSystem.clear(org.lwjgl.opengl.GL11.GL_COLOR_BUFFER_BIT | org.lwjgl.opengl.GL11.GL_DEPTH_BUFFER_BIT, Minecraft.ON_OSX);
                PoseStack poseStack = new PoseStack();
                mc.gameRenderer.renderLevel(1.0f, System.nanoTime(), poseStack);
                target.unbindWrite();
            } finally {
                overrideTarget = null;
                cameraOverrideActive = false;
            }
        }

        private static Process spawnEncoder(String ffmpegPath, Path outPath) throws IOException {
            return new ProcessBuilder(
                ffmpegPath, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgba", "-s", FRAME_W + "x" + FRAME_H, "-r", "20", "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "8M", "-bufsize", "16M", "-g", "40",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                outPath.toString()
            ).redirectErrorStream(true).start();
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

        private static BlockState blockFromSemanticId(int semId) {
            return switch (semId) {
                case 0 -> Blocks.AIR.defaultBlockState();
                case 1 -> Blocks.STONE.defaultBlockState();
                case 2 -> Blocks.COBBLESTONE.defaultBlockState();
                case 3 -> Blocks.DIRT.defaultBlockState();
                case 4 -> Blocks.GRASS_BLOCK.defaultBlockState();
                case 5 -> Blocks.SAND.defaultBlockState();
                case 7 -> Blocks.OAK_LOG.defaultBlockState();
                case 8 -> Blocks.OAK_LEAVES.defaultBlockState();
                case 9 -> Blocks.OAK_PLANKS.defaultBlockState();
                case 10 -> Blocks.WATER.defaultBlockState();
                case 17 -> Blocks.CRAFTING_TABLE.defaultBlockState();
                case 18 -> Blocks.FURNACE.defaultBlockState();
                case 19 -> Blocks.CHEST.defaultBlockState();
                case 24 -> Blocks.STONE_BRICKS.defaultBlockState();
                default -> Blocks.COBBLESTONE.defaultBlockState();
            };
        }

        private void applyTickFrame(TickFrame tf) {
            ClientLevel cl = mc.level;
            ServerLevel sl = mc.getSingleplayerServer().overworld();
            final int SILENT_SET = 2 | 16;

            // Block deltas
            if (tf.blockDeltas != null) {
                for (JsonElement de : tf.blockDeltas) {
                    JsonArray d = de.getAsJsonArray();
                    int rx = d.get(0).getAsInt();
                    int ry = d.get(1).getAsInt() + (int) BASE_Y;
                    int rz = d.get(2).getAsInt();
                    int semId = d.get(3).getAsInt();
                    BlockState st = blockFromSemanticId(semId);
                    BlockPos pos = new BlockPos(rx, ry, rz);
                    sl.setBlock(pos, st, SILENT_SET);
                    cl.setBlock(pos, st, 3);
                    if (!st.isAir()) {
                        globalPlacedBlocks.add(pos);
                    }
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
            if (backIn != null) { backIn.flush(); backIn.close(); }
            if (frontIn != null) { frontIn.flush(); frontIn.close(); }
            if (povIn != null) { povIn.flush(); povIn.close(); }
            if (backProc != null) backProc.waitFor();
            if (frontProc != null) frontProc.waitFor();
            if (povProc != null) povProc.waitFor();
            if (frameTarget != null) frameTarget.destroyBuffers();

            writeTelemetrySidecar();
            TurntableClientMod.LOGGER.info("[Turntable] Finished {} ({} frames rendered)", epId, frameIdx);
        }

        void abort() {
            cleanupWorldEntities();
            try { if (backIn != null) backIn.close(); } catch (IOException ignored) {}
            try { if (frontIn != null) frontIn.close(); } catch (IOException ignored) {}
            try { if (povIn != null) povIn.close(); } catch (IOException ignored) {}
            if (backProc != null) backProc.destroyForcibly();
            if (frontProc != null) frontProc.destroyForcibly();
            if (povProc != null) povProc.destroyForcibly();
            if (frameTarget != null) frameTarget.destroyBuffers();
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
            int maxOutTicks = frames.size();

            for (int ci = 0; ci < chunks.size() && gTick < maxOutTicks; ci++) {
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

                for (int lt = 0; lt < ticks.size() && gTick < maxOutTicks; lt++) {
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
