package com.neurocraft.lockstep;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.ExperienceOrb;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.jetbrains.annotations.Nullable;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * Exact 1-to-1 Java port of v3 canonical sensory tensor encoders (parity with src/system2/vlaClient.ts):
 *  - Full MC 1.20.4 block registry mapping (0..1087) loaded from mc_1_20_4_vocab.json
 *  - extractProprioception20 (float[20], purely egocentric bodily state)
 *  - extractLocalVoxels & encodeVoxelsU16Base64 (15x15x15 uint16 little-endian base64)
 *  - extractEntityRadar (float[16][12], priority-sorted)
 *  - buildGoalSpecJson (frozen stationary goal conditioning vector)
 */
public final class StateEncoder {
    public static final int BLOCK_VOCAB_SIZE;
    public static final int ENTITY_OFFSET;
    public static final int ITEM_OFFSET;
    public static final int VOXEL_LEN = 15 * 15 * 15;

    private static final Map<String, Integer> BLOCK_TO_ID = new HashMap<>();
    private static final Map<Integer, String> ID_TO_BLOCK_NAME = new HashMap<>();
    private static final Map<String, Integer> ENTITY_TO_ID = new HashMap<>();
    private static final Map<String, Integer> ITEM_TO_ID = new HashMap<>();
    private static final Map<String, Integer> SKILL_TO_IDX = new HashMap<>();
    private static final List<String> SKILL_TYPES = new ArrayList<>();

    private static final Set<String> CRITICAL_BOSS_NAMES = Set.of(
        "ender_dragon", "end_crystal", "wither", "elder_guardian", "warden"
    );
    private static final Set<String> RANGED_HOSTILE_NAMES = Set.of(
        "skeleton", "stray", "blaze", "ghast", "pillager"
    );
    private static final Set<String> HOSTILE_NAMES = Set.of(
        "zombie", "husk", "drowned", "zombie_villager", "skeleton", "stray", "wither_skeleton", "bogged",
        "creeper", "spider", "cave_spider", "enderman", "witch", "blaze", "ghast", "magma_cube",
        "pillager", "vindicator", "evoker", "ravager", "illusioner", "vex", "phantom", "slime",
        "hoglin", "piglin_brute", "guardian", "elder_guardian", "shulker", "silverfish", "endermite",
        "warden", "breeze", "ender_dragon", "wither", "end_crystal"
    );

    static {
        int bvs = 1088;
        int eo = 1088;
        int io = 1280;
        try (InputStream is = StateEncoder.class.getResourceAsStream("/mc_1_20_4_vocab.json")) {
            if (is == null) {
                throw new IllegalStateException("Missing /mc_1_20_4_vocab.json in mod resources!");
            }
            JsonObject root = JsonParser.parseReader(new InputStreamReader(is, StandardCharsets.UTF_8)).getAsJsonObject();
            bvs = root.get("block_vocab_size").getAsInt();
            eo = root.get("entity_offset").getAsInt();
            io = root.get("item_offset").getAsInt();

            JsonObject bObj = root.getAsJsonObject("block_to_id");
            for (var entry : bObj.entrySet()) {
                int id = entry.getValue().getAsInt();
                BLOCK_TO_ID.put(entry.getKey(), id);
                ID_TO_BLOCK_NAME.putIfAbsent(id, entry.getKey());
            }
            JsonObject eObj = root.getAsJsonObject("entity_to_id");
            for (var entry : eObj.entrySet()) {
                ENTITY_TO_ID.put(entry.getKey(), entry.getValue().getAsInt());
            }
            JsonObject iObj = root.getAsJsonObject("item_to_id");
            for (var entry : iObj.entrySet()) {
                ITEM_TO_ID.put(entry.getKey(), entry.getValue().getAsInt());
            }
            JsonArray skArr = root.getAsJsonArray("skill_types");
            for (int i = 0; i < skArr.size(); i++) {
                String sk = skArr.get(i).getAsString();
                SKILL_TYPES.add(sk);
                SKILL_TO_IDX.put(sk, i);
            }
        } catch (Exception ex) {
            throw new RuntimeException("Failed to load mc_1_20_4_vocab.json", ex);
        }
        BLOCK_VOCAB_SIZE = bvs;
        ENTITY_OFFSET = eo;
        ITEM_OFFSET = io;
    }

    private StateEncoder() {}

    /** Vanilla yRot: 0=+Z(South), 90=-X(West), 180=-Z(North). Mineflayer yaw: 0=-Z(North), +pi/2=-X(West). */
    public static double vanillaYRotToMineflayerYaw(float yRotDeg) {
        double rad = Math.toRadians(180.0 - yRotDeg);
        rad = rad % (2.0 * Math.PI);
        if (rad > Math.PI) rad -= 2.0 * Math.PI;
        if (rad < -Math.PI) rad += 2.0 * Math.PI;
        return rad;
    }

    /** Vanilla xRot: positive=DOWN. Mineflayer pitch: positive=UP. */
    public static double vanillaXRotToMineflayerPitch(float xRotDeg) {
        return Math.max(-Math.PI / 2.0, Math.min(Math.PI / 2.0, Math.toRadians(-xRotDeg)));
    }

    public static float mineflayerYawToVanillaYRot(double mfYawRad) {
        return (float) (180.0 - Math.toDegrees(mfYawRad));
    }

    public static float mineflayerPitchToVanillaXRot(double mfPitchRad) {
        double deg = -Math.toDegrees(mfPitchRad);
        return (float) Math.max(-90.0, Math.min(90.0, deg));
    }

    public static String cleanMcName(@Nullable String name) {
        if (name == null) return "";
        String s = name.trim().toLowerCase(Locale.ROOT);
        if (s.startsWith("minecraft:")) {
            s = s.substring("minecraft:".length());
        }
        return s;
    }

    public static int mapBlockNameToCanonicalId(@Nullable String name) {
        String c = cleanMcName(name);
        if (c.isEmpty()) return 0;
        return BLOCK_TO_ID.getOrDefault(c, 0);
    }

    public static int mapBlockToCanonicalId(Block block) {
        ResourceLocation key = BuiltInRegistries.BLOCK.getKey(block);
        String n = key != null ? key.getPath().toLowerCase(Locale.ROOT) : "air";
        return BLOCK_TO_ID.getOrDefault(n, 0);
    }

    public static net.minecraft.world.level.block.state.BlockState mapCanonicalIdToBlockState(int canonicalId) {
        if (canonicalId <= 0) return net.minecraft.world.level.block.Blocks.AIR.defaultBlockState();
        String name = ID_TO_BLOCK_NAME.get(canonicalId);
        if (name == null || name.isEmpty() || "air".equals(name)) {
            return net.minecraft.world.level.block.Blocks.AIR.defaultBlockState();
        }
        return BuiltInRegistries.BLOCK
            .getOptional(new ResourceLocation("minecraft", name))
            .map(Block::defaultBlockState)
            .orElse(net.minecraft.world.level.block.Blocks.STONE.defaultBlockState());
    }

    public static int[] resolveTargetIds(@Nullable String targetName) {
        String c = cleanMcName(targetName);
        if (c.isEmpty() || "none".equals(c) || "air".equals(c)) {
            return new int[]{0, 0};
        }
        Integer bid = BLOCK_TO_ID.get(c);
        if (bid != null) {
            return new int[]{bid, bid};
        }
        Integer eid = ENTITY_TO_ID.get(c);
        if (eid != null) {
            return new int[]{0, eid > 0 ? ENTITY_OFFSET + eid : 0};
        }
        Integer iid = ITEM_TO_ID.get(c);
        if (iid != null) {
            return new int[]{0, iid > 0 ? ITEM_OFFSET + iid : 0};
        }
        return new int[]{0, 0};
    }

    private static String entityName(Entity e) {
        ResourceLocation key = BuiltInRegistries.ENTITY_TYPE.getKey(e.getType());
        return key != null ? key.getPath().toLowerCase(Locale.ROOT) : "";
    }

    private static boolean isHostileEntity(Entity e, String name) {
        return (e instanceof Enemy) || HOSTILE_NAMES.contains(name);
    }

    private static int entityPriority(Entity e, String name) {
        if (CRITICAL_BOSS_NAMES.contains(name)) return 0;
        if ("creeper".equals(name)) return 1;
        if (RANGED_HOSTILE_NAMES.contains(name)) return 2;
        if (isHostileEntity(e, name)) return 3;
        if (e instanceof LockstepBotActor) return 4;
        return 5;
    }

    private static float clamp(double v, double lo, double hi) {
        return (float) Math.max(lo, Math.min(hi, v));
    }

    /**
     * Purely egocentric 20-dim bodily proprioception vector matching vlaClient.ts extractProprioception20.
     */
    public static float[] extractProprioception20(ServerLevel level, LockstepBotActor bot, int targetBlockId) {
        float[] v = new float[20];
        v[0] = clamp(bot.getHealth() / 20.0, 0.0, 1.0);
        v[1] = clamp(bot.getFoodData().getFoodLevel() / 20.0, 0.0, 1.0);
        v[2] = clamp(bot.getAirSupply() / 300.0, 0.0, 1.0);
        v[3] = clamp(vanillaYRotToMineflayerYaw(bot.getYRot()) / Math.PI, -1.0, 1.0);
        v[4] = clamp(vanillaXRotToMineflayerPitch(bot.getXRot()) / (Math.PI / 2.0), -1.0, 1.0);

        Vec3 vel = bot.getDeltaMovement();
        v[5] = clamp(vel.x, -1.0, 1.0);
        v[6] = clamp(vel.y, -1.0, 1.0);
        v[7] = clamp(vel.z, -1.0, 1.0);
        v[8] = bot.onGround() ? 1.0f : 0.0f;
        v[9] = bot.isInWater() ? 1.0f : 0.0f;
        v[10] = bot.isInLava() ? 1.0f : 0.0f;
        v[11] = bot.isUsingItem() ? 1.0f : 0.0f;
        v[12] = bot.getAttackStrengthScale(0.5f) >= 0.7f ? 1.0f : 0.0f;
        v[13] = bot.getMiningProgress01();

        ItemStack main = bot.getMainHandItem();
        ItemStack off = bot.getOffhandItem();
        String mainName = BuiltInRegistries.ITEM.getKey(main.getItem()).getPath().toLowerCase(Locale.ROOT);
        String offName = BuiltInRegistries.ITEM.getKey(off.getItem()).getPath().toLowerCase(Locale.ROOT);

        v[14] = mainName.contains("sword") ? 1.0f : 0.0f;
        v[15] = offName.contains("shield") ? 1.0f : 0.0f;
        v[16] = mainName.contains("bow") ? 1.0f : 0.0f;
        v[17] = mainName.contains("pickaxe") ? 1.0f : (mainName.contains("_axe") ? 0.5f : 0.0f);
        v[18] = bot.getHeldBlockItemType01();

        int crosshairId = bot.getCrosshairBlockCanonicalId();
        if (crosshairId <= 0) {
            v[19] = 0.0f;
        } else if (targetBlockId > 0 && crosshairId == targetBlockId) {
            v[19] = 1.0f;
        } else {
            v[19] = 0.5f;
        }
        return v;
    }

    public static int[] extractLocalVoxels(ServerLevel level, LockstepBotActor bot) {
        int[] voxels = new int[VOXEL_LEN];
        int bx = (int) Math.floor(bot.getX());
        int by = (int) Math.floor(bot.getY());
        int bz = (int) Math.floor(bot.getZ());
        BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();
        int idx = 0;
        for (int dx = -7; dx <= 7; dx++) {
            for (int dy = -3; dy <= 11; dy++) {
                for (int dz = -7; dz <= 7; dz++) {
                    mpos.set(bx + dx, by + dy, bz + dz);
                    voxels[idx++] = mapBlockToCanonicalId(level.getBlockState(mpos).getBlock());
                }
            }
        }
        return voxels;
    }

    public static String encodeVoxelsU16Base64(int[] voxels) {
        ByteBuffer buf = ByteBuffer.allocate(VOXEL_LEN * 2).order(ByteOrder.LITTLE_ENDIAN);
        int n = Math.min(VOXEL_LEN, voxels.length);
        for (int i = 0; i < n; i++) {
            buf.putShort((short) (voxels[i] & 0xFFFF));
        }
        for (int i = n; i < VOXEL_LEN; i++) {
            buf.putShort((short) 0);
        }
        return Base64.getEncoder().encodeToString(buf.array());
    }

    public static float[][] extractEntityRadar(ServerLevel level, LockstepBotActor bot) {
        float[][] radar = new float[16][12];
        Vec3 botPos = bot.position();
        AABB box = bot.getBoundingBox().inflate(128.0);
        List<Entity> all = level.getEntities(bot, box, e -> {
            if (!e.isAlive() || e == bot || (e instanceof ExperienceOrb)) return false;
            String n = entityName(e);
            double maxRange = CRITICAL_BOSS_NAMES.contains(n) ? 128.0 : 48.0;
            return e.position().distanceTo(botPos) <= maxRange;
        });
        all.sort((a, b) -> {
            String na = entityName(a);
            String nb = entityName(b);
            int pa = entityPriority(a, na);
            int pb = entityPriority(b, nb);
            if (pa != pb) return Integer.compare(pa, pb);
            return Double.compare(a.position().distanceToSqr(botPos), b.position().distanceToSqr(botPos));
        });

        int count = Math.min(16, all.size());
        for (int i = 0; i < count; i++) {
            Entity e = all.get(i);
            String name = entityName(e);
            Vec3 ep = e.position();
            Vec3 ev = e.getDeltaMovement();
            boolean hostile = isHostileEntity(e, name);
            boolean creeper = "creeper".equals(name);
            boolean skel = "skeleton".equals(name) || "stray".equals(name);
            boolean boss = CRITICAL_BOSS_NAMES.contains(name);
            float fuseOrItem = (creeper && e instanceof Creeper c && c.getSwellDir() > 0) ? 1.0f
                : ("item".equals(name) ? 0.5f : 0.0f);

            radar[i][0] = clamp((ep.x - botPos.x) / 32.0, -1.0, 1.0);
            radar[i][1] = clamp((ep.y - botPos.y) / 16.0, -1.0, 1.0);
            radar[i][2] = clamp((ep.z - botPos.z) / 32.0, -1.0, 1.0);
            radar[i][3] = clamp(ep.distanceTo(botPos) / 32.0, 0.0, 1.0);
            radar[i][4] = clamp(ev.x, -1.0, 1.0);
            radar[i][5] = clamp(ev.y, -1.0, 1.0);
            radar[i][6] = clamp(ev.z, -1.0, 1.0);
            radar[i][7] = hostile ? 1.0f : 0.0f;
            radar[i][8] = creeper ? 1.0f : 0.0f;
            radar[i][9] = skel ? 1.0f : 0.0f;
            radar[i][10] = boss ? 1.0f : 0.0f;
            radar[i][11] = fuseOrItem;
        }
        return radar;
    }

    public static JsonObject buildGoalSpecJson(
        @Nullable String skillType,
        @Nullable String targetName,
        Vec3 botPos,
        @Nullable Vec3 targetPos
    ) {
        String cleanSkill = cleanMcName(skillType);
        int skillIdx = SKILL_TO_IDX.getOrDefault(cleanSkill, SKILL_TO_IDX.getOrDefault("explore", 6));
        String canonicalSkill = skillIdx < SKILL_TYPES.size() ? SKILL_TYPES.get(skillIdx) : "explore";
        int[] ids = resolveTargetIds(targetName);

        JsonArray relArr = new JsonArray(5);
        if (targetPos != null) {
            double dx = targetPos.x - botPos.x;
            double dy = targetPos.y - botPos.y;
            double dz = targetPos.z - botPos.z;
            double dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
            relArr.add(clamp(dx / 16.0, -1.0, 1.0));
            relArr.add(clamp(dy / 8.0, -1.0, 1.0));
            relArr.add(clamp(dz / 16.0, -1.0, 1.0));
            relArr.add(clamp(dist / 32.0, 0.0, 1.0));
            relArr.add(1.0f);
        } else {
            for (int k = 0; k < 5; k++) relArr.add(0.0f);
        }

        JsonObject g = new JsonObject();
        g.addProperty("skill_idx", skillIdx);
        g.addProperty("skill_type", canonicalSkill);
        g.add("target_rel_pos", relArr);
        g.addProperty("target_block_id", ids[0]);
        g.addProperty("target_id", ids[1]);
        return g;
    }
}
