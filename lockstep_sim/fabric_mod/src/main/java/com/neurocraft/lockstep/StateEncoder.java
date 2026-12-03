package com.neurocraft.lockstep;

import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.ExperienceOrb;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.jetbrains.annotations.Nullable;

import java.util.*;

/**
 * Exact 1-to-1 Java port of src/system2/vlaClient.ts sensory tensor encoders:
 *  - mapBlockNameToSemanticId (32-class 0..31)
 *  - extractProprioception (float[24], Mineflayer yaw/pitch frame)
 *  - extractLocalVoxels (int[3375] over dx=-7..7, dy=-3..11, dz=-7..7)
 *  - extractEntityRadar (float[16][12], priority-sorted)
 */
public final class StateEncoder {
    private static final Map<String, Integer> SEMANTIC_BLOCK_VOCAB = new HashMap<>();
    private static final Set<String> CRITICAL_BOSS_NAMES = Set.of(
        "ender_dragon", "end_crystal", "wither", "elder_guardian", "warden"
    );
    private static final Set<String> HOSTILE_NAMES = Set.of(
        "zombie", "husk", "drowned", "zombie_villager", "skeleton", "stray", "wither_skeleton", "bogged",
        "creeper", "spider", "cave_spider", "enderman", "witch", "blaze", "ghast", "magma_cube",
        "pillager", "vindicator", "evoker", "ravager", "illusioner", "vex", "phantom", "slime",
        "hoglin", "piglin_brute", "guardian", "elder_guardian", "shulker", "silverfish", "endermite",
        "warden", "breeze", "ender_dragon", "wither", "end_crystal"
    );

    static {
        SEMANTIC_BLOCK_VOCAB.put("air", 0);
        SEMANTIC_BLOCK_VOCAB.put("cave_air", 0);
        SEMANTIC_BLOCK_VOCAB.put("void_air", 0);
        SEMANTIC_BLOCK_VOCAB.put("stone", 1);
        SEMANTIC_BLOCK_VOCAB.put("cobblestone", 2);
        SEMANTIC_BLOCK_VOCAB.put("dirt", 3);
        SEMANTIC_BLOCK_VOCAB.put("grass_block", 4);
        SEMANTIC_BLOCK_VOCAB.put("sand", 5);
        SEMANTIC_BLOCK_VOCAB.put("gravel", 5);
        SEMANTIC_BLOCK_VOCAB.put("clay", 6);
        SEMANTIC_BLOCK_VOCAB.put("oak_log", 7);
        SEMANTIC_BLOCK_VOCAB.put("spruce_log", 7);
        SEMANTIC_BLOCK_VOCAB.put("birch_log", 7);
        SEMANTIC_BLOCK_VOCAB.put("oak_leaves", 8);
        SEMANTIC_BLOCK_VOCAB.put("oak_planks", 9);
        SEMANTIC_BLOCK_VOCAB.put("water", 10);
        SEMANTIC_BLOCK_VOCAB.put("flowing_water", 10);
        SEMANTIC_BLOCK_VOCAB.put("lava", 11);
        SEMANTIC_BLOCK_VOCAB.put("flowing_lava", 11);
        SEMANTIC_BLOCK_VOCAB.put("coal_ore", 12);
        SEMANTIC_BLOCK_VOCAB.put("deepslate_coal_ore", 12);
        SEMANTIC_BLOCK_VOCAB.put("iron_ore", 13);
        SEMANTIC_BLOCK_VOCAB.put("deepslate_iron_ore", 13);
        SEMANTIC_BLOCK_VOCAB.put("gold_ore", 14);
        SEMANTIC_BLOCK_VOCAB.put("deepslate_gold_ore", 14);
        SEMANTIC_BLOCK_VOCAB.put("diamond_ore", 15);
        SEMANTIC_BLOCK_VOCAB.put("deepslate_diamond_ore", 15);
        SEMANTIC_BLOCK_VOCAB.put("redstone_ore", 16);
        SEMANTIC_BLOCK_VOCAB.put("emerald_ore", 16);
        SEMANTIC_BLOCK_VOCAB.put("lapis_ore", 16);
        SEMANTIC_BLOCK_VOCAB.put("copper_ore", 16);
        SEMANTIC_BLOCK_VOCAB.put("crafting_table", 17);
        SEMANTIC_BLOCK_VOCAB.put("furnace", 18);
        SEMANTIC_BLOCK_VOCAB.put("smoker", 18);
        SEMANTIC_BLOCK_VOCAB.put("blast_furnace", 18);
        SEMANTIC_BLOCK_VOCAB.put("chest", 19);
        SEMANTIC_BLOCK_VOCAB.put("trapped_chest", 19);
        SEMANTIC_BLOCK_VOCAB.put("barrel", 19);
        SEMANTIC_BLOCK_VOCAB.put("ender_chest", 19);
        SEMANTIC_BLOCK_VOCAB.put("torch", 20);
        SEMANTIC_BLOCK_VOCAB.put("wall_torch", 20);
        SEMANTIC_BLOCK_VOCAB.put("lantern", 20);
        SEMANTIC_BLOCK_VOCAB.put("bedrock", 21);
        SEMANTIC_BLOCK_VOCAB.put("obsidian", 22);
        SEMANTIC_BLOCK_VOCAB.put("crying_obsidian", 22);
        SEMANTIC_BLOCK_VOCAB.put("glass", 23);
        SEMANTIC_BLOCK_VOCAB.put("stone_bricks", 24);
        SEMANTIC_BLOCK_VOCAB.put("bricks", 24);
        SEMANTIC_BLOCK_VOCAB.put("ladder", 25);
        SEMANTIC_BLOCK_VOCAB.put("vine", 25);
        SEMANTIC_BLOCK_VOCAB.put("farmland", 26);
        SEMANTIC_BLOCK_VOCAB.put("wheat", 27);
        SEMANTIC_BLOCK_VOCAB.put("carrots", 27);
        SEMANTIC_BLOCK_VOCAB.put("potatoes", 27);
        SEMANTIC_BLOCK_VOCAB.put("beetroots", 27);
        SEMANTIC_BLOCK_VOCAB.put("gold_block", 28);
        SEMANTIC_BLOCK_VOCAB.put("emerald_block", 29);
        SEMANTIC_BLOCK_VOCAB.put("diamond_block", 29);
        SEMANTIC_BLOCK_VOCAB.put("end_stone", 30);
        SEMANTIC_BLOCK_VOCAB.put("netherrack", 30);
        SEMANTIC_BLOCK_VOCAB.put("soul_sand", 30);
        SEMANTIC_BLOCK_VOCAB.put("lever", 31);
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

    public static int mapBlockToSemanticId(Block block) {
        ResourceLocation key = BuiltInRegistries.BLOCK.getKey(block);
        String n = key != null ? key.getPath().toLowerCase(Locale.ROOT) : "air";
        Integer exact = SEMANTIC_BLOCK_VOCAB.get(n);
        if (exact != null) return exact;
        if (n.contains("air")) return 0;
        if (n.contains("cobble")) return 2;
        if (n.contains("dirt")) return 3;
        if (n.contains("sand")) return 5;
        if (n.endsWith("_log") || n.endsWith("_stem") || n.endsWith("_wood")) return 7;
        if (n.contains("leaves")) return 8;
        if (n.endsWith("_planks")) return 9;
        if (n.contains("water")) return 10;
        if (n.contains("lava")) return 11;
        if (n.contains("coal_ore")) return 12;
        if (n.contains("iron_ore")) return 13;
        if (n.contains("gold_ore")) return 14;
        if (n.contains("diamond_ore")) return 15;
        if (n.contains("redstone_ore") || n.contains("emerald_ore") || n.contains("lapis_ore") || n.contains("copper_ore")) return 16;
        if (n.contains("furnace") || n.contains("smoker")) return 18;
        if (n.contains("chest") || n.contains("barrel")) return 19;
        if (n.contains("torch") || n.contains("lantern")) return 20;
        if (n.contains("obsidian")) return 22;
        if (n.contains("glass")) return 23;
        if (n.contains("stone") || n.contains("brick") || n.contains("deepslate")) return 24;
        if (n.contains("ladder") || n.contains("vine")) return 25;
        if (n.contains("lever") || n.contains("button") || n.contains("door") || n.contains("bed") || n.contains("pressure_plate")) return 31;
        return 24;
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
        if ("skeleton".equals(name) || "stray".equals(name) || "blaze".equals(name) || "ghast".equals(name) || "pillager".equals(name)) return 2;
        if (isHostileEntity(e, name)) return 3;
        if (e instanceof LockstepBotActor) return 4;
        return 5;
    }

    private static float clamp(double v, double lo, double hi) {
        return (float) Math.max(lo, Math.min(hi, v));
    }

    public static float[] extractProprioception(ServerLevel level, LockstepBotActor bot, @Nullable Vec3 targetPos) {
        float[] v = new float[24];
        v[0] = clamp(bot.getHealth() / 20.0, 0.0, 1.0);
        v[1] = clamp(bot.getFoodData().getFoodLevel() / 20.0, 0.0, 1.0);
        v[2] = clamp(vanillaYRotToMineflayerYaw(bot.getYRot()) / Math.PI, -1.0, 1.0);
        v[3] = clamp(vanillaXRotToMineflayerPitch(bot.getXRot()) / (Math.PI / 2.0), -1.0, 1.0);

        Vec3 vel = bot.getDeltaMovement();
        v[4] = clamp(vel.x, -1.0, 1.0);
        v[5] = clamp(vel.y, -1.0, 1.0);
        v[6] = clamp(vel.z, -1.0, 1.0);
        v[7] = bot.onGround() ? 1.0f : 0.0f;
        v[8] = bot.isInWater() ? 1.0f : 0.0f;

        Vec3 pos = bot.position();
        AABB search = bot.getBoundingBox().inflate(32.0);
        List<Entity> nearby = level.getEntities(bot, search, e -> e.isAlive() && isHostileEntity(e, entityName(e)));
        Entity nearestHostile = null;
        double minDist = 32.0;
        for (Entity e : nearby) {
            double d = e.position().distanceTo(pos);
            if (d < minDist) {
                minDist = d;
                nearestHostile = e;
            }
        }

        if (targetPos != null) {
            v[9] = clamp((targetPos.x - pos.x) / 16.0, -1.0, 1.0);
            v[10] = clamp((targetPos.y - pos.y) / 8.0, -1.0, 1.0);
            v[11] = clamp((targetPos.z - pos.z) / 16.0, -1.0, 1.0);
            v[12] = clamp(targetPos.distanceTo(pos) / 32.0, 0.0, 1.0);
        } else if (nearestHostile != null) {
            Vec3 hp = nearestHostile.position();
            v[9] = clamp((hp.x - pos.x) / 16.0, -1.0, 1.0);
            v[10] = clamp((hp.y - pos.y) / 8.0, -1.0, 1.0);
            v[11] = clamp((hp.z - pos.z) / 16.0, -1.0, 1.0);
            v[12] = clamp(minDist / 32.0, 0.0, 1.0);
        }

        v[13] = (nearestHostile instanceof Creeper && minDist < 4.5) ? 1.0f : 0.0f;

        ItemStack main = bot.getMainHandItem();
        ItemStack off = bot.getOffhandItem();
        String mainName = BuiltInRegistries.ITEM.getKey(main.getItem()).getPath().toLowerCase(Locale.ROOT);
        String offName = BuiltInRegistries.ITEM.getKey(off.getItem()).getPath().toLowerCase(Locale.ROOT);
        v[14] = mainName.contains("sword") ? 1.0f : 0.0f;
        v[15] = offName.contains("shield") ? 1.0f : 0.0f;
        v[16] = mainName.contains("bow") ? 1.0f : 0.0f;
        v[17] = mainName.contains("pickaxe") ? 1.0f : 0.0f;
        v[18] = clamp(bot.getCrosshairBlockSemanticId() / 31.0, 0.0, 1.0);
        v[19] = bot.getMiningProgress01();
        v[20] = bot.getHeldBlockItemType01();
        v[21] = bot.getAttackStrengthScale(0.5f) >= 0.7f ? 1.0f : 0.0f;
        v[22] = (mainName.contains("_axe") && !mainName.contains("pickaxe")) ? 1.0f : 0.0f;
        int occupiedSlots = 0;
        for (int slot = 0; slot < 36; slot++) {
            if (!bot.getInventory().getItem(slot).isEmpty()) {
                occupiedSlots++;
            }
        }
        v[23] = clamp(occupiedSlots / 36.0, 0.0, 1.0);
        return v;
    }

    public static int[] extractLocalVoxels(ServerLevel level, LockstepBotActor bot) {
        int[] voxels = new int[3375];
        int bx = (int) Math.floor(bot.getX());
        int by = (int) Math.floor(bot.getY());
        int bz = (int) Math.floor(bot.getZ());
        BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();
        int idx = 0;
        for (int dx = -7; dx <= 7; dx++) {
            for (int dy = -3; dy <= 11; dy++) {
                for (int dz = -7; dz <= 7; dz++) {
                    mpos.set(bx + dx, by + dy, bz + dz);
                    voxels[idx++] = mapBlockToSemanticId(level.getBlockState(mpos).getBlock());
                }
            }
        }
        return voxels;
    }

    public static float[][] extractEntityRadar(ServerLevel level, LockstepBotActor bot) {
        float[][] radar = new float[16][12];
        Vec3 botPos = bot.position();
        AABB box = bot.getBoundingBox().inflate(48.0);
        List<Entity> all = level.getEntities(bot, box, e -> e.isAlive() && e != bot && !(e instanceof ExperienceOrb));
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
            radar[i][4] = (float) ev.x;
            radar[i][5] = (float) ev.y;
            radar[i][6] = (float) ev.z;
            radar[i][7] = hostile ? 1.0f : 0.0f;
            radar[i][8] = creeper ? 1.0f : 0.0f;
            radar[i][9] = skel ? 1.0f : 0.0f;
            radar[i][10] = boss ? 1.0f : 0.0f;
            radar[i][11] = fuseOrItem;
        }
        return radar;
    }
}
