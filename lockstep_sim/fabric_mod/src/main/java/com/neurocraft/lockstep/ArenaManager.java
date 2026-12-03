package com.neurocraft.lockstep;

import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.monster.Skeleton;
import net.minecraft.world.entity.monster.Spider;
import net.minecraft.world.entity.monster.Zombie;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.List;

/**
 * Manages N parallel sharded motor arenas inside one Mojang 1.20.4 Fabric server.
 * Zero procedural crutches: pure Mojang physics, mob AI, and dense physics reward shaping.
 */
public class ArenaManager {
    public static final int ARENA_SPACING = 80;
    public static final int BASE_Y = 64;

    public static class ArenaSlot {
        public final int id;
        public final int originX;
        public final int originY;
        public final int originZ;
        public final LockstepBotActor bot;
        public String arenaType = "combat_zombie_skirmish";
        public int difficulty = 2;
        public int bridgeGapEndZ = 7;
        public String toolName = "engage_combat";
        public String goalSkillType = "combat";
        public String goalTargetName = "zombie";
        public @Nullable Vec3 goalPos = null;
        public int chunksElapsed = 0;
        public int maxChunks = 35;
        public double prevGoalDist = 0.0;
        public int prevBridgeCount = 0;
        public double totalMobHpStart = 0.0;
        public double episodeDamageDealt = 0.0;
        public double episodeDamageTaken = 0.0;
        public int episodeKills = 0;
        public int initialMobCount = 0;
        public boolean done = false;
        public boolean passed = false;

        ArenaSlot(int id, int ox, int oy, int oz, LockstepBotActor bot) {
            this.id = id;
            this.originX = ox;
            this.originY = oy;
            this.originZ = oz;
            this.bot = bot;
        }
    }

    private final List<ArenaSlot> arenas = new ArrayList<>();
    private final MinecraftServer server;
    private final ServerLevel level;

    public ArenaManager(MinecraftServer server) {
        this.server = server;
        this.level = server.overworld();
    }

    public List<ArenaSlot> getArenas() {
        return arenas;
    }

    public void initArenas(List<String> arenaTypes) {
        initArenas(arenaTypes, null);
    }

    public void initArenas(List<String> arenaTypes, @Nullable List<Integer> difficulties) {
        // Clear any previous bots
        for (ArenaSlot slot : arenas) {
            slot.bot.discard();
        }
        arenas.clear();

        // Keep daytime, clear weather & disable wild mob spawning inside gym arenas
        level.setDayTime(6000);
        level.setWeatherParameters(100000, 0, false, false);
        level.getGameRules().getRule(net.minecraft.world.level.GameRules.RULE_DOMOBSPAWNING).set(false, server);
        level.getGameRules().getRule(net.minecraft.world.level.GameRules.RULE_DAYLIGHT).set(false, server);
        level.getGameRules().getRule(net.minecraft.world.level.GameRules.RULE_WEATHER_CYCLE).set(false, server);
        List<Entity> staleEntities = new ArrayList<>();
        for (Entity e : level.getAllEntities()) {
            if (e != null && !(e instanceof LockstepBotActor)) {
                staleEntities.add(e);
            }
        }
        for (Entity e : staleEntities) {
            e.discard();
        }

        // Phase 1: Force-load 4x4 80-block grid centered around spawn (-120,-40,+40,+120 => chunks -9..+8, inside permanent spawn chunks)
        for (int i = 0; i < arenaTypes.size(); i++) {
            int ox = ((i % 4) - 2) * ARENA_SPACING + 40;
            int oy = BASE_Y;
            int oz = ((i / 4) - 2) * ARENA_SPACING + 40;
            ChunkPos centerChunk = new ChunkPos(new BlockPos(ox, oy, oz));
            level.getChunkSource().addRegionTicket(
                net.minecraft.server.level.TicketType.START,
                centerChunk,
                3,
                net.minecraft.util.Unit.INSTANCE
            );
            for (int cx = -2; cx <= 2; cx++) {
                for (int cz = -2; cz <= 2; cz++) {
                    level.setChunkForced(centerChunk.x + cx, centerChunk.z + cz, true);
                    level.getChunk(centerChunk.x + cx, centerChunk.z + cz);
                }
            }
        }
        // Advance 3 ticks so ChunkMap promotes all arenas cleanly
        server.tickServer(() -> false);
        server.tickServer(() -> false);
        server.tickServer(() -> false);
        List<Entity> loadedStaleEntities = new ArrayList<>();
        for (Entity e : level.getAllEntities()) {
            if (e != null && !(e instanceof LockstepBotActor)) {
                loadedStaleEntities.add(e);
            }
        }
        for (Entity e : loadedStaleEntities) {
            e.discard();
        }
        int entityTickingCount = 0;
        for (int i = 0; i < arenaTypes.size(); i++) {
            int ox = ((i % 4) - 2) * ARENA_SPACING + 40;
            int oz = ((i / 4) - 2) * ARENA_SPACING + 40;
            if (level.isPositionEntityTicking(new BlockPos(ox, BASE_Y, oz - 4))
                && level.isPositionEntityTicking(new BlockPos(ox, BASE_Y, oz + 4))) {
                entityTickingCount++;
            }
        }
        LockstepMod.LOGGER.info("[ArenaManager] initArenas entityTicking={}/{}", entityTickingCount, arenaTypes.size());

        // Phase 2: Spawn bots and initialize arenas
        for (int i = 0; i < arenaTypes.size(); i++) {
            int ox = ((i % 4) - 2) * ARENA_SPACING + 40;
            int oy = BASE_Y;
            int oz = ((i / 4) - 2) * ARENA_SPACING + 40;

            LockstepBotActor bot = new LockstepBotActor(server, level, "LockBot_" + i);
            level.addNewPlayer(bot);
            ArenaSlot slot = new ArenaSlot(i, ox, oy, oz, bot);
            arenas.add(slot);
            int diff = (difficulties != null && i < difficulties.size()) ? difficulties.get(i) : 2;
            resetArena(i, arenaTypes.get(i), diff);
        }
    }

    public void resetArena(int arenaId, String arenaType) {
        resetArena(arenaId, arenaType, 2);
    }

    public void resetArena(int arenaId, String arenaType, int difficulty) {
        int clampedDiff = Math.max(0, Math.min(3, difficulty));
        ArenaSlot s = arenas.get(arenaId);
        s.arenaType = arenaType;
        s.difficulty = clampedDiff;
        s.bridgeGapEndZ = 7;
        s.chunksElapsed = 0;
        s.done = false;
        s.passed = false;
        s.goalPos = null;
        s.prevBridgeCount = 0;
        s.totalMobHpStart = 0.0;
        s.episodeDamageDealt = 0.0;
        s.episodeDamageTaken = 0.0;
        s.episodeKills = 0;
        s.initialMobCount = 0;

        int ox = s.originX;
        int oy = s.originY;
        int oz = s.originZ;

        // Clear all non-bot entities inside arena bounds
        AABB clearBox = new AABB(ox - 24, oy - 16, oz - 24, ox + 24, oy + 24, oz + 24);
        for (Entity e : level.getEntities(s.bot, clearBox, ent -> !(ent instanceof LockstepBotActor))) {
            e.discard();
        }

        // Reset floor & wider air volume cleanly across all difficulty levels (supports diff=3 up to z+20)
        fill(ox - 16, oy - 1, oz - 16, ox + 16, oy - 1, oz + 20, Blocks.AIR);
        fill(ox - 12, oy - 1, oz - 12, ox + 12, oy - 1, oz + 12, Blocks.STONE);
        fill(ox - 16, oy, oz - 16, ox + 16, oy + 12, oz + 20, Blocks.AIR);

        switch (arenaType) {
            case "agility_sky_parkour" -> setupParkourArena(s);
            case "agility_ravine_bridge" -> setupBridgeArena(s);
            case "combat_skeleton_duel" -> setupSkeletonArena(s);
            case "combat_creeper_kiting" -> setupCreeperArena(s);
            case "combat_spider_swarm" -> setupSpiderArena(s);
            case "pvp_duel_melee" -> setupPvpArena(s);
            default -> setupZombieArena(s);
        }

        if (s.goalPos != null) {
            s.prevGoalDist = s.bot.position().distanceTo(s.goalPos);
        }
        s.bot.syncEquipmentAttributes();
        level.getChunkSource().move(s.bot);
    }

    private void fill(int x1, int y1, int z1, int x2, int y2, int z2, Block block) {
        BlockPos.MutableBlockPos p = new BlockPos.MutableBlockPos();
        for (int x = x1; x <= x2; x++) {
            for (int y = y1; y <= y2; y++) {
                for (int z = z1; z <= z2; z++) {
                    p.set(x, y, z);
                    level.setBlock(p, block.defaultBlockState(), 2);
                }
            }
        }
    }

    private void buildArenaWalls(int ox, int oy, int oz) {
        fill(ox - 10, oy, oz - 10, ox + 10, oy + 4, oz - 10, Blocks.STONE_BRICKS);
        fill(ox - 10, oy, oz + 10, ox + 10, oy + 4, oz + 10, Blocks.STONE_BRICKS);
        fill(ox - 10, oy, oz - 10, ox - 10, oy + 4, oz + 10, Blocks.STONE_BRICKS);
        fill(ox + 10, oy, oz - 10, ox + 10, oy + 4, oz + 10, Blocks.STONE_BRICKS);
        // 1-block inward lip at oy+4 stops spiders from climbing out while keeping sky/camera open
        fill(ox - 9, oy + 4, oz - 9, ox + 9, oy + 4, oz - 9, Blocks.STONE_BRICKS);
        fill(ox - 9, oy + 4, oz + 9, ox + 9, oy + 4, oz + 9, Blocks.STONE_BRICKS);
        fill(ox - 9, oy + 4, oz - 9, ox - 9, oy + 4, oz + 9, Blocks.STONE_BRICKS);
        fill(ox + 9, oy + 4, oz - 9, ox + 9, oy + 4, oz + 9, Blocks.STONE_BRICKS);
    }

    private void setupZombieArena(ArenaSlot s) {
        s.toolName = "engage_combat";
        s.goalSkillType = "combat";
        s.goalTargetName = "zombie";
        s.maxChunks = 280;
        buildArenaWalls(s.originX, s.originY, s.originZ);
        double spawnZ = s.difficulty == 0 ? 1.5 : (s.difficulty == 1 ? 2.5 : 3.5);
        s.bot.resetForArena(s.originX + 0.5, s.originY, s.originZ - (s.difficulty <= 1 ? 2.5 : 4.5), 0.0f, 0.0f);
        s.bot.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        s.bot.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));
        s.bot.setItemSlot(EquipmentSlot.CHEST, new ItemStack(Items.IRON_CHESTPLATE));

        int count = s.difficulty >= 3 ? 2 : 1;
        double totalHp = 0.0;
        int spawned = 0;
        for (int i = 0; i < count; i++) {
            Zombie z = EntityType.ZOMBIE.create(level);
            if (z != null) {
                z.moveTo(s.originX + 0.5 + (count > 1 ? (i == 0 ? -1.5 : 1.5) : 0.0), s.originY, s.originZ + spawnZ, 180.0f, 0.0f);
                z.setItemSlot(EquipmentSlot.HEAD, new ItemStack(Items.LEATHER_HELMET));
                if (s.difficulty == 0) z.setHealth(z.getMaxHealth() * 0.5f);
                else if (s.difficulty == 1) z.setHealth(z.getMaxHealth() * 0.75f);
                z.setPersistenceRequired();
                z.setTarget(s.bot);
                level.addFreshEntity(z);
                totalHp += z.getHealth();
                spawned++;
            }
        }
        s.totalMobHpStart = totalHp;
        s.initialMobCount = spawned;
    }

    private void setupSkeletonArena(ArenaSlot s) {
        s.toolName = "engage_combat";
        s.goalSkillType = "combat";
        s.goalTargetName = "skeleton";
        s.maxChunks = 320;
        buildArenaWalls(s.originX, s.originY, s.originZ);
        double spawnZ = s.difficulty == 0 ? 2.0 : (s.difficulty == 1 ? 3.5 : 4.5);
        s.bot.resetForArena(s.originX + 0.5, s.originY, s.originZ - (s.difficulty <= 1 ? 3.0 : 5.5), 0.0f, 0.0f);
        s.bot.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        s.bot.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));
        s.bot.setItemSlot(EquipmentSlot.CHEST, new ItemStack(Items.IRON_CHESTPLATE));

        int count = s.difficulty >= 3 ? 2 : 1;
        double totalHp = 0.0;
        int spawned = 0;
        for (int i = 0; i < count; i++) {
            Skeleton sk = EntityType.SKELETON.create(level);
            if (sk != null) {
                sk.moveTo(s.originX + 0.5 + (count > 1 ? (i == 0 ? -2.0 : 2.0) : 0.0), s.originY, s.originZ + spawnZ, 180.0f, 0.0f);
                sk.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.BOW));
                sk.setItemSlot(EquipmentSlot.HEAD, new ItemStack(Items.LEATHER_HELMET));
                if (s.difficulty == 0) sk.setHealth(sk.getMaxHealth() * 0.5f);
                else if (s.difficulty == 1) sk.setHealth(sk.getMaxHealth() * 0.75f);
                sk.setPersistenceRequired();
                sk.setTarget(s.bot);
                level.addFreshEntity(sk);
                totalHp += sk.getHealth();
                spawned++;
            }
        }
        s.totalMobHpStart = totalHp;
        s.initialMobCount = spawned;
    }

    private void setupCreeperArena(ArenaSlot s) {
        s.toolName = "engage_combat";
        s.goalSkillType = "combat";
        s.goalTargetName = "creeper";
        s.maxChunks = 280;
        buildArenaWalls(s.originX, s.originY, s.originZ);
        double spawnZ = s.difficulty == 0 ? 2.0 : 3.5;
        s.bot.resetForArena(s.originX + 0.5, s.originY, s.originZ - (s.difficulty == 0 ? 3.0 : 4.5), 0.0f, 0.0f);
        s.bot.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        s.bot.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));

        int count = s.difficulty >= 3 ? 2 : 1;
        double totalHp = 0.0;
        int spawned = 0;
        for (int i = 0; i < count; i++) {
            Creeper c = EntityType.CREEPER.create(level);
            if (c != null) {
                c.moveTo(s.originX + 0.5 + (count > 1 ? (i == 0 ? -2.0 : 2.0) : 0.0), s.originY, s.originZ + spawnZ, 180.0f, 0.0f);
                if (s.difficulty == 0) c.setHealth(c.getMaxHealth() * 0.5f);
                else if (s.difficulty == 1) c.setHealth(c.getMaxHealth() * 0.75f);
                c.setPersistenceRequired();
                c.setTarget(s.bot);
                level.addFreshEntity(c);
                totalHp += c.getHealth();
                spawned++;
            }
        }
        s.totalMobHpStart = totalHp;
        s.initialMobCount = spawned;
    }

    private void setupSpiderArena(ArenaSlot s) {
        s.toolName = "engage_combat";
        s.goalSkillType = "combat";
        s.goalTargetName = "spider";
        s.maxChunks = 360;
        buildArenaWalls(s.originX, s.originY, s.originZ);
        s.bot.resetForArena(s.originX + 0.5, s.originY, s.originZ - (s.difficulty <= 1 ? 3.5 : 5.5), 0.0f, 0.0f);
        s.bot.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        s.bot.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));
        s.bot.setItemSlot(EquipmentSlot.CHEST, new ItemStack(Items.IRON_CHESTPLATE));

        int count = s.difficulty == 0 ? 1 : (s.difficulty == 1 ? 2 : (s.difficulty == 2 ? 3 : 4));
        double totalHp = 0;
        int spawned = 0;
        for (int i = 0; i < count; i++) {
            Spider sp = EntityType.SPIDER.create(level);
            if (sp != null) {
                double xOff = (i - (count - 1) * 0.5) * 2.2;
                sp.moveTo(s.originX + xOff + 0.5, s.originY, s.originZ + (s.difficulty == 0 ? 2.5 : 3.5), 180.0f, 0.0f);
                if (s.difficulty == 0) sp.setHealth(sp.getMaxHealth() * 0.5f);
                else if (s.difficulty == 1) sp.setHealth(sp.getMaxHealth() * 0.75f);
                sp.setPersistenceRequired();
                sp.setTarget(s.bot);
                level.addFreshEntity(sp);
                totalHp += sp.getHealth();
                spawned++;
            }
        }
        s.totalMobHpStart = totalHp;
        s.initialMobCount = spawned;
    }

    private void setupPvpArena(ArenaSlot s) {
        s.toolName = "engage_combat";
        s.goalSkillType = "combat";
        s.goalTargetName = "zombie";
        s.maxChunks = 320;
        buildArenaWalls(s.originX, s.originY, s.originZ);
        s.bot.resetForArena(s.originX + 0.5, s.originY, s.originZ - (s.difficulty <= 1 ? 3.5 : 5.5), 0.0f, 0.0f);
        s.bot.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        s.bot.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));
        s.bot.setItemSlot(EquipmentSlot.CHEST, new ItemStack(Items.IRON_CHESTPLATE));

        // Armored melee opponent (Zombie with iron sword + armor mimics 1v1 melee duel)
        Zombie opp = EntityType.ZOMBIE.create(level);
        if (opp != null) {
            opp.moveTo(s.originX + 0.5, s.originY, s.originZ + (s.difficulty == 0 ? 2.5 : 4.5), 180.0f, 0.0f);
            opp.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(s.difficulty >= 3 ? Items.DIAMOND_SWORD : Items.IRON_SWORD));
            if (s.difficulty >= 2) {
                opp.setItemSlot(EquipmentSlot.HEAD, new ItemStack(s.difficulty >= 3 ? Items.DIAMOND_HELMET : Items.IRON_HELMET));
                opp.setItemSlot(EquipmentSlot.CHEST, new ItemStack(Items.IRON_CHESTPLATE));
            } else {
                opp.setItemSlot(EquipmentSlot.HEAD, new ItemStack(Items.LEATHER_HELMET));
                if (s.difficulty == 0) opp.setHealth(opp.getMaxHealth() * 0.5f);
            }
            opp.setPersistenceRequired();
            opp.setTarget(s.bot);
            level.addFreshEntity(opp);
            s.totalMobHpStart = opp.getHealth();
            s.initialMobCount = 1;
        }
    }

    private void setupParkourArena(ArenaSlot s) {
        s.toolName = "navigate_parkour_or_bridge";
        s.goalSkillType = "navigate";
        s.goalTargetName = "emerald_block";
        s.maxChunks = s.difficulty >= 3 ? 360 : 280;
        int ox = s.originX, oy = s.originY, oz = s.originZ;
        // Start pad at oz-1..oz+1
        fill(ox - 1, oy + 3, oz - 1, ox + 1, oy + 3, oz + 1, Blocks.STONE_BRICKS);
        if (s.difficulty == 0) {
            // 1-jump warm-up
            fill(ox - 1, oy + 3, oz + 4, ox + 1, oy + 3, oz + 6, Blocks.GOLD_BLOCK);
            level.setBlock(new BlockPos(ox, oy + 3, oz + 5), Blocks.EMERALD_BLOCK.defaultBlockState(), 2);
            s.goalPos = new Vec3(ox + 0.5, oy + 4.0, oz + 5.5);
        } else if (s.difficulty == 1) {
            // 2-jump course
            fill(ox - 1, oy + 3, oz + 4, ox + 1, oy + 3, oz + 5, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 4, oz + 8, ox + 1, oy + 4, oz + 10, Blocks.GOLD_BLOCK);
            level.setBlock(new BlockPos(ox, oy + 4, oz + 9), Blocks.EMERALD_BLOCK.defaultBlockState(), 2);
            s.goalPos = new Vec3(ox + 0.5, oy + 5.0, oz + 9.5);
        } else if (s.difficulty == 2) {
            // Standard 3-jump course (exact test_v3_parity geometry)
            fill(ox - 1, oy + 3, oz + 4, ox + 1, oy + 3, oz + 5, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 4, oz + 8, ox + 1, oy + 4, oz + 9, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 4, oz + 12, ox + 1, oy + 4, oz + 14, Blocks.GOLD_BLOCK);
            level.setBlock(new BlockPos(ox, oy + 4, oz + 13), Blocks.EMERALD_BLOCK.defaultBlockState(), 2);
            s.goalPos = new Vec3(ox + 0.5, oy + 5.0, oz + 13.5);
        } else {
            // 5-jump extended mastery course
            fill(ox - 1, oy + 3, oz + 4, ox + 1, oy + 3, oz + 5, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 4, oz + 8, ox + 1, oy + 4, oz + 9, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 4, oz + 12, ox + 1, oy + 4, oz + 12, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 5, oz + 15, ox + 1, oy + 5, oz + 15, Blocks.STONE_BRICKS);
            fill(ox - 1, oy + 5, oz + 18, ox + 1, oy + 5, oz + 20, Blocks.GOLD_BLOCK);
            level.setBlock(new BlockPos(ox, oy + 5, oz + 19), Blocks.EMERALD_BLOCK.defaultBlockState(), 2);
            s.goalPos = new Vec3(ox + 0.5, oy + 6.0, oz + 19.5);
        }

        s.bot.resetForArena(ox + 0.5, oy + 4.0, oz + 0.5, 0.0f, 0.0f);
    }

    private void setupBridgeArena(ArenaSlot s) {
        s.toolName = "navigate_parkour_or_bridge";
        s.goalSkillType = "place_or_bridge";
        s.goalTargetName = "emerald_block";
        s.maxChunks = s.difficulty >= 3 ? 420 : 320;
        int ox = s.originX, oy = s.originY, oz = s.originZ;
        int gapLen = switch (s.difficulty) {
            case 0 -> 2;
            case 1 -> 4;
            case 2 -> 6;
            default -> 10;
        };
        int goalStartZ = 2 + gapLen; // diff=2 -> 8 (standard)
        s.bridgeGapEndZ = goalStartZ - 1; // diff=2 -> 7 (standard)
        fill(ox - 2, oy + 3, oz - 2, ox + 2, oy + 3, oz + 1, Blocks.STONE_BRICKS);
        fill(ox - 2, oy + 3, oz + goalStartZ, ox + 2, oy + 3, oz + goalStartZ + 3, Blocks.GOLD_BLOCK);
        level.setBlock(new BlockPos(ox, oy + 3, oz + goalStartZ + 1), Blocks.EMERALD_BLOCK.defaultBlockState(), 2);

        s.bot.resetForArena(ox + 0.5, oy + 4.0, oz + 0.5, 0.0f, 45.0f);
        s.bot.getInventory().setItem(0, new ItemStack(Items.COBBLESTONE, 32));
        s.bot.getInventory().selected = 0;
        s.goalPos = new Vec3(ox + 0.5, oy + 4.0, oz + goalStartZ + 1.5);
    }

    private int countGapBridgeBlocks(ArenaSlot s) {
        int ox = s.originX, oy = s.originY, oz = s.originZ;
        BlockPos.MutableBlockPos mp = new BlockPos.MutableBlockPos();
        int count = 0;
        for (int z = oz + 2; z <= oz + s.bridgeGapEndZ; z++) {
            for (int x = ox - 2; x <= ox + 2; x++) {
                mp.set(x, oy + 3, z);
                if (!level.getBlockState(mp).isAir()) {
                    count++;
                }
            }
        }
        return count;
    }

    /**
     * Computes dense chunk-level physics reward + terminal state after an 8-tick chunk.
     */
    public double evaluateChunkAndUpdateDone(ArenaSlot s) {
        s.chunksElapsed++;
        double reward = -0.0025; // slight per-tick step-efficiency pressure

        if (s.bot.diedThisEpisode) {
            s.done = true;
            s.passed = false;
            return -2.5;
        }

        if ("agility_sky_parkour".equals(s.arenaType) || "agility_ravine_bridge".equals(s.arenaType)) {
            if (s.bot.getY() < s.originY + 1.5) {
                s.done = true;
                s.passed = false;
                return -2.0; // fell off platforms / into ravine
            }
            if (s.goalPos != null) {
                double dist = s.bot.position().distanceTo(s.goalPos);
                double progress = s.prevGoalDist - dist;
                s.prevGoalDist = dist;
                reward += Math.max(-0.5, Math.min(1.5, progress * 0.45));
                if ("agility_ravine_bridge".equals(s.arenaType)) {
                    int bCnt = countGapBridgeBlocks(s);
                    int bDelta = Math.max(0, bCnt - s.prevBridgeCount);
                    s.prevBridgeCount = bCnt;
                    reward += bDelta * 0.45;
                }
                if (dist <= 2.2) {
                    s.done = true;
                    s.passed = true;
                    return reward + 4.0;
                }
            }
        } else {
            // Combat / PvP arenas
            s.episodeDamageDealt += s.bot.chunkDamageDealt;
            s.episodeDamageTaken += s.bot.chunkDamageTaken;
            s.episodeKills += s.bot.chunkKills;
            reward += s.bot.chunkDamageDealt * 0.25;
            reward -= s.bot.chunkDamageTaken * 0.15;
            reward += s.bot.chunkKills * 1.5;

            AABB box = new AABB(s.originX - 14, s.originY - 4, s.originZ - 14, s.originX + 14, s.originY + 10, s.originZ + 14);
            List<LivingEntity> hostiles = level.getEntitiesOfClass(
                LivingEntity.class,
                box,
                e -> e.isAlive() && e != s.bot && !(e instanceof LockstepBotActor)
            );
            if (hostiles.isEmpty()) {
                s.done = true;
                // Require real bot kills & damage (scales cleanly with curriculum difficulty)
                double minDmg = Math.max(4.0, s.totalMobHpStart * 0.5);
                boolean genuineWin = s.initialMobCount > 0 && s.episodeKills >= s.initialMobCount && s.episodeDamageDealt >= minDmg;
                s.passed = genuineWin;
                return genuineWin ? (reward + 4.0) : (reward - 1.5);
            }
        }

        if (s.chunksElapsed >= s.maxChunks) {
            s.done = true;
            s.passed = false;
        }
        return reward;
    }
}
