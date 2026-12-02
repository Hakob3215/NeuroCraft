package com.neurocraft.lockstep;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.minecraft.advancements.AdvancementHolder;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.TicketType;
import net.minecraft.util.Unit;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;

import java.util.*;

/**
 * Manages N parallel open-world vanilla survival bots in normal Minecraft 1.20.4 terrain.
 * Progress-based horizon (resets on death, Ender Dragon kill, or stall guard) with pure
 * Vanilla Advancement, first-time item/biome discovery, and combat outcome rewards.
 */
public class SurvivalManager {
    public static final int SURVIVAL_SPACING = 512;
    public static final int DEFAULT_MAX_CHUNKS = 100_000;
    public static final int DEFAULT_STALL_CHUNKS = 4_000;

    public static class SurvivalSlot {
        public final int id;
        public final LockstepBotActor bot;
        public String macroGoal = "Survive, gather resources, and unlock advancements.";
        public int chunksElapsed = 0;
        public int chunksSinceProgress = 0;
        public int maxChunks = DEFAULT_MAX_CHUNKS;
        public int stallChunks = DEFAULT_STALL_CHUNKS;
        public int episodeBlocksMined = 0;
        public int episodeKills = 0;
        public double episodeDamageDealt = 0.0;
        public String lastDiscovery = "";
        public boolean done = false;
        public boolean passed = false;
        public final Set<String> seenItems = new HashSet<>();
        public final Set<String> seenBiomes = new HashSet<>();
        public final Set<String> seenAdvancements = new HashSet<>();

        SurvivalSlot(int id, LockstepBotActor bot) {
            this.id = id;
            this.bot = bot;
        }
    }

    private final List<SurvivalSlot> slots = new ArrayList<>();
    private final MinecraftServer server;
    private final ServerLevel level;
    private int spawnSeedRotation = 0;

    public SurvivalManager(MinecraftServer server) {
        this.server = server;
        this.level = server.overworld();
    }

    public List<SurvivalSlot> getSlots() {
        return slots;
    }

    public void initBots(int numBots, List<String> macroGoals, int stallChunks) {
        for (SurvivalSlot s : slots) {
            s.bot.discard();
        }
        slots.clear();

        // Start morning in real survival overworld (natural day/night cycle proceeds from here)
        level.setDayTime(1000);

        for (int i = 0; i < numBots; i++) {
            LockstepBotActor bot = new LockstepBotActor(server, level, "SurvBot_" + i);
            level.addNewPlayer(bot);
            SurvivalSlot slot = new SurvivalSlot(i, bot);
            slot.stallChunks = stallChunks > 0 ? stallChunks : DEFAULT_STALL_CHUNKS;
            slots.add(slot);
            String goal = (macroGoals != null && !macroGoals.isEmpty())
                ? macroGoals.get(i % macroGoals.size())
                : slot.macroGoal;
            resetBot(i, goal);
        }
    }

    public void resetBot(int botId, String macroGoal) {
        SurvivalSlot s = slots.get(botId);
        s.macroGoal = (macroGoal != null && !macroGoal.isEmpty()) ? macroGoal : s.macroGoal;
        s.chunksElapsed = 0;
        s.chunksSinceProgress = 0;
        s.episodeBlocksMined = 0;
        s.episodeKills = 0;
        s.episodeDamageDealt = 0.0;
        s.lastDiscovery = "";
        s.done = false;
        s.passed = false;
        s.seenItems.clear();
        s.seenBiomes.clear();
        s.seenAdvancements.clear();

        // Clear prior Vanilla Advancement progress so every fresh life tracks newly earned milestones cleanly
        for (AdvancementHolder holder : server.getAdvancements().getAllAdvancements()) {
            var prog = s.bot.getAdvancements().getOrStartProgress(holder);
            for (String crit : prog.getCompletedCriteria()) {
                s.bot.getAdvancements().revoke(holder, crit);
            }
        }

        // Biome-diverse spawn coordinate on a clean grid with rotation per reset
        int rot = this.spawnSeedRotation++;
        int ox = ((botId % 4) - 2) * SURVIVAL_SPACING + 256 + ((rot / 8) % 5) * 64;
        int oz = ((botId / 4) - 2) * SURVIVAL_SPACING + 256 + ((rot % 5) * 64);

        ChunkPos centerChunk = new ChunkPos(new BlockPos(ox, 64, oz));
        level.getChunkSource().addRegionTicket(TicketType.START, centerChunk, 2, Unit.INSTANCE);
        for (int cx = -1; cx <= 1; cx++) {
            for (int cz = -1; cz <= 1; cz++) {
                level.getChunk(centerChunk.x + cx, centerChunk.z + cz);
            }
        }
        server.tickServer(() -> false);

        // Find dry surface Y (nudge horizontally if ocean water)
        int spawnX = ox;
        int spawnZ = oz;
        int spawnY = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, spawnX, spawnZ);
        for (int attempt = 0; attempt < 12; attempt++) {
            BlockPos below = new BlockPos(spawnX, spawnY - 1, spawnZ);
            if (!level.getBlockState(below).is(Blocks.WATER) && !level.getBlockState(below).is(Blocks.LAVA) && spawnY >= level.getSeaLevel() - 1) {
                break;
            }
            spawnX += 24;
            spawnZ += 16;
            level.getChunk(spawnX >> 4, spawnZ >> 4);
            spawnY = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, spawnX, spawnZ);
        }

        s.bot.resetForArena(spawnX + 0.5, spawnY + 0.1, spawnZ + 0.5, 0.0f, 0.0f);
        level.getChunkSource().move(s.bot);

        // Record starting biome so leaving it rewards biome discovery
        s.seenBiomes.add(currentBiomeId(s));
    }

    private String currentBiomeId(SurvivalSlot s) {
        return level.getBiome(s.bot.blockPosition())
            .unwrapKey()
            .map(k -> k.location().toString())
            .orElse("minecraft:plains");
    }

    private static boolean isDecorativeFoliage(String itemName) {
        if (itemName.endsWith("_sapling") || itemName.endsWith("_seeds") || itemName.endsWith("_tulip") || itemName.endsWith("_leaves")) {
            return true;
        }
        return itemName.equals("dandelion") || itemName.equals("poppy") || itemName.equals("blue_orchid")
            || itemName.equals("allium") || itemName.equals("azure_bluet") || itemName.equals("oxeye_daisy")
            || itemName.equals("cornflower") || itemName.equals("lily_of_the_valley") || itemName.equals("lilac")
            || itemName.equals("rose_bush") || itemName.equals("peony") || itemName.equals("sunflower")
            || itemName.equals("short_grass") || itemName.equals("tall_grass") || itemName.equals("grass")
            || itemName.equals("fern") || itemName.equals("large_fern") || itemName.equals("dead_bush")
            || itemName.equals("kelp") || itemName.equals("seagrass") || itemName.equals("vine")
            || itemName.equals("lily_pad") || itemName.equals("pink_petals") || itemName.equals("moss_carpet");
    }

    private static double itemDiscoveryReward(String itemName) {
        if (isDecorativeFoliage(itemName)) {
            return 0.0;
        }
        if (itemName.contains("diamond") || itemName.contains("obsidian") || itemName.contains("blaze_rod")
            || itemName.contains("ender_pearl") || itemName.contains("ender_eye") || itemName.contains("sponge")
            || itemName.contains("netherite") || itemName.contains("iron_ingot") || itemName.contains("shield")
            || itemName.contains("chestplate") || itemName.contains("helmet") || itemName.contains("leggings")
            || itemName.contains("boots")) {
            return 2.0;
        }
        if (itemName.endsWith("_log") || itemName.endsWith("_stem") || itemName.endsWith("_wood")
            || itemName.endsWith("_planks") || itemName.equals("stick")
            || itemName.contains("pickaxe") || itemName.contains("sword") || itemName.contains("axe")
            || itemName.contains("iron_ore") || itemName.contains("raw_iron") || itemName.contains("coal")
            || itemName.contains("cobblestone") || itemName.contains("crafting_table") || itemName.contains("furnace")
            || itemName.contains("cooked_") || itemName.contains("bread") || itemName.contains("beef")
            || itemName.contains("porkchop")) {
            return 1.0;
        }
        return 0.5;
    }

    private static double advancementReward(String advPath) {
        if ("end/kill_dragon".equals(advPath)) return 25.0;
        if (advPath.startsWith("nether/") || advPath.startsWith("end/") || advPath.contains("diamond") || advPath.contains("wither")) {
            return 10.0;
        }
        return 5.0;
    }

    /**
     * Evaluates pure survival outcome rewards and returns whether the episode continues or resets.
     */
    public double evaluateChunkAndUpdateDone(SurvivalSlot s) {
        s.chunksElapsed++;
        s.chunksSinceProgress++;
        s.lastDiscovery = "";
        double reward = -0.005;

        if (s.bot.diedThisEpisode) {
            s.done = true;
            s.passed = !s.seenAdvancements.isEmpty();
            return -2.5;
        }

        boolean madeProgress = false;
        s.episodeDamageDealt += s.bot.chunkDamageDealt;
        s.episodeKills += s.bot.chunkKills;
        s.episodeBlocksMined += s.bot.chunkBlocksMined;

        reward += s.bot.chunkDamageDealt * 0.25;
        reward -= s.bot.chunkDamageTaken * 0.15;
        reward += s.bot.chunkKills * 1.5;
        if (s.bot.chunkKills > 0 || s.bot.chunkHardBlocksMined > 0) {
            madeProgress = true;
        }

        // 1. First-time item discoveries in real inventory (excluding 1-tick decorative foliage)
        for (int slot = 0; slot < s.bot.getInventory().getContainerSize(); slot++) {
            ItemStack st = s.bot.getInventory().getItem(slot);
            if (st.isEmpty()) continue;
            String itemName = BuiltInRegistries.ITEM.getKey(st.getItem()).getPath().toLowerCase(Locale.ROOT);
            double irew = itemDiscoveryReward(itemName);
            if (irew > 0.0 && s.seenItems.add(itemName)) {
                reward += irew;
                s.lastDiscovery = "item:" + itemName;
                madeProgress = true;
            }
        }

        // 2. First-time biome discovery
        String biome = currentBiomeId(s);
        if (s.seenBiomes.add(biome)) {
            reward += 1.0;
            if (s.lastDiscovery.isEmpty()) s.lastDiscovery = "biome:" + biome;
            madeProgress = true;
        }

        // 3. Vanilla Minecraft Advancements (excluding recipe unlocks)
        boolean dragonKilled = false;
        for (AdvancementHolder holder : server.getAdvancements().getAllAdvancements()) {
            String path = holder.id().getPath();
            if (path.startsWith("recipes/")) continue;
            if (s.seenAdvancements.contains(path)) continue;
            if (s.bot.getAdvancements().getOrStartProgress(holder).isDone()) {
                s.seenAdvancements.add(path);
                reward += advancementReward(path);
                s.lastDiscovery = "advancement:" + path;
                madeProgress = true;
                if ("end/kill_dragon".equals(path)) {
                    dragonKilled = true;
                }
            }
        }

        if (madeProgress) {
            s.chunksSinceProgress = 0;
        }

        if (dragonKilled) {
            s.done = true;
            s.passed = true;
            return reward;
        }

        if (s.chunksSinceProgress >= s.stallChunks || s.chunksElapsed >= s.maxChunks) {
            s.done = true;
            s.passed = s.seenAdvancements.size() >= 2 || s.seenItems.size() >= 6;
        }
        return reward;
    }

    public JsonObject encodeSurvivalSummary(SurvivalSlot s) {
        JsonObject summary = new JsonObject();
        summary.addProperty("macro_goal", s.macroGoal);
        summary.addProperty("biome", currentBiomeId(s));
        Vec3 pos = s.bot.position();
        JsonArray posArr = new JsonArray(3);
        posArr.add(Math.round(pos.x * 10.0) / 10.0);
        posArr.add(Math.round(pos.y * 10.0) / 10.0);
        posArr.add(Math.round(pos.z * 10.0) / 10.0);
        summary.add("pos", posArr);
        summary.addProperty("time_of_day", level.getDayTime() % 24000L);
        summary.addProperty("hp", Math.round(s.bot.getHealth() * 10.0) / 10.0);
        summary.addProperty("food", s.bot.getFoodData().getFoodLevel());
        summary.addProperty("advancements_count", s.seenAdvancements.size());
        summary.addProperty("unique_items_count", s.seenItems.size());
        summary.addProperty("unique_biomes_count", s.seenBiomes.size());
        summary.addProperty("chunks_elapsed", s.chunksElapsed);
        summary.addProperty("chunks_since_progress", s.chunksSinceProgress);
        summary.addProperty("blocks_mined", s.episodeBlocksMined);
        summary.addProperty("last_blocks_placed", s.bot.chunkBlocksPlaced);
        summary.addProperty("held_item", s.bot.getHeldItemName());
        summary.addProperty("last_discovery", s.lastDiscovery);

        JsonArray hotbarArr = new JsonArray(9);
        for (int slot = 0; slot < 9; slot++) {
            ItemStack hst = s.bot.getInventory().getItem(slot);
            if (!hst.isEmpty()) {
                hotbarArr.add(BuiltInRegistries.ITEM.getKey(hst.getItem()).getPath().toLowerCase(Locale.ROOT) + ":" + hst.getCount());
            }
        }
        summary.add("hotbar", hotbarArr);

        Map<String, Integer> invCounts = new LinkedHashMap<>();
        for (int slot = 0; slot < s.bot.getInventory().getContainerSize(); slot++) {
            ItemStack st = s.bot.getInventory().getItem(slot);
            if (st.isEmpty()) continue;
            String itemName = BuiltInRegistries.ITEM.getKey(st.getItem()).getPath().toLowerCase(Locale.ROOT);
            invCounts.merge(itemName, st.getCount(), Integer::sum);
        }
        JsonObject invObj = new JsonObject();
        for (var entry : invCounts.entrySet()) {
            invObj.addProperty(entry.getKey(), entry.getValue());
        }
        summary.add("inventory", invObj);
        return summary;
    }
}
