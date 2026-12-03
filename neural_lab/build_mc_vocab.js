/**
 * Generates canonical MC 1.20.4 vocabulary + physical affordances + recipe book
 * consumed identically by Java (Lockstep), TypeScript (Mineflayer), and Python (Brain 1/3).
 *
 * Usage: node neural_lab/build_mc_vocab.js
 */

const fs = require('fs');
const path = require('path');
const mcData = require('minecraft-data')('1.20.4');

const ROOT_DIR = path.resolve(__dirname, '..');
const VOCAB_OUT = path.join(ROOT_DIR, 'neural_lab', 'mc_1_20_4_vocab.json');
const JAVA_VOCAB_OUT = path.join(
  ROOT_DIR,
  'lockstep_sim',
  'fabric_mod',
  'src',
  'main',
  'resources',
  'mc_1_20_4_vocab.json'
);
const RECIPES_OUT = path.join(ROOT_DIR, 'neural_lab', 'mc_recipes_1_20_4.json');

const BLOCK_VOCAB_SIZE = 1088;
const ENTITY_OFFSET = 1088;
const ITEM_OFFSET = 1280;
const TARGET_VOCAB_SIZE = 2624;

const HAZARD_BLOCKS = new Set([
  'lava',
  'flowing_lava',
  'fire',
  'soul_fire',
  'magma_block',
  'cactus',
  'sweet_berry_bush',
  'wither_rose',
  'campfire',
  'soul_campfire',
  'powder_snow',
  'pointed_dripstone',
]);

const INTERACTIVE_OR_CLIMBABLE_EXACT = new Set([
  'ladder',
  'vine',
  'scaffolding',
  'weeping_vines',
  'weeping_vines_plant',
  'twisting_vines',
  'twisting_vines_plant',
  'crafting_table',
  'furnace',
  'smoker',
  'blast_furnace',
  'chest',
  'trapped_chest',
  'barrel',
  'ender_chest',
  'lever',
  'anvil',
  'chipped_anvil',
  'damaged_anvil',
  'enchanting_table',
  'brewing_stand',
  'grindstone',
  'stonecutter',
  'loom',
  'cartography_table',
  'smithing_table',
  'beacon',
  'spawner',
  'note_block',
  'jukebox',
  'composter',
  'cauldron',
  'water_cauldron',
  'lava_cauldron',
  'powder_snow_cauldron',
  'bell',
]);

function round6(x) {
  return Math.round(x * 1e6) / 1e6;
}

function buildVocab() {
  const airNames = new Set(['air', 'cave_air', 'void_air']);
  const allBlockNames = Object.keys(mcData.blocksByName)
    .filter((n) => !airNames.has(n))
    .sort();

  if (allBlockNames.length + 1 > BLOCK_VOCAB_SIZE) {
    throw new Error(`Block count ${allBlockNames.length + 1} exceeds BLOCK_VOCAB_SIZE=${BLOCK_VOCAB_SIZE}`);
  }

  const blockToId = {
    air: 0,
    cave_air: 0,
    void_air: 0,
  };
  const idToBlock = new Array(BLOCK_VOCAB_SIZE).fill('air');

  allBlockNames.forEach((name, idx) => {
    const id = idx + 1;
    blockToId[name] = id;
    idToBlock[id] = name;
  });

  const blockAffordances = Array.from({ length: BLOCK_VOCAB_SIZE }, () => [0.0, 0.0, 0.0, 0.0, 0.0]);
  for (const [name, id] of Object.entries(blockToId)) {
    const b = mcData.blocksByName[name];
    if (!b || id === 0) continue;
    const isSolid = b.boundingBox === 'block' ? 1.0 : 0.0;
    const isFluid =
      name === 'water' ||
      name === 'lava' ||
      name === 'bubble_column' ||
      name.includes('flowing_water') ||
      name.includes('flowing_lava')
        ? 1.0
        : 0.0;
    const isHazard = HAZARD_BLOCKS.has(name) ? 1.0 : 0.0;
    const isInteractive =
      INTERACTIVE_OR_CLIMBABLE_EXACT.has(name) ||
      /_(button|door|trapdoor|fence_gate|bed|pressure_plate)$/.test(name)
        ? 1.0
        : 0.0;
    const rawHard = b.hardness;
    const normHardness =
      rawHard == null || rawHard < 0
        ? 1.0
        : Math.min(1.0, Math.log1p(rawHard) / Math.log1p(50.0));
    blockAffordances[id] = [isSolid, isFluid, isHazard, isInteractive, round6(normHardness)];
  }

  const allEntityNames = Object.keys(mcData.entitiesByName).sort();
  if (ENTITY_OFFSET + allEntityNames.length + 1 > ITEM_OFFSET) {
    throw new Error(`Entity count ${allEntityNames.length} exceeds entity target range`);
  }
  const entityToId = { unknown: 0 };
  allEntityNames.forEach((name, idx) => {
    entityToId[name] = idx + 1;
  });

  const allItemNames = Object.keys(mcData.itemsByName).sort();
  if (ITEM_OFFSET + allItemNames.length + 1 > TARGET_VOCAB_SIZE) {
    throw new Error(`Item count ${allItemNames.length} exceeds TARGET_VOCAB_SIZE=${TARGET_VOCAB_SIZE}`);
  }
  const itemToId = { none: 0 };
  allItemNames.forEach((name, idx) => {
    itemToId[name] = idx + 1;
  });

  return {
    mc_version: '1.20.4',
    block_vocab_size: BLOCK_VOCAB_SIZE,
    entity_offset: ENTITY_OFFSET,
    item_offset: ITEM_OFFSET,
    target_vocab_size: TARGET_VOCAB_SIZE,
    skill_types: ['combat', 'mine', 'place_or_bridge', 'navigate', 'interact', 'flee', 'explore'],
    yaw_bins_deg: [-110, -75, -50, -32, -20, -12, -7, -4, -2, -1, 0, 1, 2, 4, 7, 12, 20, 32, 50, 75, 110],
    pitch_bins_deg: [-45, -28, -15, -8, -4, -2, -1, 0, 1, 2, 4, 8, 15, 28, 45],
    proprio_dim: 20,
    entity_count: 16,
    entity_feat_dim: 12,
    voxel_shape: [15, 15, 15],
    block_to_id: blockToId,
    id_to_block: idToBlock,
    block_affordances: blockAffordances,
    entity_to_id: entityToId,
    item_to_id: itemToId,
  };
}

function resolveIngredientItemName(ing) {
  if (ing == null) return null;
  if (typeof ing === 'number') {
    return mcData.items[ing]?.name || null;
  }
  if (Array.isArray(ing)) {
    for (const alt of ing) {
      const n = resolveIngredientItemName(alt);
      if (n) return n;
    }
    return null;
  }
  if (typeof ing === 'object' && ing.id != null) {
    return mcData.items[ing.id]?.name || null;
  }
  return null;
}

function buildRecipes() {
  const byOutput = {};

  for (const [outIdStr, recList] of Object.entries(mcData.recipes)) {
    const outItem = mcData.items[outIdStr];
    if (!outItem || !Array.isArray(recList)) continue;
    const outName = outItem.name;
    for (const r of recList) {
      const counts = new Map();
      let requiresTable = false;

      if (Array.isArray(r.inShape)) {
        const rows = r.inShape.length;
        const cols = Math.max(0, ...r.inShape.map((row) => (Array.isArray(row) ? row.length : 0)));
        if (rows > 2 || cols > 2) requiresTable = true;
        for (const row of r.inShape) {
          if (!Array.isArray(row)) continue;
          for (const cell of row) {
            const inName = resolveIngredientItemName(cell);
            if (inName) counts.set(inName, (counts.get(inName) || 0) + 1);
          }
        }
      } else if (Array.isArray(r.ingredients)) {
        if (r.ingredients.length > 4) requiresTable = true;
        for (const cell of r.ingredients) {
          const inName = resolveIngredientItemName(cell);
          if (inName) counts.set(inName, (counts.get(inName) || 0) + 1);
        }
      }

      if (counts.size === 0) continue;
      const ingredients = Array.from(counts.entries()).map(([item, count]) => ({ item, count }));
      if (!byOutput[outName]) byOutput[outName] = [];
      byOutput[outName].push({
        type: 'crafting',
        output: outName,
        count: r.result?.count || 1,
        requiresTable,
        ingredients,
      });
    }
  }

  // Canonical MC 1.20.4 smelting recipes
  const smeltingPairs = [
    ['raw_iron', 'iron_ingot'],
    ['iron_ore', 'iron_ingot'],
    ['deepslate_iron_ore', 'iron_ingot'],
    ['raw_gold', 'gold_ingot'],
    ['gold_ore', 'gold_ingot'],
    ['deepslate_gold_ore', 'gold_ingot'],
    ['raw_copper', 'copper_ingot'],
    ['copper_ore', 'copper_ingot'],
    ['deepslate_copper_ore', 'copper_ingot'],
    ['cobblestone', 'stone'],
    ['stone', 'smooth_stone'],
    ['sand', 'glass'],
    ['red_sand', 'glass'],
    ['clay_ball', 'brick'],
    ['clay', 'terracotta'],
    ['netherrack', 'nether_brick'],
    ['ancient_debris', 'netherite_scrap'],
    ['beef', 'cooked_beef'],
    ['porkchop', 'cooked_porkchop'],
    ['mutton', 'cooked_mutton'],
    ['chicken', 'cooked_chicken'],
    ['rabbit', 'cooked_rabbit'],
    ['cod', 'cooked_cod'],
    ['salmon', 'cooked_salmon'],
    ['potato', 'baked_potato'],
    ['kelp', 'dried_kelp'],
    ['oak_log', 'charcoal'],
    ['spruce_log', 'charcoal'],
    ['birch_log', 'charcoal'],
    ['jungle_log', 'charcoal'],
    ['acacia_log', 'charcoal'],
    ['dark_oak_log', 'charcoal'],
  ];
  for (const [inp, out] of smeltingPairs) {
    if (!byOutput[out]) byOutput[out] = [];
    byOutput[out].push({
      type: 'smelting',
      output: out,
      count: 1,
      requiresTable: false,
      workstation: 'furnace',
      ingredients: [{ item: inp, count: 1 }],
    });
  }

  return {
    mc_version: '1.20.4',
    recipe_count: Object.values(byOutput).reduce((s, arr) => s + arr.length, 0),
    recipes_by_output: byOutput,
  };
}

const vocab = buildVocab();
const recipes = buildRecipes();

fs.mkdirSync(path.dirname(JAVA_VOCAB_OUT), { recursive: true });
fs.writeFileSync(VOCAB_OUT, JSON.stringify(vocab, null, 2));
fs.writeFileSync(JAVA_VOCAB_OUT, JSON.stringify(vocab));
fs.writeFileSync(RECIPES_OUT, JSON.stringify(recipes, null, 2));

console.log(
  `[build_mc_vocab] Generated ${Object.keys(vocab.block_to_id).length} blocks (vocab=${vocab.block_vocab_size}), ` +
    `${Object.keys(vocab.entity_to_id).length - 1} entities, ${Object.keys(vocab.item_to_id).length - 1} items, ` +
    `${recipes.recipe_count} recipes.`
);
