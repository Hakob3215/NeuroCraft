/**
 * Vanilla-authentic read-only MC 1.20.4 Recipe Book lookup backed by
 * neural_lab/mc_recipes_1_20_4.json (exported from minecraft-data 1.20.4).
 * Strictly read-only: performs zero auto-crafting or inventory mutation.
 */

import * as fs from 'fs';
import * as path from 'path';
import { cleanMcName } from './mcVocab';

export interface RecipeIngredient {
  item: string;
  count: number;
}

export interface RecipeEntry {
  type: 'crafting' | 'smelting';
  output: string;
  count: number;
  requiresTable: boolean;
  workstation?: string;
  ingredients: RecipeIngredient[];
}

interface RawRecipesJson {
  mc_version: string;
  recipe_count: number;
  recipes_by_output: Record<string, RecipeEntry[]>;
}

function resolveRecipesPath(): string {
  const candidates = [
    path.resolve(__dirname, '..', '..', 'neural_lab', 'mc_recipes_1_20_4.json'),
    path.resolve(process.cwd(), 'neural_lab', 'mc_recipes_1_20_4.json'),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error(`Could not locate neural_lab/mc_recipes_1_20_4.json (cwd=${process.cwd()})`);
}

const RECIPES_DATA: RawRecipesJson = JSON.parse(fs.readFileSync(resolveRecipesPath(), 'utf-8'));

export function lookupRecipe(itemName: string): {
  found: boolean;
  item: string;
  recipes: RecipeEntry[];
  formatted: string;
} {
  const clean = cleanMcName(itemName);
  if (!clean) {
    return {
      found: false,
      item: '',
      recipes: [],
      formatted: 'Please specify an item name to look up.',
    };
  }

  const entries = RECIPES_DATA.recipes_by_output[clean] || [];
  if (entries.length === 0) {
    return {
      found: false,
      item: clean,
      recipes: [],
      formatted: `No vanilla MC 1.20.4 crafting or smelting recipe found for "${clean}". It must be gathered, looted, or dropped.`,
    };
  }

  const uniqueTexts: string[] = [];
  const seen = new Set<string>();
  for (const r of entries.slice(0, 6)) {
    const ingStr = r.ingredients.map((i) => `${i.count}x ${i.item}`).join(' + ');
    const station =
      r.type === 'smelting'
        ? `smelt in ${r.workstation || 'furnace'}`
        : r.requiresTable
          ? 'crafting_table (3x3)'
          : 'inventory (2x2)';
    const line = `${ingStr} -> ${r.count}x ${r.output} [${station}]`;
    if (!seen.has(line)) {
      seen.add(line);
      uniqueTexts.push(line);
    }
  }

  return {
    found: true,
    item: clean,
    recipes: entries,
    formatted: uniqueTexts.join(' | '),
  };
}
