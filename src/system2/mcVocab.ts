/**
 * Canonical MC 1.20.4 Vocabulary, Frozen Goal Conditioning & Binary Voxel Helpers.
 * Loaded directly from neural_lab/mc_1_20_4_vocab.json for 1-to-1 Java/TS/Python parity.
 */

import * as fs from 'fs';
import * as path from 'path';

export type SkillType =
  | 'combat'
  | 'mine'
  | 'place_or_bridge'
  | 'navigate'
  | 'interact'
  | 'flee'
  | 'explore';

export interface FrozenGoalSpec {
  skill_idx: number;
  skill_type: SkillType;
  target_rel_pos: [number, number, number, number, number];
  target_block_id: number;
  target_id: number;
}

interface RawVocabJson {
  block_vocab_size: number;
  entity_offset: number;
  item_offset: number;
  target_vocab_size: number;
  skill_types: SkillType[];
  yaw_bins_deg: number[];
  pitch_bins_deg: number[];
  proprio_dim: number;
  entity_count: number;
  entity_feat_dim: number;
  block_to_id: Record<string, number>;
  id_to_block: string[];
  block_affordances: number[][];
  entity_to_id: Record<string, number>;
  item_to_id: Record<string, number>;
}

function resolveVocabPath(): string {
  const candidates = [
    path.resolve(__dirname, '..', '..', 'neural_lab', 'mc_1_20_4_vocab.json'),
    path.resolve(process.cwd(), 'neural_lab', 'mc_1_20_4_vocab.json'),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error(`Could not locate neural_lab/mc_1_20_4_vocab.json (cwd=${process.cwd()})`);
}

const VOCAB: RawVocabJson = JSON.parse(fs.readFileSync(resolveVocabPath(), 'utf-8'));

export const BLOCK_VOCAB_SIZE = VOCAB.block_vocab_size;
export const ENTITY_OFFSET = VOCAB.entity_offset;
export const ITEM_OFFSET = VOCAB.item_offset;
export const TARGET_VOCAB_SIZE = VOCAB.target_vocab_size;
export const SKILL_TYPES: SkillType[] = VOCAB.skill_types;
export const SKILL_TO_IDX: Record<string, number> = Object.fromEntries(
  SKILL_TYPES.map((s, idx) => [s, idx])
);
export const YAW_BINS_DEG: number[] = VOCAB.yaw_bins_deg;
export const PITCH_BINS_DEG: number[] = VOCAB.pitch_bins_deg;
export const PROPRIO_DIM = VOCAB.proprio_dim;
export const ENTITY_COUNT = VOCAB.entity_count;
export const ENTITY_FEAT_DIM = VOCAB.entity_feat_dim;
export const VOXEL_LEN = 15 * 15 * 15;

export function cleanMcName(name?: string | null): string {
  if (!name) return '';
  let s = String(name).trim().toLowerCase();
  if (s.startsWith('minecraft:')) {
    s = s.slice('minecraft:'.length);
  }
  return s;
}

export function mapBlockNameToCanonicalId(name?: string | null): number {
  const c = cleanMcName(name);
  if (!c) return 0;
  return VOCAB.block_to_id[c] ?? 0;
}

export function getBlockNameFromCanonicalId(id: number): string {
  if (id < 0 || id >= VOCAB.id_to_block.length) return 'air';
  return VOCAB.id_to_block[id] || 'air';
}

export function resolveTargetIds(targetName?: string | null): {
  target_block_id: number;
  target_id: number;
} {
  const c = cleanMcName(targetName);
  if (!c || c === 'none' || c === 'air') {
    return { target_block_id: 0, target_id: 0 };
  }
  if (VOCAB.block_to_id[c] !== undefined) {
    const bid = VOCAB.block_to_id[c];
    return { target_block_id: bid, target_id: bid };
  }
  if (VOCAB.entity_to_id[c] !== undefined) {
    const eid = VOCAB.entity_to_id[c];
    return { target_block_id: 0, target_id: eid > 0 ? ENTITY_OFFSET + eid : 0 };
  }
  if (VOCAB.item_to_id[c] !== undefined) {
    const iid = VOCAB.item_to_id[c];
    return { target_block_id: 0, target_id: iid > 0 ? ITEM_OFFSET + iid : 0 };
  }
  return { target_block_id: 0, target_id: 0 };
}

export function encodeVoxelsU16Base64(voxels: ArrayLike<number>): string {
  const buf = Buffer.allocUnsafe(VOXEL_LEN * 2);
  const n = Math.min(VOXEL_LEN, voxels.length);
  for (let i = 0; i < n; i++) {
    buf.writeUInt16LE(voxels[i] & 0xffff, i * 2);
  }
  for (let i = n; i < VOXEL_LEN; i++) {
    buf.writeUInt16LE(0, i * 2);
  }
  return buf.toString('base64');
}

export function decodeVoxelsU16Base64(b64: string): Uint16Array {
  const buf = Buffer.from(b64, 'base64');
  const out = new Uint16Array(VOXEL_LEN);
  const n = Math.min(VOXEL_LEN, Math.floor(buf.length / 2));
  for (let i = 0; i < n; i++) {
    out[i] = buf.readUInt16LE(i * 2);
  }
  return out;
}

export function buildGoalSpec(params: {
  skillType?: SkillType | string;
  targetName?: string | null;
  botPos?: { x: number; y: number; z: number } | null;
  targetPos?: { x: number; y: number; z: number } | null;
}): FrozenGoalSpec {
  const cleanSkill = cleanMcName(params.skillType || 'explore');
  const skillIdx = SKILL_TO_IDX[cleanSkill] ?? SKILL_TO_IDX.explore;
  const skillType = SKILL_TYPES[skillIdx];
  const { target_block_id, target_id } = resolveTargetIds(params.targetName);

  let target_rel_pos: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  if (params.botPos && params.targetPos) {
    const dx = params.targetPos.x - params.botPos.x;
    const dy = params.targetPos.y - params.botPos.y;
    const dz = params.targetPos.z - params.botPos.z;
    const dist = Math.hypot(dx, dy, dz);
    target_rel_pos = [
      Math.max(-1, Math.min(1, dx / 16.0)),
      Math.max(-1, Math.min(1, dy / 8.0)),
      Math.max(-1, Math.min(1, dz / 16.0)),
      Math.max(0, Math.min(1, dist / 32.0)),
      1.0,
    ];
  }

  return {
    skill_idx: skillIdx,
    skill_type: skillType,
    target_rel_pos,
    target_block_id,
    target_id,
  };
}
