import * as fs from 'fs';
import * as path from 'path';
import { EpisodicMemoryEntry, Vector3D } from '../../types';
import { CONFIG } from '../../config';

/**
 * Tokenizes text into normalized lowercase stems for fast semantic/keyword cosine similarity.
 */
export function tokenizeText(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 1);
}

/**
 * Computes cosine similarity between two token sets.
 */
export function computeTokenSimilarity(tokensA: string[], tokensB: string[]): number {
  if (tokensA.length === 0 || tokensB.length === 0) return 0;
  const freqA = new Map<string, number>();
  const freqB = new Map<string, number>();

  for (const t of tokensA) freqA.set(t, (freqA.get(t) || 0) + 1);
  for (const t of tokensB) freqB.set(t, (freqB.get(t) || 0) + 1);

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (const [k, v] of freqA.entries()) {
    normA += v * v;
    if (freqB.has(k)) {
      dot += v * freqB.get(k)!;
    }
  }
  for (const v of freqB.values()) {
    normB += v * v;
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB) || 1);
}

export interface SpatialPOI {
  label: string;
  position: Vector3D;
  note?: string;
  updatedAt: number;
}

export interface FailedSubGoalRecord {
  skillType: string;
  target: string;
  reason: string;
  position?: Vector3D;
  timestamp: number;
}

export interface StructuredSpatialMemory {
  chests: SpatialPOI[];
  workstations: SpatialPOI[];
  oreVeins: SpatialPOI[];
  homeOrPortals: SpatialPOI[];
  deathLocations: SpatialPOI[];
  recentFailedSubGoals: FailedSubGoalRecord[];
}

/**
 * Persistent Episodic, Spatial & Working Memory Store.
 * Saves landmarks, chest locations, workstations, ore veins, deaths, failed sub-goals,
 * and synthesized skill records inside `data/episodic_memory.json` (+ `.spatial.json`).
 */
export class EpisodicMemoryStore {
  private entries: EpisodicMemoryEntry[] = [];
  private chatHistory: Array<{ speaker: string; message: string; timestamp: number }> = [];
  private spatialMemory: StructuredSpatialMemory = {
    chests: [],
    workstations: [],
    oreVeins: [],
    homeOrPortals: [],
    deathLocations: [],
    recentFailedSubGoals: [],
  };

  constructor(private readonly filePath = CONFIG.paths.memoryFile) {
    this.loadFromDisk();
  }

  private get spatialFilePath(): string {
    return `${this.filePath}.spatial.json`;
  }

  private upsertSpatialPOI(list: SpatialPOI[], poi: Omit<SpatialPOI, 'updatedAt'>, dedupeRadius = 4, cap = 24): void {
    const cleanPos: Vector3D = {
      x: Math.round(poi.position.x),
      y: Math.round(poi.position.y),
      z: Math.round(poi.position.z),
    };
    const existingIdx = list.findIndex((p) => {
      const dx = p.position.x - cleanPos.x;
      const dy = p.position.y - cleanPos.y;
      const dz = p.position.z - cleanPos.z;
      return Math.sqrt(dx * dx + dy * dy + dz * dz) <= dedupeRadius && p.label === poi.label;
    });
    const rec: SpatialPOI = {
      label: poi.label,
      position: cleanPos,
      note: poi.note,
      updatedAt: Date.now(),
    };
    if (existingIdx >= 0) {
      list[existingIdx] = rec;
    } else {
      list.push(rec);
      if (list.length > cap) list.shift();
    }
    this.saveToDisk();
  }

  public recordSpatialLocation(
    category: 'chest' | 'workstation' | 'ore_vein' | 'home_or_portal' | 'death',
    label: string,
    position: Vector3D,
    note?: string
  ): void {
    const cleanLabel = String(label || category).trim().toLowerCase();
    if (category === 'chest') {
      this.upsertSpatialPOI(this.spatialMemory.chests, { label: cleanLabel, position, note }, 3, 24);
    } else if (category === 'workstation') {
      this.upsertSpatialPOI(this.spatialMemory.workstations, { label: cleanLabel, position, note }, 3, 24);
    } else if (category === 'ore_vein') {
      this.upsertSpatialPOI(this.spatialMemory.oreVeins, { label: cleanLabel, position, note }, 5, 32);
    } else if (category === 'home_or_portal') {
      this.upsertSpatialPOI(this.spatialMemory.homeOrPortals, { label: cleanLabel, position, note }, 6, 16);
    } else if (category === 'death') {
      this.upsertSpatialPOI(this.spatialMemory.deathLocations, { label: cleanLabel, position, note }, 2, 12);
    }
  }

  public recordFailedSubGoal(
    skillType: string,
    target: string,
    reason: string,
    position?: Vector3D
  ): void {
    this.spatialMemory.recentFailedSubGoals.push({
      skillType,
      target,
      reason: String(reason || '').slice(0, 140),
      position: position
        ? { x: Math.round(position.x), y: Math.round(position.y), z: Math.round(position.z) }
        : undefined,
      timestamp: Date.now(),
    });
    if (this.spatialMemory.recentFailedSubGoals.length > 15) {
      this.spatialMemory.recentFailedSubGoals.shift();
    }
    this.saveToDisk();
  }

  public getSpatialMemory(): StructuredSpatialMemory {
    return this.spatialMemory;
  }

  public formatSpatialMemoryForPrompt(): string {
    const fmtPOIs = (arr: SpatialPOI[], limit = 4) =>
      arr
        .slice(-limit)
        .map((p) => `${p.label}@(${p.position.x},${p.position.y},${p.position.z})`)
        .join(', ');
    const parts: string[] = [];
    if (this.spatialMemory.workstations.length) {
      parts.push(`Workstations=[${fmtPOIs(this.spatialMemory.workstations)}]`);
    }
    if (this.spatialMemory.chests.length) {
      parts.push(`Chests=[${fmtPOIs(this.spatialMemory.chests)}]`);
    }
    if (this.spatialMemory.oreVeins.length) {
      parts.push(`Ores=[${fmtPOIs(this.spatialMemory.oreVeins)}]`);
    }
    if (this.spatialMemory.homeOrPortals.length) {
      parts.push(`Homes/Portals=[${fmtPOIs(this.spatialMemory.homeOrPortals)}]`);
    }
    if (this.spatialMemory.deathLocations.length) {
      parts.push(`Deaths=[${fmtPOIs(this.spatialMemory.deathLocations, 2)}]`);
    }
    if (this.spatialMemory.recentFailedSubGoals.length) {
      const fails = this.spatialMemory.recentFailedSubGoals
        .slice(-3)
        .map((f) => `${f.skillType}(${f.target}): ${f.reason}`)
        .join('; ');
      parts.push(`RecentSubGoalFails=[${fails}]`);
    }
    return parts.join(' | ') || 'none';
  }

  public addMemory(
    type: EpisodicMemoryEntry['type'],
    summary: string,
    tags: string[] = [],
    position?: Vector3D
  ): EpisodicMemoryEntry {
    const entry: EpisodicMemoryEntry = {
      id: `mem_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      type,
      summary,
      position,
      timestamp: Date.now(),
      tags: [...new Set([...tags, ...tokenizeText(summary)])],
    };

    this.entries.push(entry);
    if (this.entries.length > 300) {
      this.entries.shift();
    }
    this.saveToDisk();
    return entry;
  }

  public recordChat(speaker: string, message: string): void {
    this.chatHistory.push({ speaker, message, timestamp: Date.now() });
    if (this.chatHistory.length > 30) {
      this.chatHistory.shift();
    }
  }

  public getRecentChat(limit = 10): Array<{ speaker: string; message: string; timestamp: number }> {
    return this.chatHistory.slice(-limit);
  }

  /**
   * Semantic/Vector similarity retrieval over stored episodic memories.
   */
  public queryRelevantMemories(query: string, topK = 5): EpisodicMemoryEntry[] {
    const queryTokens = tokenizeText(query);
    if (queryTokens.length === 0) {
      return this.entries.slice(-topK);
    }

    const scored = this.entries.map((entry) => ({
      entry,
      score: computeTokenSimilarity(queryTokens, entry.tags),
    }));

    scored.sort((a, b) => b.score - a.score || b.entry.timestamp - a.entry.timestamp);
    return scored
      .filter((s) => s.score > 0)
      .slice(0, topK)
      .map((s) => s.entry);
  }

  private loadFromDisk(): void {
    try {
      if (fs.existsSync(this.filePath)) {
        const raw = fs.readFileSync(this.filePath, 'utf8');
        this.entries = JSON.parse(raw);
      }
    } catch {
      this.entries = [];
    }
    try {
      if (fs.existsSync(this.spatialFilePath)) {
        const parsed = JSON.parse(fs.readFileSync(this.spatialFilePath, 'utf8'));
        if (parsed && typeof parsed === 'object') {
          this.spatialMemory = {
            chests: Array.isArray(parsed.chests) ? parsed.chests : [],
            workstations: Array.isArray(parsed.workstations) ? parsed.workstations : [],
            oreVeins: Array.isArray(parsed.oreVeins) ? parsed.oreVeins : [],
            homeOrPortals: Array.isArray(parsed.homeOrPortals) ? parsed.homeOrPortals : [],
            deathLocations: Array.isArray(parsed.deathLocations) ? parsed.deathLocations : [],
            recentFailedSubGoals: Array.isArray(parsed.recentFailedSubGoals)
              ? parsed.recentFailedSubGoals
              : [],
          };
        }
      }
    } catch {
      // Keep default empty spatial memory
    }
  }

  private saveToDisk(): void {
    try {
      const dir = path.dirname(this.filePath);
      if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true });
      }
      fs.writeFileSync(this.filePath, JSON.stringify(this.entries, null, 2), 'utf8');
      fs.writeFileSync(this.spatialFilePath, JSON.stringify(this.spatialMemory, null, 2), 'utf8');
    } catch {
      // Ignore transient write errors
    }
  }
}
