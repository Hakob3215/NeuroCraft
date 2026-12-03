/**
 * NeuroCraft v3 Sensory Encoder & 1-Tick Closed-Loop Motor Client
 * ===============================================================
 * Maintains 1-to-1 tensor and action parity with Fabric Lockstep (StateEncoder.java / LockstepBotActor.java)
 * and Brain 1 (neural_lab/motor_policy.py).
 */

import { Bot } from 'mineflayer';
import { Vec3 } from 'vec3';
import {
  FrozenGoalSpec,
  buildGoalSpec,
  cleanMcName,
  encodeVoxelsU16Base64,
  mapBlockNameToCanonicalId,
  VOXEL_LEN,
} from './mcVocab';

export interface V3MotorAction {
  delta_yaw: number;
  delta_pitch: number;
  move_x: number;
  move_z: number;
  jump: boolean;
  sprint: boolean;
  sneak: boolean;
  attack: boolean;
  use_item: boolean;
  dig_block: boolean;
  drop_item: boolean;
  hotbar_slot: number; // -1 = keep, 0..8 = select hotbar slot
  state_value: number;
  feasibility: number;
}

export interface FeasibilityResult {
  state_value: number;
  feasibility: number;
}

export const CRITICAL_BOSS_NAMES = new Set([
  'ender_dragon',
  'end_crystal',
  'wither',
  'elder_guardian',
  'warden',
]);

const RANGED_HOSTILE_NAMES = new Set([
  'skeleton',
  'stray',
  'blaze',
  'ghast',
  'pillager',
]);

const VLA_HOSTILE_NAMES = new Set([
  'zombie', 'husk', 'drowned', 'zombie_villager', 'skeleton', 'stray', 'wither_skeleton', 'bogged',
  'creeper', 'spider', 'cave_spider', 'enderman', 'witch', 'blaze', 'ghast', 'magma_cube',
  'pillager', 'vindicator', 'evoker', 'ravager', 'illusioner', 'vex', 'phantom', 'slime',
  'hoglin', 'piglin_brute', 'guardian', 'elder_guardian', 'shulker', 'silverfish', 'endermite',
  'warden', 'breeze', 'ender_dragon', 'wither', 'end_crystal',
]);

export function isBossOrCrystalEntity(name: string): boolean {
  return CRITICAL_BOSS_NAMES.has(cleanMcName(name));
}

export function getEntityPriority(name: string, type?: string): number {
  const n = cleanMcName(name);
  if (isBossOrCrystalEntity(n)) return 0;
  if (n === 'creeper') return 1;
  if (RANGED_HOSTILE_NAMES.has(n)) return 2;
  if (type === 'hostile' || VLA_HOSTILE_NAMES.has(n)) return 3;
  if (type === 'player') return 4;
  return 5;
}

const BLOCK_FACE_NORMALS: Record<number, Vec3> = {
  0: new Vec3(0, -1, 0),
  1: new Vec3(0, 1, 0),
  2: new Vec3(0, 0, -1),
  3: new Vec3(0, 0, 1),
  4: new Vec3(-1, 0, 0),
  5: new Vec3(1, 0, 0),
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function raycastCursorBlock(bot: Bot, maxDist = 4.5): any {
  const b: any = bot;
  if (b?.world && typeof b.world.raycast === 'function' && b.entity?.position) {
    const yaw = Number(b.entity.yaw || 0);
    const pitch = Number(b.entity.pitch || 0);
    const eyeHeight = Number(b.entity.eyeHeight ?? ((b.controlState as any)?.sneak ? 1.27 : 1.62));
    const eyePos = b.entity.position.offset(0, eyeHeight, 0);
    const cosPitch = Math.cos(pitch);
    const dir = new Vec3(-Math.sin(yaw) * cosPitch, Math.sin(pitch), -Math.cos(yaw) * cosPitch);
    const hit = b.world.raycast(eyePos, dir, maxDist, null);
    if (hit) return hit;
  }
  return typeof b?.blockAtCursor === 'function' ? b.blockAtCursor(maxDist) : null;
}

function isHeldBlockItem(bot: Bot, itemName: string): boolean {
  const clean = cleanMcName(itemName);
  if (!clean) return false;
  if ((bot as any).registry?.blocksByName?.[clean]) return true;
  return mapBlockNameToCanonicalId(clean) > 0;
}

/**
 * Vanilla 1.20.4 single crosshair ray-to-AABB melee targeter (parity with LockstepBotActor.findMeleeTarget).
 * Clips against solid blocks when bot.world.raycast is available and checks entity hitboxes with +0.1m pick margin.
 */
function findCrosshairMeleeTarget(bot: Bot, reach = 3.0): any | null {
  if (!bot?.entity?.position) return null;
  const yaw = Number(bot.entity.yaw || 0);
  const pitch = Number(bot.entity.pitch || 0);
  const eyeHeight = Number((bot.entity as any).eyeHeight ?? ((bot.controlState as any)?.sneak ? 1.27 : 1.62));
  const eye = bot.entity.position.offset(0, eyeHeight, 0);
  const cosPitch = Math.cos(pitch);
  const look = new Vec3(-Math.sin(yaw) * cosPitch, Math.sin(pitch), -Math.cos(yaw) * cosPitch);
  const lookNorm = look.norm();
  if (lookNorm < 1e-6) return null;
  const dir = look.scaled(1 / lookNorm);

  let maxDist = reach;
  try {
    const blockHit = (bot as any).world?.raycast?.(eye, dir, reach);
    if (blockHit?.intersect && typeof blockHit.intersect.distanceTo === 'function') {
      maxDist = Math.min(maxDist, blockHit.intersect.distanceTo(eye));
    }
  } catch {}
  if (maxDist <= 1e-4) return null;

  let best: any = null;
  let bestDist = maxDist;
  for (const e of Object.values(bot.entities || {})) {
    if (!e || e === bot.entity || (e as any).isValid === false || !e.position) continue;
    if (e.type !== 'hostile' && e.type !== 'mob' && !(e.type === 'player' && /opponent|dqn|rival|mirror|spar/i.test(e.username || ''))) {
      continue;
    }
    const h = Number((e as any).height ?? 1.8);
    const halfW = Number((e as any).width ?? 0.6) * 0.5 + 0.1;
    const minX = e.position.x - halfW, maxX = e.position.x + halfW;
    const minY = e.position.y - 0.1, maxY = e.position.y + h + 0.1;
    const minZ = e.position.z - halfW, maxZ = e.position.z + halfW;

    let tMin = 0;
    let tMax = bestDist;
    const axes: [number, number, number, number][] = [
      [eye.x, dir.x, minX, maxX],
      [eye.y, dir.y, minY, maxY],
      [eye.z, dir.z, minZ, maxZ],
    ];
    let hit = true;
    for (const [o, d, bMin, bMax] of axes) {
      if (Math.abs(d) <= 1e-9) {
        if (o < bMin || o > bMax) {
          hit = false;
          break;
        }
      } else {
        const inv = 1 / d;
        const a = (bMin - o) * inv;
        const b = (bMax - o) * inv;
        tMin = Math.max(tMin, Math.min(a, b));
        tMax = Math.min(tMax, Math.max(a, b));
        if (tMax < tMin) {
          hit = false;
          break;
        }
      }
    }
    if (hit && tMin <= bestDist) {
      bestDist = tMin;
      best = e;
    }
  }
  return best;
}

export class VLACompanionClient {
  private daemonUrl: string;

  constructor(daemonUrl = 'http://127.0.0.1:8765') {
    this.daemonUrl = daemonUrl;
  }

  /**
   * Purely egocentric 20-dim bodily proprioception vector matching StateEncoder.extractProprioception20.
   */
  public extractProprioception20(bot: Bot, targetBlockId = 0): number[] {
    const v = new Array(20).fill(0.0);
    if (!bot || !bot.entity) return v;

    v[0] = clamp((bot.health ?? 20) / 20.0, 0, 1);
    v[1] = clamp((bot.food ?? 20) / 20.0, 0, 1);
    v[2] = clamp(((bot as any).oxygenLevel ?? 20) / 20.0, 0, 1);

    let rawYaw = (bot.entity.yaw || 0) % (2 * Math.PI);
    if (rawYaw > Math.PI) rawYaw -= 2 * Math.PI;
    if (rawYaw < -Math.PI) rawYaw += 2 * Math.PI;
    v[3] = clamp(rawYaw / Math.PI, -1, 1);
    v[4] = clamp((bot.entity.pitch || 0) / (Math.PI / 2.0), -1, 1);

    v[5] = clamp(bot.entity.velocity?.x ?? 0, -1, 1);
    v[6] = clamp(bot.entity.velocity?.y ?? 0, -1, 1);
    v[7] = clamp(bot.entity.velocity?.z ?? 0, -1, 1);
    v[8] = bot.entity.onGround ? 1.0 : 0.0;
    v[9] = (bot.entity as any).isInWater ? 1.0 : 0.0;
    v[10] = (bot.entity as any).isInLava ? 1.0 : 0.0;
    v[11] = Boolean((bot as any).usingHeldItem || (bot as any)._vlaItemUseState?.activated) ? 1.0 : 0.0;

    const mainHand = bot.heldItem;
    const heldLower = cleanMcName(mainHand?.name);
    const atkCooldownMs = heldLower.includes('_axe')
      ? 1020
      : heldLower.includes('_sword')
        ? 630
        : 480;
    const lastAtkAt = Number((bot as any)._lastAttackAt || 0);
    v[12] = lastAtkAt === 0 || Date.now() - lastAtkAt >= atkCooldownMs ? 1.0 : 0.0;

    const targetDigBlk = (bot as any).targetDigBlock;
    const digStart = Number((bot as any)._vlaDigStartedAt || 0);
    if (targetDigBlk && digStart > 0) {
      let digDurMs = 1500;
      try {
        if (typeof (bot as any).digTime === 'function') {
          const dt = Number((bot as any).digTime(targetDigBlk));
          if (Number.isFinite(dt) && dt > 0) digDurMs = Math.max(50, dt);
        }
      } catch {}
      v[13] = clamp((Date.now() - digStart) / digDurMs, 0, 1);
    } else {
      v[13] = 0.0;
    }

    const offHand = (bot.inventory as any)?.slots?.[45];
    const offLower = cleanMcName(offHand?.name);
    v[14] = heldLower.includes('sword') ? 1.0 : 0.0;
    v[15] = offLower.includes('shield') ? 1.0 : 0.0;
    v[16] = heldLower.includes('bow') ? 1.0 : 0.0;
    v[17] = heldLower.includes('pickaxe') ? 1.0 : heldLower.includes('_axe') ? 0.5 : 0.0;

    const isWorkstationHeld =
      heldLower === 'crafting_table' ||
      heldLower === 'furnace' ||
      heldLower === 'smoker' ||
      heldLower === 'blast_furnace';
    v[18] = isWorkstationHeld ? 1.0 : isHeldBlockItem(bot, heldLower) ? 0.5 : 0.0;

    let crosshairId = 0;
    try {
      const targetBlk = raycastCursorBlock(bot, 4.5);
      if (targetBlk && targetBlk.name && targetBlk.name !== 'air') {
        crosshairId = mapBlockNameToCanonicalId(targetBlk.name);
      }
    } catch {}
    if (crosshairId <= 0) {
      v[19] = 0.0;
    } else if (targetBlockId > 0 && crosshairId === targetBlockId) {
      v[19] = 1.0;
    } else {
      v[19] = 0.5;
    }

    return v;
  }

  /**
   * Extracts 15x15x15 canonical MC 1.20.4 block IDs (dx=-7..7, dy=-3..11, dz=-7..7).
   */
  public extractLocalVoxels(bot: Bot): number[] {
    const voxels = new Array(VOXEL_LEN).fill(0);
    if (!bot?.entity?.position || !bot.blockAt) return voxels;
    const bx = Math.floor(bot.entity.position.x);
    const by = Math.floor(bot.entity.position.y);
    const bz = Math.floor(bot.entity.position.z);
    let idx = 0;
    for (let dx = -7; dx <= 7; dx++) {
      for (let dy = -3; dy <= 11; dy++) {
        for (let dz = -7; dz <= 7; dz++) {
          const b = bot.blockAt(new Vec3(bx + dx, by + dy, bz + dz));
          voxels[idx++] = mapBlockNameToCanonicalId(b?.name);
        }
      }
    }
    return voxels;
  }

  public extractLocalVoxelsU16Base64(bot: Bot): string {
    return encodeVoxelsU16Base64(this.extractLocalVoxels(bot));
  }

  /**
   * Extracts top 16 nearest entities around bot into a 16x12 radar matrix matching StateEncoder.java.
   */
  public extractEntityRadar(bot: Bot): number[][] {
    const radar: number[][] = Array.from({ length: 16 }, () => new Array(12).fill(0));
    if (!bot?.entity?.position) return radar;
    const botPos = bot.entity.position;

    const sorted = Object.values(bot.entities || {})
      .filter((e: any) => {
        if (!e || e === bot.entity || !e.position || e.isValid === false) return false;
        const name = cleanMcName(e.name || e.displayName || '');
        if (name === 'experience_orb') return false;
        const maxRange = isBossOrCrystalEntity(name) ? 128.0 : 48.0;
        return e.position.distanceTo(botPos) <= maxRange;
      })
      .sort((a: any, b: any) => {
        const nameA = cleanMcName(a.name || a.displayName || '');
        const nameB = cleanMcName(b.name || b.displayName || '');
        const pA = getEntityPriority(nameA, a.type);
        const pB = getEntityPriority(nameB, b.type);
        if (pA !== pB) return pA - pB;
        return a.position.distanceTo(botPos) - b.position.distanceTo(botPos);
      })
      .slice(0, 16);

    for (let i = 0; i < sorted.length; i++) {
      const e: any = sorted[i];
      const name = cleanMcName(e.name || e.displayName || '');
      const dx = clamp((e.position.x - botPos.x) / 32.0, -1, 1);
      const dy = clamp((e.position.y - botPos.y) / 16.0, -1, 1);
      const dz = clamp((e.position.z - botPos.z) / 32.0, -1, 1);
      const dist = clamp(e.position.distanceTo(botPos) / 32.0, 0, 1);
      const vx = Number.isFinite(e.velocity?.x) ? clamp(e.velocity.x, -1, 1) : 0;
      const vy = Number.isFinite(e.velocity?.y) ? clamp(e.velocity.y, -1, 1) : 0;
      const vz = Number.isFinite(e.velocity?.z) ? clamp(e.velocity.z, -1, 1) : 0;
      const isHostile = e.type === 'hostile' || VLA_HOSTILE_NAMES.has(name) ? 1.0 : 0.0;
      const isCreeper = name === 'creeper' ? 1.0 : 0.0;
      const isSkeleton = name === 'skeleton' || name === 'stray' ? 1.0 : 0.0;
      const isBossOrCrystal = isBossOrCrystalEntity(name) ? 1.0 : 0.0;
      const fuseOrItemFlag =
        isCreeper > 0 && Number(e.metadata?.[16]) > 0
          ? 1.0
          : name === 'item' || e.type === 'object'
            ? 0.5
            : 0.0;

      radar[i] = [
        Number(dx.toFixed(4)),
        Number(dy.toFixed(4)),
        Number(dz.toFixed(4)),
        Number(dist.toFixed(4)),
        Number(vx.toFixed(4)),
        Number(vy.toFixed(4)),
        Number(vz.toFixed(4)),
        isHostile,
        isCreeper,
        isSkeleton,
        isBossOrCrystal,
        fuseOrItemFlag,
      ];
    }

    return radar;
  }

  public async resetMotorHidden(botId: string): Promise<void> {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 500);
      await fetch(`${this.daemonUrl}/motor/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ bot_id: botId }),
      });
      clearTimeout(timeout);
    } catch {}
  }

  public async stepMotorPolicy(
    bot: Bot,
    goalSpec: FrozenGoalSpec,
    explore?: boolean
  ): Promise<V3MotorAction | null> {
    if (!bot?.entity) return null;
    const proprio20 = this.extractProprioception20(bot, goalSpec.target_block_id);
    const voxels_b64 = this.extractLocalVoxelsU16Base64(bot);
    const entities = this.extractEntityRadar(bot);
    const shouldExplore = explore ?? (process.env.NEURAL_MOTOR_EXPLORE === 'true');

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 300);
      const res = await fetch(`${this.daemonUrl}/motor/step`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          bot_id: bot.username || 'NeuroAgent',
          proprio20,
          voxels_b64,
          entities,
          goal_spec: goalSpec,
          explore: shouldExplore,
        }),
      });
      clearTimeout(timeout);
      if (!res.ok) return null;
      const data = (await res.json()) as { action?: V3MotorAction };
      return data.action || null;
    } catch {
      return null;
    }
  }

  public async queryFeasibility(
    bot: Bot,
    goalSpec: FrozenGoalSpec
  ): Promise<FeasibilityResult | null> {
    if (!bot?.entity) return null;
    const proprio20 = this.extractProprioception20(bot, goalSpec.target_block_id);
    const voxels_b64 = this.extractLocalVoxelsU16Base64(bot);
    const entities = this.extractEntityRadar(bot);

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 300);
      const res = await fetch(`${this.daemonUrl}/motor/feasibility`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          bot_id: bot.username || 'NeuroAgent',
          proprio20,
          voxels_b64,
          entities,
          goal_spec: goalSpec,
        }),
      });
      clearTimeout(timeout);
      if (!res.ok) return null;
      return (await res.json()) as FeasibilityResult;
    } catch {
      return null;
    }
  }

  /**
   * Executes 1 closed-loop tick (50ms @ 20Hz) of Brain 1's output with exact Lockstep parity:
   *  - Relative aim applied directly to current bot yaw/pitch
   *  - Universal BlockItem placement (no hardcoded block whitelist)
   *  - Crosshair-cone melee (dot > 0.65, reach = 3.4, no blind auto-aim)
   *  - Direct hotbar slot selection (0..8, -1 = keep)
   */
  public async executeSingleTickAction(
    bot: Bot,
    action: V3MotorAction,
    options?: {
      allowItemDrop?: boolean;
      allowDig?: boolean;
      allowAttack?: boolean;
      allowUseItem?: boolean;
      allowPlaceBlock?: boolean;
      persistItemUse?: boolean;
      abortSignal?: AbortSignal;
      onStrike?: () => void;
      onBowRelease?: () => void;
    }
  ): Promise<{ strikes: number; bowReleases: number }> {
    if (!bot?.entity || options?.abortSignal?.aborted) {
      return { strikes: 0, bowReleases: 0 };
    }

    const allowDig = options?.allowDig !== false;
    const allowItemDrop = options?.allowItemDrop === true;
    const allowAttack = options?.allowAttack !== false;
    const allowUseItem = options?.allowUseItem !== false;
    const allowPlaceBlock = options?.allowPlaceBlock !== false;
    const persistItemUse = options?.persistItemUse === true;

    const prevUseState = persistItemUse ? (bot as any)._vlaItemUseState : null;
    let itemActivated = Boolean(prevUseState?.activated);
    let useTicks = Number(prevUseState?.useTicks || 0);
    let strikes = 0;
    let bowReleases = 0;

    (bot as any)._vlaMotorControlActive = true;
    try {
      // 1. 1-tick relative aim from current camera orientation
      const curYaw = bot.entity.yaw || 0;
      const curPitch = bot.entity.pitch || 0;
      const clampedDyaw = clamp(Number.isFinite(action.delta_yaw) ? action.delta_yaw : 0, -180, 180);
      const clampedDpitch = clamp(Number.isFinite(action.delta_pitch) ? action.delta_pitch : 0, -90, 90);
      const targetYaw = curYaw + (clampedDyaw * Math.PI) / 180.0;
      const targetPitch = clamp(curPitch + (clampedDpitch * Math.PI) / 180.0, -Math.PI / 2, Math.PI / 2);
      try {
        await bot.look(targetYaw, targetPitch, true);
      } catch {}

      // 2. Discrete movement states
      bot.setControlState('forward', action.move_z > 0.1);
      bot.setControlState('back', action.move_z < -0.1);
      bot.setControlState('left', action.move_x < -0.1);
      bot.setControlState('right', action.move_x > 0.1);
      bot.setControlState('jump', Boolean(action.jump && (bot.entity.onGround || (bot.entity as any).isInWater)));
      bot.setControlState('sprint', Boolean(action.sprint && action.move_z > 0.1 && !action.sneak));
      bot.setControlState('sneak', Boolean(action.sneak));

      // 3. Direct hotbar selection
      if (Number.isInteger(action.hotbar_slot) && action.hotbar_slot >= 0 && action.hotbar_slot < 9) {
        try {
          if (typeof (bot as any).setQuickBarSlot === 'function') {
            (bot as any).setQuickBarSlot(action.hotbar_slot);
          }
        } catch {}
      }

      // 4. Authentic vanilla single-raycast melee attack (always swing & reset cooldown on click)
      const heldLower = cleanMcName(bot.heldItem?.name);
      if (allowAttack && action.attack) {
        try {
          (bot as any)._lastAttackAt = Date.now();
          bot.swingArm?.('right');
          const target = findCrosshairMeleeTarget(bot, 3.0);
          if (target) {
            if (itemActivated) {
              try { bot.deactivateItem?.(); } catch {}
              itemActivated = false;
              useTicks = 0;
            }
            bot.attack?.(target);
            strikes++;
            options?.onStrike?.();
          }
        } catch {}
      }

      // 5. Use item: universal BlockItem placement, bow, shield, food
      if (allowUseItem && action.use_item) {
        useTicks++;
        if (allowPlaceBlock && isHeldBlockItem(bot, heldLower) && typeof (bot as any).placeBlock === 'function') {
          const nowMs = Date.now();
          const lastPlaceAt = Number((bot as any)._vlaLastPlaceAt || 0);
          if (nowMs - lastPlaceAt >= 150) {
            try {
              const refBlock = raycastCursorBlock(bot, 4.5);
              if (refBlock && refBlock.name !== 'air' && refBlock.boundingBox === 'block') {
                const faceVec =
                  typeof refBlock.face === 'number' && BLOCK_FACE_NORMALS[refBlock.face]
                    ? BLOCK_FACE_NORMALS[refBlock.face]
                    : new Vec3(0, 1, 0);
                (bot as any)._vlaLastPlaceAt = nowMs;
                void (bot as any).placeBlock(refBlock, faceVec).catch(() => {});
              }
            } catch {}
          }
        } else if (!itemActivated) {
          try {
            const offHand = (bot.inventory as any)?.slots?.[45];
            const useOffHandShield = Boolean(
              offHand?.name?.includes('shield') &&
                !/(bow|crossbow|trident|shield|apple|beef|bread|carrot|potion|milk|bucket)/i.test(heldLower)
            );
            bot.activateItem?.(useOffHandShield);
            itemActivated = true;
          } catch {}
        }
      } else if (itemActivated) {
        try { bot.deactivateItem?.(); } catch {}
        if (heldLower.includes('bow') && useTicks >= 6) {
          bowReleases++;
          (bot as any)._bowReleaseCount = Number((bot as any)._bowReleaseCount || 0) + 1;
          options?.onBowRelease?.();
        }
        itemActivated = false;
        useTicks = 0;
      } else {
        useTicks = 0;
      }

      // 6. Dig block
      if (allowDig && action.dig_block) {
        try {
          const targetBlk = raycastCursorBlock(bot, 4.5);
          if (
            targetBlk &&
            targetBlk.name !== 'air' &&
            targetBlk.name !== 'bedrock' &&
            !(bot as any).targetDigBlock &&
            typeof bot.dig === 'function'
          ) {
            (bot as any)._vlaDigStartedAt = Date.now();
            void bot.dig(targetBlk, 'ignore').catch(() => {});
          }
        } catch {}
      }

      // 7. Drop item
      if (allowItemDrop && action.drop_item && bot.heldItem && typeof bot.toss === 'function') {
        try {
          (bot as any)._lastDropItemAt = Date.now();
          void bot.toss(bot.heldItem.type, null, 1).catch(() => {});
        } catch {}
      }

      await new Promise((r) => setTimeout(r, 50));
    } finally {
      (bot as any)._vlaMotorControlActive = false;
      if (persistItemUse && !options?.abortSignal?.aborted) {
        (bot as any)._vlaItemUseState = { activated: itemActivated, useTicks };
      } else {
        if (persistItemUse) (bot as any)._vlaItemUseState = null;
        if (itemActivated) {
          try { bot.deactivateItem?.(); } catch {}
        }
      }
    }
    return { strikes, bowReleases };
  }

  public buildGoalSpec(params: {
    skillType?: string;
    targetName?: string | null;
    botPos?: { x: number; y: number; z: number } | null;
    targetPos?: { x: number; y: number; z: number } | null;
  }): FrozenGoalSpec {
    return buildGoalSpec(params);
  }
}

export { mapBlockNameToCanonicalId, buildGoalSpec, encodeVoxelsU16Base64 };
