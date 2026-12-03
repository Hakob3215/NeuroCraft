/**
 * Generates valid Minecraft 1.20.4 ReplayMod (.mcpr) showcase fixtures + optional
 * paired .telemetry.json.gz sidecars using strictly off-the-shelf libraries:
 *   - minecraft-protocol (createSerializer for 1.20.4 PLAY clientbound)
 *   - prismarine-chunk (1.20.4 real chunk column binary encoding)
 *   - jszip (standard .mcpr archive: metaData.json + recording.tmcpr)
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import JSZip from 'jszip';
import mcProtocol from 'minecraft-protocol';
const { createSerializer, states } = mcProtocol;
import minecraftData from 'minecraft-data';
import prismarineChunk from 'prismarine-chunk';
import { Vec3 } from 'vec3';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.resolve(__dirname, '..', 'public', 'replays');
fs.mkdirSync(outDir, { recursive: true });

const VERSION = '1.20.4';
const mcData = minecraftData(VERSION);
const Chunk = prismarineChunk(VERSION);
const serializer = createSerializer({ state: states.PLAY, isServer: true, version: VERSION });

function stateId(blockName) {
  const b = mcData.blocksByName[blockName];
  if (!b) throw new Error(`Unknown 1.20.4 block: ${blockName}`);
  return b.defaultState;
}

function entityTypeId(name) {
  const e = mcData.entitiesByName[name];
  if (!e) throw new Error(`Unknown 1.20.4 entity: ${name}`);
  return e.id;
}

function radToByte(rad) {
  let b = Math.round((rad / (2 * Math.PI)) * 256) % 256;
  if (b > 127) b -= 256;
  if (b < -128) b += 256;
  return b;
}

class McprBuilder {
  constructor(serverName) {
    this.serverName = serverName;
    this.frames = [];
    this.maxTs = 0;
  }

  addPacket(timestampMs, name, params) {
    const payload = serializer.createPacketBuffer({ name, params });
    const header = Buffer.alloc(8);
    header.writeInt32BE(Math.round(timestampMs), 0);
    header.writeInt32BE(payload.length, 4);
    this.frames.push(header, payload);
    if (timestampMs > this.maxTs) this.maxTs = timestampMs;
  }

  addChunk(timestampMs, cx, cz, chunk) {
    this.addPacket(timestampMs, 'map_chunk', {
      x: cx,
      z: cz,
      heightmaps: { type: 'compound', name: '', value: {} },
      chunkData: chunk.dump(),
      blockEntities: [],
      skyLightMask: [],
      blockLightMask: [],
      emptySkyLightMask: [],
      emptyBlockLightMask: [],
      skyLight: [],
      blockLight: []
    });
  }

  async writeMcpr(filePath, players = ['NeuroAgent']) {
    const zip = new JSZip();
    const meta = {
      singleplayer: false,
      serverName: this.serverName,
      duration: Math.round(this.maxTs),
      date: Date.now(),
      mcversion: VERSION,
      fileFormat: 'MCPR',
      fileFormatVersion: 14,
      protocol: mcData.version.version,
      generator: 'NeuroCraft 1.20.4 Fixture Generator',
      selfId: -1,
      players
    };
    zip.file('metaData.json', JSON.stringify(meta, null, 2));
    zip.file('recording.tmcpr', Buffer.concat(this.frames));
    const buf = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' });
    fs.writeFileSync(filePath, buf);
  }
}

function fillFlatChunk(topBlock = 'grass_block', subBlock = 'dirt', baseY = 64) {
  const chunk = new Chunk();
  const sStone = stateId('stone');
  const sSub = stateId(subBlock);
  const sTop = stateId(topBlock);
  const plainsBiomeId = mcData.biomesByName.plains?.id ?? 39;

  for (let x = 0; x < 16; x++) {
    for (let z = 0; z < 16; z++) {
      for (let y = baseY - 4; y < baseY - 1; y++) {
        chunk.setBlockStateId(new Vec3(x, y, z), sStone);
      }
      chunk.setBlockStateId(new Vec3(x, baseY - 1, z), sSub);
      chunk.setBlockStateId(new Vec3(x, baseY, z), sTop);
      for (let y = baseY - 4; y <= baseY + 24; y++) {
        chunk.setSkyLight(new Vec3(x, y, z), 15);
        chunk.setBiomeId(new Vec3(x, y, z), plainsBiomeId);
      }
    }
  }
  return chunk;
}

function placeTree(chunk, lx, baseY, lz) {
  const log = stateId('oak_log');
  const leaves = stateId('oak_leaves');
  for (let dy = 1; dy <= 4; dy++) {
    chunk.setBlockStateId(new Vec3(lx, baseY + dy, lz), log);
  }
  for (let dy = 3; dy <= 5; dy++) {
    const r = dy === 5 ? 1 : 2;
    for (let dx = -r; dx <= r; dx++) {
      for (let dz = -r; dz <= r; dz++) {
        const x = lx + dx;
        const z = lz + dz;
        if (x < 0 || x > 15 || z < 0 || z > 15) continue;
        if (dy < 5 && dx === 0 && dz === 0) continue;
        chunk.setBlockStateId(new Vec3(x, baseY + dy, z), leaves);
      }
    }
  }
}

function writeGzipJson(filePath, obj) {
  const gz = zlib.gzipSync(Buffer.from(JSON.stringify(obj)));
  fs.writeFileSync(filePath, gz);
}

// ============================================================================
// Scenario 1: Forest Outpost Gathering & Crafting (.mcpr + telemetry sidecar)
// ============================================================================
async function buildForestOutpost() {
  const b = new McprBuilder('Forest Outpost');
  const baseY = 64;

  // Build 3x3 chunks around (0, 0)
  for (let cx = -1; cx <= 1; cx++) {
    for (let cz = -1; cz <= 1; cz++) {
      const chunk = fillFlatChunk('grass_block', 'dirt', baseY);
      if (cx === 0 && cz === 0) {
        // Oak trees
        placeTree(chunk, 4, baseY, 4);
        placeTree(chunk, 11, baseY, 3);
        placeTree(chunk, 12, baseY, 12);

        // Small cobblestone shelter corner + furnace + crafting table + gold goal block
        const cobble = stateId('cobblestone');
        const planks = stateId('oak_planks');
        for (let x = 2; x <= 6; x++) {
          chunk.setBlockStateId(new Vec3(x, baseY + 1, 11), cobble);
          chunk.setBlockStateId(new Vec3(x, baseY + 2, 11), planks);
        }
        chunk.setBlockStateId(new Vec3(3, baseY + 1, 10), stateId('furnace'));
        chunk.setBlockStateId(new Vec3(5, baseY + 1, 10), stateId('gold_block'));
        chunk.setBlockStateId(new Vec3(8, baseY + 1, 8), stateId('iron_ore'));

        // Small water pond
        const water = stateId('water');
        for (let x = 8; x <= 10; x++) {
          for (let z = 6; z <= 8; z++) {
            if (x === 8 && z === 8) continue;
            chunk.setBlockStateId(new Vec3(x, baseY, z), water);
          }
        }
      } else if (cx === -1 && cz === 0) {
        placeTree(chunk, 10, baseY, 8);
      } else if (cx === 0 && cz === -1) {
        placeTree(chunk, 7, baseY, 11);
      }
      b.addChunk(0, cx, cz, chunk);
    }
  }

  // Spawn NeuroAgent (player), cow, and zombie
  const playerId = 101;
  const cowId = 201;
  const zombieId = 202;

  b.addPacket(0, 'spawn_entity', {
    entityId: playerId,
    objectUUID: '00000000-0000-4000-8000-000000000101',
    type: entityTypeId('player'),
    x: 6.5, y: baseY + 1, z: 7.5,
    pitch: 0, yaw: radToByte(Math.PI * 0.75), headPitch: radToByte(Math.PI * 0.75),
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });
  b.addPacket(0, 'spawn_entity', {
    entityId: cowId,
    objectUUID: '00000000-0000-4000-8000-000000000201',
    type: entityTypeId('cow'),
    x: 10.5, y: baseY + 1, z: 10.5,
    pitch: 0, yaw: radToByte(-0.6), headPitch: radToByte(-0.6),
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });
  b.addPacket(0, 'spawn_entity', {
    entityId: zombieId,
    objectUUID: '00000000-0000-4000-8000-000000000202',
    type: entityTypeId('zombie'),
    x: 13.5, y: baseY + 1, z: 6.5,
    pitch: 0, yaw: radToByte(1.4), headPitch: radToByte(1.4),
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });

  const telemetryFrames = [];
  const totalTicks = 200; // 10 seconds
  let px = 6.5, pz = 7.5;
  let cxPos = 10.5, czPos = 10.5;
  let zx = 13.5, zz = 6.5;

  for (let tick = 1; tick <= totalTicks; tick++) {
    const ts = tick * 50;
    const u = tick / totalTicks;

    // Smooth path: walk to oak tree (4.5, 5.2), chop logs, walk to outpost (4.5, 9.6), place crafting table
    let tx, tz, goal, thought, toolCall, toolGate, actions;
    if (tick <= 60) {
      const f = tick / 60;
      tx = 6.5 + (4.8 - 6.5) * f;
      tz = 7.5 + (5.2 - 7.5) * f;
      goal = 'Gather Oak Logs';
      thought = 'Approaching nearby oak tree at (4, 65, 4) to harvest wood for crafting.';
      toolCall = 'none';
      toolGate = 0.08;
      actions = ['move_forward', 'sprint'];
    } else if (tick <= 105) {
      tx = 4.8;
      tz = 5.2;
      goal = 'Gather Oak Logs';
      thought = 'Mining oak_log blocks from tree trunk while monitoring hostile zombie radar.';
      toolCall = 'none';
      toolGate = 0.14;
      actions = ['dig_block', 'attack'];
      if (tick === 80) {
        b.addPacket(ts, 'block_change', { location: { x: 4, y: baseY + 1, z: 4 }, type: stateId('air') });
        b.addPacket(ts, 'animation', { entityId: playerId, animation: 0 });
      }
      if (tick === 98) {
        b.addPacket(ts, 'block_change', { location: { x: 4, y: baseY + 2, z: 4 }, type: stateId('air') });
        b.addPacket(ts, 'animation', { entityId: playerId, animation: 0 });
      }
    } else if (tick <= 155) {
      const f = (tick - 105) / 50;
      tx = 4.8 + (4.5 - 4.8) * f;
      tz = 5.2 + (9.5 - 5.2) * f;
      goal = 'Craft & Place Workbench';
      thought = 'Returning to cobblestone outpost to convert oak_log -> oak_planks -> crafting_table.';
      toolCall = tick > 135 ? 'craft_item(crafting_table)' : 'craft_item(oak_planks)';
      toolGate = 0.86;
      actions = ['move_forward'];
    } else {
      tx = 4.5 + Math.sin((tick - 155) * 0.08) * 0.4;
      tz = 9.5;
      goal = 'Craft & Place Workbench';
      thought = 'Placed crafting_table next to furnace; ready for stone tool progression.';
      toolCall = 'place_block(crafting_table)';
      toolGate = 0.72;
      actions = ['use_item'];
      if (tick === 160) {
        b.addPacket(ts, 'block_change', { location: { x: 4, y: baseY + 1, z: 10 }, type: stateId('crafting_table') });
      }
    }

    const dx = tx - px;
    const dz = tz - pz;
    const yaw = Math.atan2(-dx, dz);
    px = tx;
    pz = tz;

    b.addPacket(ts, 'entity_teleport', {
      entityId: playerId,
      x: px, y: baseY + 1, z: pz,
      yaw: radToByte(yaw), pitch: radToByte(0.08),
      onGround: true
    });
    b.addPacket(ts, 'entity_head_rotation', { entityId: playerId, headYaw: radToByte(yaw) });

    // Wander cow & patrol zombie
    cxPos = 10.5 + Math.sin(u * Math.PI * 2) * 1.4;
    czPos = 10.5 + Math.cos(u * Math.PI * 2) * 1.2;
    b.addPacket(ts, 'entity_teleport', {
      entityId: cowId,
      x: cxPos, y: baseY + 1, z: czPos,
      yaw: radToByte(u * Math.PI * 2), pitch: 0, onGround: true
    });

    zx = 13.5 - Math.sin(u * Math.PI * 3) * 1.5;
    zz = 6.5 + Math.cos(u * Math.PI * 2) * 1.6;
    b.addPacket(ts, 'entity_teleport', {
      entityId: zombieId,
      x: zx, y: baseY + 1, z: zz,
      yaw: radToByte(Math.atan2(-(px - zx), pz - zz)), pitch: 0, onGround: true
    });

    telemetryFrames.push({
      t: ts,
      tick,
      sys2: { goal, thought, toolCall },
      sys1: {
        value: Number((0.42 + u * 0.52).toFixed(3)),
        toolGate,
        aimDeltaYaw: Number((Math.sin(tick * 0.2) * 3.2).toFixed(1)),
        aimDeltaPitch: Number((Math.cos(tick * 0.15) * 1.4).toFixed(1)),
        actions
      }
    });
  }

  await b.writeMcpr(path.join(outDir, 'forest_outpost.mcpr'));
  writeGzipJson(path.join(outDir, 'forest_outpost.telemetry.json.gz'), {
    meta: { scenario: 'Forest Outpost', version: VERSION },
    frames: telemetryFrames
  });
}

// ============================================================================
// Scenario 2: Tactical Combat Arena (.mcpr + telemetry sidecar)
// ============================================================================
async function buildCombatArena() {
  const b = new McprBuilder('Combat Arena');
  const baseY = 64;

  for (let cx = -1; cx <= 1; cx++) {
    for (let cz = -1; cz <= 1; cz++) {
      const chunk = fillFlatChunk('stone_bricks', 'stone', baseY);
      if (cx === 0 && cz === 0) {
        const pillar = stateId('polished_deepslate');
        const lantern = stateId('glowstone');
        for (const [px, pz] of [[2, 2], [13, 2], [2, 13], [13, 13]]) {
          for (let dy = 1; dy <= 4; dy++) {
            chunk.setBlockStateId(new Vec3(px, baseY + dy, pz), dy === 4 ? lantern : pillar);
          }
        }
      }
      b.addChunk(0, cx, cz, chunk);
    }
  }

  const playerId = 301;
  const skelId = 302;
  const creepId = 303;

  b.addPacket(0, 'spawn_entity', {
    entityId: playerId,
    objectUUID: '00000000-0000-4000-8000-000000000301',
    type: entityTypeId('player'),
    x: 8, y: baseY + 1, z: 11,
    pitch: 0, yaw: radToByte(Math.PI), headPitch: radToByte(Math.PI),
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });
  b.addPacket(0, 'spawn_entity', {
    entityId: skelId,
    objectUUID: '00000000-0000-4000-8000-000000000302',
    type: entityTypeId('skeleton'),
    x: 8, y: baseY + 1, z: 5,
    pitch: 0, yaw: 0, headPitch: 0,
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });
  b.addPacket(0, 'spawn_entity', {
    entityId: creepId,
    objectUUID: '00000000-0000-4000-8000-000000000303',
    type: entityTypeId('creeper'),
    x: 11, y: baseY + 1, z: 6,
    pitch: 0, yaw: 0, headPitch: 0,
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });

  const telemetryFrames = [];
  const totalTicks = 180;
  let skelAlive = true;

  for (let tick = 1; tick <= totalTicks; tick++) {
    const ts = tick * 50;
    const u = tick / totalTicks;
    const angle = u * Math.PI * 2.2;
    const px = 8 + Math.sin(angle) * 3.4;
    const pz = 8 + Math.cos(angle) * 3.4;
    const py = baseY + 1 + (tick % 24 < 6 ? 0.45 : 0);

    const sx = 8 + Math.sin(angle * 0.5) * 1.1;
    const sz = 6.2;
    const cxPos = 10.5 - Math.cos(angle * 0.7) * 1.4;
    const czPos = 7.5 + Math.sin(angle * 0.7) * 1.4;

    const targetX = skelAlive ? sx : cxPos;
    const targetZ = skelAlive ? sz : czPos;
    const yaw = Math.atan2(-(targetX - px), targetZ - pz);

    b.addPacket(ts, 'entity_teleport', {
      entityId: playerId, x: px, y: py, z: pz,
      yaw: radToByte(yaw), pitch: 0, onGround: py === baseY + 1
    });
    b.addPacket(ts, 'entity_head_rotation', { entityId: playerId, headYaw: radToByte(yaw) });

    if (skelAlive) {
      b.addPacket(ts, 'entity_teleport', {
        entityId: skelId, x: sx, y: baseY + 1, z: sz,
        yaw: radToByte(Math.atan2(-(px - sx), pz - sz)), pitch: 0, onGround: true
      });
      if (tick === 95) {
        b.addPacket(ts, 'entity_status', { entityId: skelId, entityStatus: 2 });
        b.addPacket(ts, 'entity_destroy', { entityIds: [skelId] });
        skelAlive = false;
      }
    }

    b.addPacket(ts, 'entity_teleport', {
      entityId: creepId, x: cxPos, y: baseY + 1, z: czPos,
      yaw: radToByte(Math.atan2(-(px - cxPos), pz - czPos)), pitch: 0, onGround: true
    });

    telemetryFrames.push({
      t: ts,
      tick,
      sys2: {
        goal: skelAlive ? 'Eliminate Skeleton Archer' : 'Kite & Neutralize Creeper',
        thought: skelAlive
          ? 'Strafing laterally to dodge arrow line-of-sight while closing melee range.'
          : 'Maintaining 4.5-block kite spacing from creeper fuse radius.',
        toolCall: 'none'
      },
      sys1: {
        value: Number((0.55 + u * 0.4).toFixed(3)),
        toolGate: 0.05,
        aimDeltaYaw: Number((Math.cos(tick * 0.25) * 4.1).toFixed(1)),
        aimDeltaPitch: 0.4,
        actions: tick % 24 < 6 ? ['strafe', 'jump', 'attack'] : ['strafe', 'sprint']
      }
    });
  }

  await b.writeMcpr(path.join(outDir, 'combat_arena.mcpr'));
  writeGzipJson(path.join(outDir, 'combat_arena.telemetry.json.gz'), {
    meta: { scenario: 'Combat Arena', version: VERSION },
    frames: telemetryFrames
  });
}

// ============================================================================
// Scenario 3: Standalone Parkour Course (plain .mcpr WITHOUT sidecar)
// ============================================================================
async function buildStandaloneParkour() {
  const b = new McprBuilder('Parkour Islands');
  const baseY = 64;

  for (let cx = -1; cx <= 1; cx++) {
    for (let cz = -1; cz <= 1; cz++) {
      const chunk = fillFlatChunk('water', 'sand', baseY);
      if (cx === 0 && cz === 0) {
        const quartz = stateId('quartz_block');
        const emerald = stateId('emerald_block');
        const gold = stateId('gold_block');
        const pads = [
          [3, 65, 8, quartz],
          [6, 66, 8, quartz],
          [9, 67, 8, gold],
          [12, 68, 8, emerald]
        ];
        for (const [px, py, pz, blk] of pads) {
          for (let dx = -1; dx <= 1; dx++) {
            for (let dz = -1; dz <= 1; dz++) {
              chunk.setBlockStateId(new Vec3(px + dx, py, pz + dz), blk);
            }
          }
        }
      }
      b.addChunk(0, cx, cz, chunk);
    }
  }

  const playerId = 401;
  b.addPacket(0, 'spawn_entity', {
    entityId: playerId,
    objectUUID: '00000000-0000-4000-8000-000000000401',
    type: entityTypeId('player'),
    x: 3.5, y: 66, z: 8.5,
    pitch: 0, yaw: radToByte(-Math.PI / 2), headPitch: radToByte(-Math.PI / 2),
    objectData: 0, velocity: { x: 0, y: 0, z: 0 }
  });

  const waypoints = [
    { x: 3.5, y: 66, z: 8.5 },
    { x: 6.5, y: 67, z: 8.5 },
    { x: 9.5, y: 68, z: 8.5 },
    { x: 12.5, y: 69, z: 8.5 }
  ];

  const totalTicks = 120;
  for (let tick = 1; tick <= totalTicks; tick++) {
    const ts = tick * 50;
    const segLen = totalTicks / (waypoints.length - 1);
    const segIdx = Math.min(waypoints.length - 2, Math.floor((tick - 1) / segLen));
    const localT = ((tick - 1) - segIdx * segLen) / segLen;
    const a = waypoints[segIdx];
    const c = waypoints[segIdx + 1];
    const x = a.x + (c.x - a.x) * localT;
    const arc = Math.sin(localT * Math.PI) * 1.15;
    const y = a.y + (c.y - a.y) * localT + arc;
    const z = a.z;

    b.addPacket(ts, 'entity_teleport', {
      entityId: playerId,
      x, y, z,
      yaw: radToByte(-Math.PI / 2),
      pitch: radToByte(-0.1),
      onGround: localT < 0.05 || localT > 0.95
    });
  }

  await b.writeMcpr(path.join(outDir, 'standalone_parkour.mcpr'));
}

async function main() {
  await buildForestOutpost();
  await buildCombatArena();
  await buildStandaloneParkour();

  const manifest = {
    version: VERSION,
    replays: [
      {
        title: 'Forest Outpost · Gathering & Crafting',
        file: 'forest_outpost.mcpr',
        sidecar: 'forest_outpost.telemetry.json.gz'
      },
      {
        title: 'Combat Arena · Skeleton & Creeper Kite',
        file: 'combat_arena.mcpr',
        sidecar: 'combat_arena.telemetry.json.gz'
      },
      {
        title: 'Parkour Islands · Plain .mcpr (No Sidecar)',
        file: 'standalone_parkour.mcpr'
      }
    ]
  };
  fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  console.log('[generate-mcpr-fixtures] Wrote 3 valid Minecraft 1.20.4 .mcpr replays + manifest.json into public/replays/');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
