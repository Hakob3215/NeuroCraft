/**
 * Standards-compliant Minecraft 1.20.4 ReplayMod (.mcpr) decoder & playback engine.
 * Built strictly on off-the-shelf libraries:
 *   - jszip: unpacks metaData.json + recording.tmcpr
 *   - minecraft-protocol: decodes raw Minecraft 1.20.4 PLAY clientbound packets
 *   - prismarine-chunk: decodes map_chunk binary column data & tracks block edits
 *   - prismarine-viewer: WorldRenderer + Entities for authentic 3D rendering
 */
import JSZip from 'jszip';
import serializerMod from 'minecraft-protocol/src/transforms/serializer.js';
import states from 'minecraft-protocol/src/states.js';
const { createDeserializer } = serializerMod;
import minecraftData from 'minecraft-data';
import blocks1201 from 'minecraft-data/minecraft-data/data/pc/1.20/blocks.json';
import prismarineChunk from 'prismarine-chunk';
import { Vec3 } from 'vec3';

const KEYFRAME_INTERVAL_MS = 2000;
const RAD_PER_BYTE = (2 * Math.PI) / 256;

// Convert Notchian yaw (0 = +Z South, clockwise in degrees/radians) to prismarine-viewer yaw
function notchianYawToViewer(yawRad) {
  return Math.PI - yawRad;
}

function byteAngleToRad(b) {
  // Signed byte [-128..127] -> radians
  const signed = b > 127 ? b - 256 : b;
  return signed * RAD_PER_BYTE;
}

function cloneEntityMap(entities) {
  const out = new Map();
  for (const [id, e] of entities.entries()) {
    out.set(id, {
      ...e,
      pos: { ...e.pos },
      equipment: e.equipment ? { ...e.equipment } : {}
    });
  }
  return out;
}

export class McprPlayer {
  constructor(viewer) {
    this.viewer = viewer;
    this.metaData = null;
    this.mcVersion = '1.20.4';
    this.mcData = null;
    this.ChunkClass = null;

    // Decoded packet timeline: Array<{ timestamp: number, name: string, params: object }>
    this.packets = [];
    // Periodic snapshots for fast seeking: Array<{ timestamp, packetIndex, entities, blockOverrides, loadedChunkKeys, primaryId }>
    this.keyframes = [];

    // Live playback state
    this.chunks = new Map(); // "cx,cz" -> prismarine-chunk instance (base chunk from map_chunk)
    this.chunkPacketIndex = new Map(); // "cx,cz" -> first packet index that loaded it
    this.renderedChunks = new Set(); // "cx,cz" currently in WorldRenderer
    this.blockOverrides = new Map(); // "x,y,z" -> stateId
    this.entities = new Map(); // entityId -> state
    this.playerNames = new Map(); // uuid -> username
    this.primaryEntityId = null;

    this.durationMs = 0;
    this.currentTimeMs = 0;
    this.cursor = 0;
    this.playing = false;
    this.speed = 1.0;

    this.onStateChange = null;
  }

  /**
   * Load and decode a .mcpr ArrayBuffer.
   */
  async loadBuffer(arrayBuffer) {
    this.playing = false;
    this.viewer.resetAll();
    this.chunks.clear();
    this.chunkPacketIndex.clear();
    this.renderedChunks.clear();
    this.blockOverrides.clear();
    this.entities.clear();
    this.playerNames.clear();
    this.packets = [];
    this.keyframes = [];
    this.primaryEntityId = null;
    this.currentTimeMs = 0;
    this.cursor = 0;

    const zip = await JSZip.loadAsync(arrayBuffer);
    const metaFile = zip.file('metaData.json');
    const recFile = zip.file('recording.tmcpr');
    if (!recFile) {
      throw new Error('Invalid .mcpr archive: missing recording.tmcpr');
    }

    if (metaFile) {
      this.metaData = JSON.parse(await metaFile.async('string'));
    } else {
      this.metaData = { mcversion: '1.20.4', duration: 0, serverName: 'Replay' };
    }

    this.mcVersion = this.metaData.mcversion || '1.20.4';
    this.mcData = minecraftData(this.mcVersion) || minecraftData('1.20.4');
    this.ChunkClass = prismarineChunk(this.mcData.version.minecraftVersion);

    // Initialize prismarine-viewer for this MC version (maps 1.20.4 -> 1.20.1 atlas/blockStates)
    this.viewer.setVersion(this.mcVersion);
    this.stateIdRemap = this._buildStateIdRemap(this.mcData.version.minecraftVersion, this.viewer.version);

    const recBytes = await recFile.async('uint8array');
    this._decodeTmcprStream(recBytes);
    this._buildKeyframes();

    this.durationMs = Math.max(
      this.metaData.duration || 0,
      this.packets.length > 0 ? this.packets[this.packets.length - 1].timestamp : 0
    );

    // Seek to start (renders initial chunks & spawns at t = 0)
    await this.seek(0);
    return {
      metaData: this.metaData,
      version: this.mcVersion,
      packetCount: this.packets.length,
      durationMs: this.durationMs,
      chunkCount: this.chunks.size
    };
  }

  _buildStateIdRemap(srcVersion, dstVersion) {
    if (!srcVersion || !dstVersion || srcVersion === dstVersion) return null;
    const srcData = this.mcData;
    const dstBlocks = dstVersion === '1.20.1' ? blocks1201 : null;
    if (!srcData || !Array.isArray(dstBlocks)) return null;

    const dstByName = new Map();
    for (const db of dstBlocks) {
      dstByName.set(db.name, db);
    }

    let maxSrcState = 0;
    for (const b of srcData.blocksArray) {
      if (b.maxStateId > maxSrcState) maxSrcState = b.maxStateId;
    }
    const table = new Int32Array(maxSrcState + 1);
    for (const sb of srcData.blocksArray) {
      const db = dstByName.get(sb.name);
      if (!db) continue;
      for (let s = sb.minStateId; s <= sb.maxStateId; s++) {
        const offset = s - sb.minStateId;
        table[s] = db.minStateId + Math.min(offset, db.maxStateId - db.minStateId);
      }
    }
    return table;
  }

  _remapStateId(stateId) {
    if (!this.stateIdRemap || stateId < 0 || stateId >= this.stateIdRemap.length) {
      return stateId;
    }
    return this.stateIdRemap[stateId];
  }

  _chunkToViewerJson(chunk) {
    const raw = chunk.toJson();
    if (!this.stateIdRemap) return raw;
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed.sections)) {
        parsed.sections = parsed.sections.map((secStr) => {
          if (typeof secStr !== 'string') return secStr;
          const sec = JSON.parse(secStr);
          if (sec && typeof sec.data === 'string') {
            const dataObj = JSON.parse(sec.data);
            if (typeof dataObj.value === 'number') {
              dataObj.value = this._remapStateId(dataObj.value);
            }
            if (Array.isArray(dataObj.palette)) {
              dataObj.palette = dataObj.palette.map((id) => this._remapStateId(id));
            }
            sec.data = JSON.stringify(dataObj);
          }
          return JSON.stringify(sec);
        });
      }
      return JSON.stringify(parsed);
    } catch {
      return raw;
    }
  }

  /**
   * Parse ReplayMod recording.tmcpr frame headers [int32BE timestamp][int32BE length][payload]
   * and decode each payload with minecraft-protocol's official PLAY clientbound deserializer.
   */
  _decodeTmcprStream(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const deserializer = createDeserializer({
      state: states.PLAY,
      isServer: false,
      version: this.mcData.version.minecraftVersion,
      compiled: true
    });

    let offset = 0;
    const total = bytes.byteLength;
    while (offset + 8 <= total) {
      const timestamp = view.getInt32(offset, false);
      const length = view.getInt32(offset + 4, false);
      offset += 8;
      if (length <= 0 || offset + length > total) break;

      const slice = Buffer.from(bytes.buffer, bytes.byteOffset + offset, length);
      offset += length;

      try {
        const parsed = deserializer.parsePacketBuffer(slice);
        if (parsed && parsed.data && parsed.data.name) {
          this.packets.push({
            timestamp: Math.max(0, timestamp),
            name: parsed.data.name,
            params: parsed.data.params || {}
          });
        }
      } catch {
        // Ignore unknown/modded/non-visual packets gracefully (standard ReplayMod behavior)
      }
    }
  }

  /**
   * Pre-index chunks and build periodic keyframe snapshots for instant timeline seeking.
   */
  _buildKeyframes() {
    const simEntities = new Map();
    const simBlocks = new Map();
    const simLoadedChunks = new Set();
    let simPrimaryId = null;
    let nextKfTime = 0;

    for (let i = 0; i < this.packets.length; i++) {
      const pkt = this.packets[i];

      if (pkt.timestamp >= nextKfTime) {
        this.keyframes.push({
          timestamp: pkt.timestamp,
          packetIndex: i,
          entities: cloneEntityMap(simEntities),
          blockOverrides: new Map(simBlocks),
          loadedChunks: new Set(simLoadedChunks),
          primaryId: simPrimaryId
        });
        nextKfTime = pkt.timestamp + KEYFRAME_INTERVAL_MS;
      }

      if (pkt.name === 'map_chunk') {
        const key = `${pkt.params.x},${pkt.params.z}`;
        if (!this.chunks.has(key)) {
          try {
            const chunk = new this.ChunkClass();
            chunk.load(pkt.params.chunkData);
            this.chunks.set(key, chunk);
            this.chunkPacketIndex.set(key, i);
          } catch (err) {
            console.warn(`[McprPlayer] Failed to decode map_chunk ${key}:`, err);
          }
        }
        simLoadedChunks.add(key);
      } else if (pkt.name === 'unload_chunk') {
        simLoadedChunks.delete(`${pkt.params.chunkX},${pkt.params.chunkZ}`);
      } else if (pkt.name === 'block_change') {
        const loc = pkt.params.location;
        if (loc) {
          simBlocks.set(`${loc.x},${loc.y},${loc.z}`, pkt.params.type);
        }
      } else if (pkt.name === 'multi_block_change') {
        const cc = pkt.params.chunkCoordinates;
        const recs = pkt.params.records || [];
        if (cc) {
          for (const rec of recs) {
            const stateId = Number(BigInt(rec) >> 12n);
            const packed = Number(BigInt(rec) & 0xfffn);
            const lx = (packed >> 8) & 0xf;
            const lz = (packed >> 4) & 0xf;
            const ly = packed & 0xf;
            const wx = cc.x * 16 + lx;
            const wy = cc.y * 16 + ly;
            const wz = cc.z * 16 + lz;
            simBlocks.set(`${wx},${wy},${wz}`, stateId);
          }
        }
      } else {
        simPrimaryId = this._applyEntityPacketToMap(pkt, simEntities, simPrimaryId, false);
      }
    }
  }

  _entityMetaByTypeId(typeId) {
    const info = this.mcData.entities[typeId];
    if (!info) {
      return { name: 'zombie', width: 0.6, height: 1.8 };
    }
    return {
      name: info.name,
      width: info.width || 0.6,
      height: info.height || 1.8
    };
  }

  _applyEntityPacketToMap(pkt, entityMap, currentPrimaryId, emitToViewer) {
    const p = pkt.params;
    let primaryId = currentPrimaryId;

    switch (pkt.name) {
      case 'player_info': {
        if (Array.isArray(p.data)) {
          for (const entry of p.data) {
            const uuid = entry.UUID || entry.uuid;
            const name = entry.player?.name || entry.name;
            if (uuid && name) {
              this.playerNames.set(String(uuid), name);
            }
          }
        }
        break;
      }

      case 'spawn_entity': {
        const meta = this._entityMetaByTypeId(p.type);
        const isPlayer = meta.name === 'player';
        const yawRad = byteAngleToRad(p.yaw || 0);
        const pitchRad = byteAngleToRad(p.pitch || 0);
        const username = isPlayer
          ? (this.playerNames.get(String(p.objectUUID)) || 'NeuroAgent')
          : undefined;

        const ent = {
          id: p.entityId,
          uuid: p.objectUUID,
          name: meta.name,
          isPlayer,
          username,
          width: meta.width,
          height: meta.height,
          pos: { x: p.x, y: p.y, z: p.z },
          yaw: notchianYawToViewer(yawRad),
          pitch: -pitchRad,
          headYaw: notchianYawToViewer(byteAngleToRad(p.headPitch || p.yaw || 0)),
          equipment: {},
          lastHurtMs: -9999,
          lastSwingMs: -9999
        };
        entityMap.set(p.entityId, ent);
        if (isPlayer && primaryId === null) {
          primaryId = p.entityId;
        }
        if (emitToViewer) {
          this.viewer.updateEntity({
            id: ent.id,
            name: ent.name,
            pos: ent.pos,
            width: ent.width,
            height: ent.height,
            username: ent.username,
            yaw: ent.yaw,
            pitch: ent.pitch
          });
        }
        break;
      }

      case 'rel_entity_move':
      case 'entity_move_look': {
        const ent = entityMap.get(p.entityId);
        if (!ent) break;
        ent.pos.x += (p.dX || 0) / 4096;
        ent.pos.y += (p.dY || 0) / 4096;
        ent.pos.z += (p.dZ || 0) / 4096;
        if (pkt.name === 'entity_move_look') {
          ent.yaw = notchianYawToViewer(byteAngleToRad(p.yaw || 0));
          ent.pitch = -byteAngleToRad(p.pitch || 0);
        }
        if (emitToViewer) {
          this.viewer.updateEntity({
            id: ent.id,
            pos: ent.pos,
            yaw: ent.yaw,
            pitch: ent.pitch
          });
        }
        break;
      }

      case 'entity_look': {
        const ent = entityMap.get(p.entityId);
        if (!ent) break;
        ent.yaw = notchianYawToViewer(byteAngleToRad(p.yaw || 0));
        ent.pitch = -byteAngleToRad(p.pitch || 0);
        if (emitToViewer) {
          this.viewer.updateEntity({
            id: ent.id,
            yaw: ent.yaw,
            pitch: ent.pitch
          });
        }
        break;
      }

      case 'entity_head_rotation': {
        const ent = entityMap.get(p.entityId);
        if (!ent) break;
        ent.headYaw = notchianYawToViewer(byteAngleToRad(p.headYaw || 0));
        ent.yaw = ent.headYaw;
        if (emitToViewer) {
          this.viewer.updateEntity({
            id: ent.id,
            yaw: ent.yaw
          });
        }
        break;
      }

      case 'entity_teleport': {
        const ent = entityMap.get(p.entityId);
        if (!ent) break;
        ent.pos.x = p.x;
        ent.pos.y = p.y;
        ent.pos.z = p.z;
        ent.yaw = notchianYawToViewer(byteAngleToRad(p.yaw || 0));
        ent.pitch = -byteAngleToRad(p.pitch || 0);
        if (emitToViewer) {
          this.viewer.updateEntity({
            id: ent.id,
            pos: ent.pos,
            yaw: ent.yaw,
            pitch: ent.pitch
          });
        }
        break;
      }

      case 'entity_equipment': {
        const ent = entityMap.get(p.entityId);
        if (!ent || !Array.isArray(p.equipments)) break;
        for (const eq of p.equipments) {
          ent.equipment[eq.slot] = eq.item || null;
        }
        break;
      }

      case 'animation': {
        const ent = entityMap.get(p.entityId);
        if (!ent) break;
        if (p.animation === 0 || p.animation === 3) {
          ent.lastSwingMs = pkt.timestamp;
        } else if (p.animation === 1) {
          ent.lastHurtMs = pkt.timestamp;
        }
        break;
      }

      case 'entity_status': {
        const ent = entityMap.get(p.entityId);
        if (!ent) break;
        // Status 2 = hurt animation
        if (p.entityStatus === 2) {
          ent.lastHurtMs = pkt.timestamp;
        }
        break;
      }

      case 'entity_destroy': {
        const ids = p.entityIds || [];
        for (const id of ids) {
          entityMap.delete(id);
          if (emitToViewer) {
            this.viewer.updateEntity({ id, delete: true });
          }
        }
        break;
      }

      case 'position': {
        // Server player teleport (sometimes used for self-player in singleplayer recordings)
        if (primaryId !== null && entityMap.has(primaryId)) {
          const ent = entityMap.get(primaryId);
          ent.pos.x = p.x;
          ent.pos.y = p.y;
          ent.pos.z = p.z;
          ent.yaw = notchianYawToViewer((p.yaw || 0) * (Math.PI / 180));
          ent.pitch = -(p.pitch || 0) * (Math.PI / 180);
          if (emitToViewer) {
            this.viewer.updateEntity({
              id: ent.id,
              pos: ent.pos,
              yaw: ent.yaw,
              pitch: ent.pitch
            });
          }
        }
        break;
      }

      default:
        break;
    }

    return primaryId;
  }

  _applyPacketLive(pkt) {
    const p = pkt.params;
    if (pkt.name === 'map_chunk') {
      const key = `${p.x},${p.z}`;
      if (!this.renderedChunks.has(key) && this.chunks.has(key)) {
        const chunk = this.chunks.get(key);
        this.viewer.addColumn(p.x * 16, p.z * 16, this._chunkToViewerJson(chunk));
        this.renderedChunks.add(key);
      }
      return;
    }

    if (pkt.name === 'unload_chunk') {
      const key = `${p.chunkX},${p.chunkZ}`;
      if (this.renderedChunks.has(key)) {
        this.viewer.removeColumn(p.chunkX * 16, p.chunkZ * 16);
        this.renderedChunks.delete(key);
      }
      return;
    }

    if (pkt.name === 'block_change' && p.location) {
      const { x, y, z } = p.location;
      this.blockOverrides.set(`${x},${y},${z}`, p.type);
      this.viewer.setBlockStateId(new Vec3(x, y, z), this._remapStateId(p.type));
      return;
    }

    if (pkt.name === 'multi_block_change' && p.chunkCoordinates) {
      const cc = p.chunkCoordinates;
      for (const rec of p.records || []) {
        const stateId = Number(BigInt(rec) >> 12n);
        const packed = Number(BigInt(rec) & 0xfffn);
        const wx = cc.x * 16 + ((packed >> 8) & 0xf);
        const wy = cc.y * 16 + (packed & 0xf);
        const wz = cc.z * 16 + ((packed >> 4) & 0xf);
        this.blockOverrides.set(`${wx},${wy},${wz}`, stateId);
        this.viewer.setBlockStateId(new Vec3(wx, wy, wz), this._remapStateId(stateId));
      }
      return;
    }

    this.primaryEntityId = this._applyEntityPacketToMap(pkt, this.entities, this.primaryEntityId, true);
  }

  /**
   * Seek instantaneously to `targetMs` using the nearest preceding keyframe snapshot.
   */
  async seek(targetMs) {
    const clamped = Math.max(0, Math.min(this.durationMs, targetMs));

    // Fast path: seeking forward a small distance without crossing a full reset
    if (clamped >= this.currentTimeMs && clamped - this.currentTimeMs < KEYFRAME_INTERVAL_MS && this.cursor > 0) {
      this._advanceTo(clamped);
      return;
    }

    // Find latest keyframe <= clamped
    let kf = null;
    for (let i = this.keyframes.length - 1; i >= 0; i--) {
      if (this.keyframes[i].timestamp <= clamped) {
        kf = this.keyframes[i];
        break;
      }
    }

    // Restore entities cleanly
    this.viewer.entities.clear();
    this.entities = kf ? cloneEntityMap(kf.entities) : new Map();
    this.primaryEntityId = kf ? kf.primaryId : null;

    // Ensure required chunks are loaded in WorldRenderer (avoid redundant chunk re-meshing when already loaded)
    const desiredChunks = kf ? kf.loadedChunks : new Set();
    // Always load t=0 chunks if seeking to 0 before first keyframe
    for (const key of this.renderedChunks) {
      if (!desiredChunks.has(key)) {
        const [cx, cz] = key.split(',').map(Number);
        this.viewer.removeColumn(cx * 16, cz * 16);
        this.renderedChunks.delete(key);
      }
    }
    for (const key of desiredChunks) {
      if (!this.renderedChunks.has(key) && this.chunks.has(key)) {
        const [cx, cz] = key.split(',').map(Number);
        this.viewer.addColumn(cx * 16, cz * 16, this._chunkToViewerJson(this.chunks.get(key)));
        this.renderedChunks.add(key);
      }
    }

    // Restore block overrides: revert any previous overrides not in kf, then apply kf overrides
    const targetBlocks = kf ? kf.blockOverrides : new Map();
    for (const [bKey] of this.blockOverrides.entries()) {
      if (!targetBlocks.has(bKey)) {
        const [x, y, z] = bKey.split(',').map(Number);
        const cx = Math.floor(x / 16);
        const cz = Math.floor(z / 16);
        const baseChunk = this.chunks.get(`${cx},${cz}`);
        if (baseChunk) {
          const lx = ((x % 16) + 16) % 16;
          const lz = ((z % 16) + 16) % 16;
          const baseStateId = baseChunk.getBlockStateId(new Vec3(lx, y, lz));
          this.viewer.setBlockStateId(new Vec3(x, y, z), this._remapStateId(baseStateId));
        }
      }
    }
    this.blockOverrides = new Map(targetBlocks);
    for (const [bKey, stateId] of this.blockOverrides.entries()) {
      const [x, y, z] = bKey.split(',').map(Number);
      this.viewer.setBlockStateId(new Vec3(x, y, z), this._remapStateId(stateId));
    }

    // Emit restored entities to prismarine-viewer
    for (const ent of this.entities.values()) {
      this.viewer.updateEntity({
        id: ent.id,
        name: ent.name,
        pos: ent.pos,
        width: ent.width,
        height: ent.height,
        username: ent.username,
        yaw: ent.yaw,
        pitch: ent.pitch
      });
    }

    this.cursor = kf ? kf.packetIndex : 0;
    this.currentTimeMs = kf ? kf.timestamp : 0;
    this._advanceTo(clamped);
  }

  _advanceTo(targetMs) {
    while (this.cursor < this.packets.length && this.packets[this.cursor].timestamp <= targetMs) {
      this._applyPacketLive(this.packets[this.cursor]);
      this.cursor++;
    }
    this.currentTimeMs = targetMs;
    if (this.onStateChange) {
      this.onStateChange(this.getSnapshot());
    }
  }

  /**
   * Called each requestAnimationFrame with delta seconds.
   */
  tick(dtSeconds) {
    if (!this.playing || this.durationMs <= 0) return;
    let nextMs = this.currentTimeMs + dtSeconds * 1000 * this.speed;
    if (nextMs >= this.durationMs) {
      nextMs = this.durationMs;
      this.playing = false;
    }
    this._advanceTo(nextMs);
  }

  getPrimaryEntity() {
    if (this.primaryEntityId !== null && this.entities.has(this.primaryEntityId)) {
      return this.entities.get(this.primaryEntityId);
    }
    for (const ent of this.entities.values()) {
      if (ent.isPlayer) return ent;
    }
    const first = this.entities.values().next();
    return first.done ? null : first.value;
  }

  getSnapshot() {
    return {
      currentTimeMs: this.currentTimeMs,
      durationMs: this.durationMs,
      playing: this.playing,
      speed: this.speed,
      tick: Math.floor(this.currentTimeMs / 50),
      entityCount: this.entities.size,
      chunkCount: this.renderedChunks.size,
      primaryEntity: this.getPrimaryEntity(),
      entities: this.entities
    };
  }
}
