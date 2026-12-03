import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  animateEntityBones,
  createAuthenticBotMesh,
  createAuthenticMobMesh,
  initEntityRegistry,
  syncEntityEquipment,
} from './mc_entities.js';

const MC_TEX_BASE = 'https://cdn.jsdelivr.net/gh/InventivetalentDev/minecraft-assets@1.20.4/assets/minecraft/textures/block';

// Semantic ID fallback map (for block_deltas & X-Ray 15x15x15 voxel overlay)
const SEMANTIC_BLOCKS = {
  1:  { name: 'stone',          color: 0x7d8287 },
  2:  { name: 'cobblestone',    color: 0x676b70 },
  3:  { name: 'dirt',           color: 0x865d3d },
  4:  { name: 'grass_block',    color: 0x5ca849 },
  5:  { name: 'sand',           color: 0xd9cb94 },
  6:  { name: 'clay',           color: 0x9ca5b0 },
  7:  { name: 'oak_log',        color: 0x6b4728 },
  8:  { name: 'oak_leaves',     color: 0x3b8c32 },
  9:  { name: 'oak_planks',     color: 0xb88b58 },
  10: { name: 'water',          color: 0x2f6ef5 },
  11: { name: 'lava',           color: 0xf97316 },
  12: { name: 'coal_ore',       color: 0x374151 },
  13: { name: 'iron_ore',       color: 0xd6b89c },
  14: { name: 'gold_ore',       color: 0xfacc15 },
  15: { name: 'diamond_ore',    color: 0x22d3ee },
  16: { name: 'emerald_ore',    color: 0x34d399 },
  17: { name: 'crafting_table', color: 0xa16207 },
  18: { name: 'furnace',        color: 0x52525b },
  19: { name: 'chest',          color: 0xb45309 },
  20: { name: 'torch',          color: 0xfde047 },
  21: { name: 'bedrock',        color: 0x27272a },
  22: { name: 'obsidian',       color: 0x3b0764 },
  23: { name: 'glass',          color: 0xbae6fd },
  24: { name: 'stone_bricks',   color: 0x7a7e84 },
  25: { name: 'ladder',         color: 0x92400e },
  26: { name: 'farmland',       color: 0x5c3a21 },
  27: { name: 'wheat',          color: 0xa3e635 },
  28: { name: 'gold_block',     color: 0xfbbf24 },
  29: { name: 'emerald_block',  color: 0x10b981 },
  30: { name: 'netherrack',     color: 0x991b1b },
  31: { name: 'lever',          color: 0xe879f9 },
};

const SHOWCASE_CATEGORIES = [
  { key: 'combat',   label: 'Combat' },
  { key: 'parkour',  label: 'Parkour & Agility' },
  { key: 'survival', label: 'Open-World Survival' },
];

const OUTCOME_BADGES = {
  victory:  { cls: 'badge-victory',  text: 'Victory' },
  attempt:  { cls: 'badge-attempt',  text: 'Live Run' },
  survival: { cls: 'badge-survival', text: 'Open-World' },
};

const PLANT_BLOCKS = new Set([
  'grass', 'short_grass', 'tall_grass', 'fern', 'large_fern',
  'dandelion', 'poppy', 'blue_orchid', 'allium', 'azure_bluet',
  'red_tulip', 'orange_tulip', 'white_tulip', 'pink_tulip',
  'oxeye_daisy', 'cornflower', 'lily_of_the_valley',
  'sunflower', 'lilac', 'rose_bush', 'peony',
  'sugar_cane', 'kelp', 'kelp_plant', 'seagrass', 'tall_seagrass',
  'dead_bush', 'sweet_berry_bush', 'oak_sapling', 'birch_sapling', 'spruce_sapling',
]);

// DOM refs
const workspace = document.getElementById('workspace');
const canvasHost = document.getElementById('canvasHost');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const playlistContainer = document.getElementById('playlistContainer');
const playlistCount = document.getElementById('playlistCount');
const epTitle = document.getElementById('epTitle');
const epBadge = document.getElementById('epBadge');
const povCrosshair = document.getElementById('povCrosshair');

const btnInspector = document.getElementById('btnInspector');
const btnCloseInspector = document.getElementById('btnCloseInspector');
const tbText = document.getElementById('tbText');

const scrubber = document.getElementById('scrubber');
const scrubberMarkers = document.getElementById('scrubberMarkers');
const tickCounter = document.getElementById('tickCounter');
const btnPlay = document.getElementById('btnPlay');
const btnStepBack = document.getElementById('btnStepBack');
const btnStepFwd = document.getElementById('btnStepFwd');

const chkAim = document.getElementById('chkAim');
const chkVoxels = document.getElementById('chkVoxels');
const chkRadar = document.getElementById('chkRadar');

const hpFill = document.getElementById('hpFill');
const hpVal = document.getElementById('hpVal');
const foodFill = document.getElementById('foodFill');
const foodVal = document.getElementById('foodVal');
const hudHeld = document.getElementById('hudHeld');
const hudPos = document.getElementById('hudPos');

const activeSubgoal = document.getElementById('activeSubgoal');
const activeThoughtText = document.getElementById('activeThoughtText');
const activeToolJson = document.getElementById('activeToolJson');
const thoughtsStream = document.getElementById('thoughtsStream');

const statRew = document.getElementById('statRew');
const statCumRew = document.getElementById('statCumRew');
const statValV = document.getElementById('statValV');
const statGate = document.getElementById('statGate');
const statAimDelta = document.getElementById('statAimDelta');
const statMoveVec = document.getElementById('statMoveVec');
const statTopTool = document.getElementById('statTopTool');
const actionPills = Array.from(document.querySelectorAll('#actionPills .pill'));

// Three.js scene — real daytime Minecraft sky & lighting
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x78a7ff);
scene.fog = new THREE.Fog(0xa6c8ff, 34, 84);

const camera = new THREE.PerspectiveCamera(68, 1, 0.1, 220);
camera.position.set(12, 10, -10);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
canvasHost.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(0, 1.5, 0);

// Warm Minecraft daytime sunlight + sky/ground bounce
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x5c7c48, 0.92);
scene.add(hemiLight);
const sun = new THREE.DirectionalLight(0xfff7e6, 1.15);
sun.position.set(32, 48, 22);
scene.add(sun);

// Blocky white Minecraft clouds drifting overhead
const cloudGroup = new THREE.Group();
const cloudMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.78 });
const cloudLayout = [
  [-24, 24, -18, 10, 1.2, 6],
  [12, 26, -22, 14, 1.2, 7],
  [-8, 25, 16, 12, 1.2, 5],
  [26, 24, 14, 11, 1.2, 6],
  [-30, 27, 4, 9, 1.2, 8],
];
for (const [cx, cy, cz, cw, ch, cd] of cloudLayout) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(cw, ch, cd), cloudMat);
  m.position.set(cx, cy, cz);
  cloudGroup.add(m);
}
scene.add(cloudGroup);

// Scene layers
const worldGroup = new THREE.Group();
const entityGroup = new THREE.Group();
const xrayGroup = new THREE.Group();
scene.add(worldGroup, entityGroup, xrayGroup);

// Shared geometries
const unitBoxGeo = new THREE.BoxGeometry(1, 1, 1);
const voxelBoxGeo = new THREE.BoxGeometry(0.92, 0.92, 0.92);

// Crossed-quad geometry for Minecraft grass/flowers
function createCrossGeo() {
  const g1 = new THREE.PlaneGeometry(0.88, 0.88);
  g1.rotateY(Math.PI / 4);
  const g2 = new THREE.PlaneGeometry(0.88, 0.88);
  g2.rotateY(-Math.PI / 4);
  const pos1 = g1.attributes.position.array;
  const pos2 = g2.attributes.position.array;
  const uv1 = g1.attributes.uv.array;
  const uv2 = g2.attributes.uv.array;
  const n1 = g1.attributes.normal.array;
  const n2 = g2.attributes.normal.array;
  const idx1 = Array.from(g1.index.array);
  const idx2 = Array.from(g2.index.array).map((v) => v + 4);

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.Float32BufferAttribute([...pos1, ...pos2], 3));
  merged.setAttribute('normal', new THREE.Float32BufferAttribute([...n1, ...n2], 3));
  merged.setAttribute('uv', new THREE.Float32BufferAttribute([...uv1, ...uv2], 2));
  merged.setIndex([...idx1, ...idx2]);
  return merged;
}
const crossPlantGeo = createCrossGeo();

const voxelXrayMat = new THREE.MeshBasicMaterial({
  transparent: true,
  opacity: 0.28,
  depthWrite: false,
});

// ============================================================
// Real Minecraft 1.20.4 16x16 Pixel-Art Texture Cache
// ============================================================
const texCache = new Map();
const matCache = new Map();

function makeFallbackPixelTexture(hexColor) {
  const c = document.createElement('canvas');
  c.width = 16; c.height = 16;
  const ctx = c.getContext('2d');
  const base = new THREE.Color(hexColor);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const jitter = ((x * 37 + y * 17) % 7 - 3) * 0.018;
      const r = Math.max(0, Math.min(255, Math.round((base.r + jitter) * 255)));
      const g = Math.max(0, Math.min(255, Math.round((base.g + jitter) * 255)));
      const b = Math.max(0, Math.min(255, Math.round((base.b + jitter) * 255)));
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(x, y, 1, 1);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function loadMcTexture(texName, fallbackHex = 0x7d8287, cropTop16 = false) {
  const key = `${texName}|${cropTop16 ? '16' : 'full'}`;
  if (texCache.has(key)) return texCache.get(key);

  const tex = makeFallbackPixelTexture(fallbackHex);
  texCache.set(key, tex);

  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    const c = document.createElement('canvas');
    c.width = 16;
    c.height = 16;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    const srcH = cropTop16 ? Math.min(16, img.height) : img.height;
    ctx.drawImage(img, 0, 0, img.width, srcH, 0, 0, 16, 16);
    tex.image = c;
    tex.needsUpdate = true;
  };
  img.src = `${MC_TEX_BASE}/${texName}.png`;
  return tex;
}

function makeGrassSideTexture() {
  const key = '__grass_side_composited__';
  if (texCache.has(key)) return texCache.get(key);
  const tex = makeFallbackPixelTexture(0x6d8e46);
  texCache.set(key, tex);

  const sideImg = new Image();
  const ovImg = new Image();
  sideImg.crossOrigin = 'anonymous';
  ovImg.crossOrigin = 'anonymous';
  let loaded = 0;
  const finish = () => {
    if (++loaded < 2) return;
    const c = document.createElement('canvas');
    c.width = 16; c.height = 16;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(sideImg, 0, 0, 16, 16);

    // Tint the greyscale grass overlay green and draw over the dirt side
    const ov = document.createElement('canvas');
    ov.width = 16; ov.height = 16;
    const octx = ov.getContext('2d');
    octx.drawImage(ovImg, 0, 0, 16, 16);
    octx.globalCompositeOperation = 'multiply';
    octx.fillStyle = '#7cbd6b';
    octx.fillRect(0, 0, 16, 16);
    octx.globalCompositeOperation = 'destination-in';
    octx.drawImage(ovImg, 0, 0, 16, 16);

    ctx.drawImage(ov, 0, 0);
    tex.image = c;
    tex.needsUpdate = true;
  };
  sideImg.onload = finish;
  ovImg.onload = finish;
  sideImg.src = `${MC_TEX_BASE}/grass_block_side.png`;
  ovImg.src = `${MC_TEX_BASE}/grass_block_side_overlay.png`;
  return tex;
}

function resolveSimpleTexName(blockName) {
  if (blockName === 'grass' || blockName === 'short_grass') return 'short_grass';
  if (blockName === 'tall_grass') return 'tall_grass_top';
  if (blockName === 'large_fern') return 'large_fern_top';
  if (blockName === 'lilac') return 'lilac_top';
  if (blockName === 'peony') return 'peony_top';
  if (blockName === 'rose_bush') return 'rose_bush_top';
  if (blockName === 'sunflower') return 'sunflower_front';
  if (blockName === 'seagrass' || blockName === 'tall_seagrass') return 'seagrass';
  if (blockName === 'kelp' || blockName === 'kelp_plant') return 'kelp';
  if (blockName === 'snow' || blockName === 'snow_block') return 'snow';
  if (blockName === 'dirt_path') return 'dirt_path_top';
  if (blockName === 'sandstone') return 'sandstone';
  if (blockName === 'farmland') return 'farmland_moist';
  if (blockName === 'wall_torch') return 'torch';
  if (blockName === 'flowing_water') return 'water_still';
  if (blockName === 'flowing_lava') return 'lava_still';
  return blockName;
}

function getBlockMaterial(blockName) {
  if (matCache.has(blockName)) return matCache.get(blockName);

  const mkMat = (tex, opts = {}) =>
    new THREE.MeshLambertMaterial({ map: tex, ...opts });

  let mat;
  if (blockName === 'grass_block') {
    const side = mkMat(makeGrassSideTexture());
    const top = mkMat(loadMcTexture('grass_block_top', 0x6cb854), { color: 0x7cbd6b });
    const bot = mkMat(loadMcTexture('dirt', 0x865d3d));
    mat = [side, side, top, bot, side, side];
  } else if (blockName.endsWith('_log') || blockName.endsWith('_stem')) {
    const side = mkMat(loadMcTexture(blockName, 0x6b4728));
    const top = mkMat(loadMcTexture(`${blockName}_top`, 0x9c7b50));
    mat = [side, side, top, top, side, side];
  } else if (blockName.includes('leaves')) {
    const tint = blockName.includes('birch') ? 0x6ba854 : blockName.includes('spruce') ? 0x4b7f48 : 0x59a944;
    mat = mkMat(loadMcTexture(blockName, tint), { color: tint, alphaTest: 0.35, side: THREE.DoubleSide });
  } else if (blockName === 'water' || blockName === 'flowing_water') {
    mat = new THREE.MeshLambertMaterial({
      map: loadMcTexture('water_still', 0x2f6ef5, true),
      color: 0x3b82f6,
      transparent: true,
      opacity: 0.72,
    });
  } else if (blockName === 'lava' || blockName === 'flowing_lava') {
    mat = new THREE.MeshBasicMaterial({
      map: loadMcTexture('lava_still', 0xf97316, true),
    });
  } else if (blockName === 'crafting_table') {
    const top = mkMat(loadMcTexture('crafting_table_top', 0xa16207));
    const front = mkMat(loadMcTexture('crafting_table_front', 0x8a5206));
    const side = mkMat(loadMcTexture('crafting_table_side', 0x8a5206));
    const bot = mkMat(loadMcTexture('oak_planks', 0xb88b58));
    mat = [side, side, top, bot, front, side];
  } else if (blockName === 'furnace' || blockName === 'blast_furnace' || blockName === 'smoker') {
    const top = mkMat(loadMcTexture('furnace_top', 0x6b7280));
    const front = mkMat(loadMcTexture('furnace_front', 0x4b5563));
    const side = mkMat(loadMcTexture('furnace_side', 0x6b7280));
    mat = [side, side, top, top, front, side];
  } else if (blockName === 'glass') {
    mat = mkMat(loadMcTexture('glass', 0xdbeafe), { transparent: true, opacity: 0.45 });
  } else if (PLANT_BLOCKS.has(blockName)) {
    const isGrassTint = blockName.includes('grass') || blockName.includes('fern') || blockName.includes('sugar_cane') || blockName.includes('kelp');
    const tName = resolveSimpleTexName(blockName);
    mat = new THREE.MeshLambertMaterial({
      map: loadMcTexture(tName, isGrassTint ? 0x5ca849 : 0xeab308, blockName.includes('kelp') || blockName.includes('seagrass')),
      color: isGrassTint ? 0x72b857 : 0xffffff,
      alphaTest: 0.4,
      side: THREE.DoubleSide,
    });
  } else {
    const tName = resolveSimpleTexName(blockName);
    const fallback = blockName.includes('stone') ? 0x7a7e84
      : blockName.includes('dirt') ? 0x865d3d
      : blockName.includes('sand') ? 0xd9cb94
      : blockName.includes('emerald') ? 0x10b981
      : blockName.includes('gold') ? 0xfbbf24
      : blockName.includes('planks') ? 0xb88b58
      : 0x7d8287;
    mat = mkMat(loadMcTexture(tName, fallback));
  }

  matCache.set(blockName, mat);
  return mat;
}

// ============================================================
// Authentic Minecraft 1.20.4 UV-Mapped Entities (PrismarineJS 95-mob registry)
// ============================================================
let botMesh = new THREE.Group();
entityGroup.add(botMesh);

// X-Ray overlays (OFF by default for clean showcase)
const aimArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 5.0, 0x38bdf8, 0.6, 0.35);
aimArrow.visible = false;
xrayGroup.add(aimArrow);

const radarLinesGroup = new THREE.Group();
xrayGroup.add(radarLinesGroup);

let worldMeshes = [];
let worldMeshBuilt = false;
let lastDeltaSig = '';
let voxelXrayMesh = null;
const mobMeshes = new Map();

// Playback state
let manifestData = null;
let currentReplay = null;
let flatTicks = [];
let botHurtTicks = [];    // 10-tick vanilla Minecraft hurt flash countdown per tick
let mobHurtMap = new Map(); // entityId -> Uint8Array(flatTicks.length)
let lastRenderedChunkIdx = -1;
let playhead = 0.0;
let isPlaying = true;
let playbackSpeed = 1.0;
let camMode = 'free';
let policyFilter = 'deterministic';
let inspectorOpen = false;
let activeThoughtIndex = -1;
let lastAnimTime = performance.now();

function resize() {
  const w = canvasHost.clientWidth || 1;
  const h = canvasHost.clientHeight || 1;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener('resize', resize);
resize();

async function fetchGzipJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  const buf = await res.arrayBuffer();
  const bytes = new Uint8Array(buf);
  const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (isGzip) {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([buf]).stream().pipeThrough(ds);
    const text = await new Response(stream).text();
    return JSON.parse(text);
  }
  const text = new TextDecoder('utf-8').decode(bytes);
  return JSON.parse(text);
}

function yawPitchToDir(yRotDeg, xRotDeg) {
  const yaw = (yRotDeg * Math.PI) / 180;
  const pitch = (xRotDeg * Math.PI) / 180;
  return new THREE.Vector3(
    -Math.sin(yaw) * Math.cos(pitch),
    -Math.sin(pitch),
    Math.cos(yaw) * Math.cos(pitch)
  ).normalize();
}

function clearWorldMeshes() {
  for (const m of worldMeshes) {
    worldGroup.remove(m);
    m.dispose();
  }
  worldMeshes = [];
}

function getWorldMapAtChunk(targetChunkIdx) {
  const map = new Map();
  const palette = currentReplay.block_palette;

  // v2 replays include wide surface-culled real Minecraft blocks
  if (Array.isArray(currentReplay.world_blocks) && currentReplay.world_blocks.length > 0 && Array.isArray(palette)) {
    for (const [x, y, z, pid] of currentReplay.world_blocks) {
      const bname = palette[pid];
      if (bname && bname !== 'air') map.set(`${x},${y},${z}`, bname);
    }
  } else {
    // v1 fallback
    for (const [x, y, z, bid] of currentReplay.initial_blocks || []) {
      const info = SEMANTIC_BLOCKS[bid];
      if (info) map.set(`${x},${y},${z}`, info.name);
    }
  }

  for (let ci = 0; ci <= targetChunkIdx && ci < currentReplay.chunks.length; ci++) {
    const deltas = currentReplay.chunks[ci].block_deltas || [];
    for (const [x, y, z, bid] of deltas) {
      const k = `${x},${y},${z}`;
      if (bid === 0) map.delete(k);
      else if (SEMANTIC_BLOCKS[bid]) map.set(k, SEMANTIC_BLOCKS[bid].name);
    }
  }
  return map;
}

function rebuildWorldMeshes(blockMap) {
  clearWorldMeshes();
  const byType = new Map();
  for (const [key, bname] of blockMap.entries()) {
    if (!bname || bname === 'air') continue;
    let list = byType.get(bname);
    if (!list) {
      list = [];
      byType.set(bname, list);
    }
    list.push(key);
  }

  const dummy = new THREE.Object3D();
  for (const [bname, keys] of byType.entries()) {
    const isPlant = PLANT_BLOCKS.has(bname);
    const geo = isPlant ? crossPlantGeo : unitBoxGeo;
    const mat = getBlockMaterial(bname);
    const mesh = new THREE.InstancedMesh(geo, mat, keys.length);
    for (let i = 0; i < keys.length; i++) {
      const [x, y, z] = keys[i].split(',').map(Number);
      dummy.position.set(x + 0.5, y + (isPlant ? 0.44 : 0.5), z + 0.5);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    worldGroup.add(mesh);
    worldMeshes.push(mesh);
  }
}

function rebuildVoxelXray(chunk, botPos) {
  if (voxelXrayMesh) {
    xrayGroup.remove(voxelXrayMesh);
    voxelXrayMesh.dispose();
    voxelXrayMesh = null;
  }
  if (!inspectorOpen || !chkVoxels.checked || !chunk || !chunk.voxels_rle) return;

  const bx = Math.floor(botPos[0]);
  const by = Math.floor(botPos[1]);
  const bz = Math.floor(botPos[2]);

  const nonAir = [];
  let flatIdx = 0;
  for (const [bid, cnt] of chunk.voxels_rle) {
    if (bid > 0 && SEMANTIC_BLOCKS[bid]) {
      for (let k = 0; k < cnt; k++) {
        const idx = flatIdx + k;
        const dx = Math.floor(idx / 225) - 7;
        const rem = idx % 225;
        const dy = Math.floor(rem / 15) - 3;
        const dz = (rem % 15) - 7;
        nonAir.push([bx + dx, by + dy, bz + dz, bid]);
      }
    }
    flatIdx += cnt;
  }
  if (!nonAir.length) return;

  const mesh = new THREE.InstancedMesh(voxelBoxGeo, voxelXrayMat, nonAir.length);
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  for (let i = 0; i < nonAir.length; i++) {
    const [x, y, z, bid] = nonAir[i];
    dummy.position.set(x + 0.5, y + 0.5, z + 0.5);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
    color.setHex(SEMANTIC_BLOCKS[bid].color);
    mesh.setColorAt(i, color);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  voxelXrayMesh = mesh;
  xrayGroup.add(mesh);
}

function updateRadarOverlay(botEyePos, entities) {
  while (radarLinesGroup.children.length > 0) {
    const ch = radarLinesGroup.children.pop();
    if (ch.geometry) ch.geometry.dispose();
  }
  if (!inspectorOpen || !chkRadar.checked) return;

  const lineMat = new THREE.LineBasicMaterial({ color: 0xa855f7, transparent: true, opacity: 0.85 });
  for (const e of entities) {
    const ex = e[2], ey = e[3] + 0.9, ez = e[4];
    const geo = new THREE.BufferGeometry().setFromPoints([botEyePos, new THREE.Vector3(ex, ey, ez)]);
    radarLinesGroup.add(new THREE.Line(geo, lineMat));
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function renderThoughtsList(replay) {
  thoughtsStream.innerHTML = '';
  const logs = replay.thoughts_log || [];
  if (!logs.length) {
    thoughtsStream.innerHTML = '<div class="empty-state">No thoughts recorded.</div>';
    return;
  }
  logs.forEach((entry, idx) => {
    const el = document.createElement('div');
    el.className = `thought-item ${entry.source === 'system1' ? 'sys1' : 'sys2'}`;
    const tcName = entry.toolCall ? entry.toolCall.name : '';
    el.innerHTML = `
      <div class="ti-head">
        <span>${entry.source === 'system1' ? 'SYS-1' : 'SYS-2'}${tcName ? ' · ' + tcName : ''}</span>
        <span>${(entry.tick / 20).toFixed(1)}s</span>
      </div>
      <div class="ti-text">${escapeHtml(entry.thought || entry.subgoal || '')}</div>
      ${entry.result ? `<div class="ti-res">→ ${escapeHtml(entry.result)}</div>` : ''}
    `;
    el.addEventListener('click', () => {
      playhead = Math.min(flatTicks.length - 1, Math.max(0, entry.tick));
      applyFrame(playhead);
    });
    thoughtsStream.appendChild(el);
  });
}

function updateActiveThought(tick) {
  const logs = currentReplay?.thoughts_log || [];
  if (!logs.length) return;
  let idx = 0;
  for (let i = 0; i < logs.length; i++) {
    if (logs[i].tick <= tick) idx = i;
    else break;
  }
  if (idx === activeThoughtIndex) return;
  activeThoughtIndex = idx;
  const entry = logs[idx];

  const rawThought = entry.thought || entry.subgoal || currentReplay.prompt || '—';
  const isGlitchy = rawThought.includes('PropertyParams') || rawThought.trim().startsWith('{');
  tbText.textContent = (isGlitchy ? (entry.subgoal || currentReplay.prompt || 'Exploring environment...') : rawThought).slice(0, 160);

  activeSubgoal.textContent = entry.subgoal || currentReplay.prompt || '—';
  activeThoughtText.textContent = entry.thought || '—';
  if (entry.toolCall) {
    activeToolJson.textContent = JSON.stringify(entry.toolCall, null, 2);
    activeToolJson.classList.remove('hidden');
  } else {
    activeToolJson.classList.add('hidden');
  }

  const items = thoughtsStream.querySelectorAll('.thought-item');
  items.forEach((el, i) => el.classList.toggle('current', i === idx));
  if (inspectorOpen && items[idx]) items[idx].scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function renderScrubberMarkers(replay) {
  scrubberMarkers.innerHTML = '';
  const total = Math.max(1, flatTicks.length - 1);
  for (const th of replay.thoughts_log || []) {
    if (th.source !== 'system2') continue;
    const dot = document.createElement('span');
    dot.className = 'scrubber-dot dot-thought';
    dot.style.left = `${Math.min(100, (th.tick / total) * 100)}%`;
    scrubberMarkers.appendChild(dot);
  }
}

function applyFrame(tFloat) {
  if (!currentReplay || !flatTicks.length) return;
  const maxIdx = flatTicks.length - 1;
  const clamped = Math.max(0, Math.min(maxIdx, tFloat));
  const i0 = Math.floor(clamped);
  const i1 = Math.min(maxIdx, i0 + 1);
  const alpha = clamped - i0;

  const f0 = flatTicks[i0];
  const f1 = flatTicks[i1];
  const b0 = f0.b;
  const b1 = f1.b;

  const bx = b0[0] + (b1[0] - b0[0]) * alpha;
  const by = b0[1] + (b1[1] - b0[1]) * alpha;
  const bz = b0[2] + (b1[2] - b0[2]) * alpha;

  const dyaw = ((b1[3] - b0[3] + 540) % 360) - 180;
  const yawDeg = b0[3] + dyaw * alpha;
  const pitchDeg = b0[4] + (b1[4] - b0[4]) * alpha;
  const hp = b0[5];
  const food = b0[6];
  const flags = b0[7] || 0;
  const held = b0[8] || 'empty';

  const sneaking = (flags & 1) !== 0;
  const attacking = (flags & 4) !== 0;
  const blocking = (flags & 8) !== 0 || (flags & 64) !== 0;
  const speedSq = (b1[0] - b0[0]) ** 2 + (b1[2] - b0[2]) ** 2;

  botMesh.position.set(bx, by, bz);
  botMesh.rotation.y = (-yawDeg * Math.PI) / 180;
  const botHurt = (botHurtTicks[i0] || 0) > 0;
  botMesh.rotation.z = botHurt ? 0.14 : 0;
  if (botMesh.userData.bodyMat) {
    botMesh.userData.bodyMat.emissive.setHex(botHurt ? 0xdc2626 : 0x000000);
    botMesh.userData.bodyMat.emissiveIntensity = botHurt ? 0.65 : 0.0;
  }
  const botEq = Array.isArray(b0[9]) ? b0[9] : null;
  syncEntityEquipment(botMesh, {
    mainhand: held,
    offhand: botEq ? botEq[0] : '',
    head: botEq ? botEq[1] : '',
    chest: botEq ? botEq[2] : '',
    legs: botEq ? botEq[3] : '',
    feet: botEq ? botEq[4] : '',
  });
  animateEntityBones(botMesh, clamped, speedSq > 0.0005, { attacking, pitchDeg, sneaking, blocking });
  botMesh.visible = camMode !== 'pov';

  // Sync mobs
  const seenIds = new Set();
  const entMap1 = new Map((f1.e || []).map((r) => [r[0], r]));
  for (const e0 of f0.e || []) {
    const id = e0[0];
    seenIds.add(id);
    let m = mobMeshes.get(id);
    if (!m) {
      m = createAuthenticMobMesh(String(e0[1]), currentReplay.arena_type || '');
      mobMeshes.set(id, m);
      entityGroup.add(m);
    }
    const e1 = entMap1.get(id) || e0;
    const ex = e0[2] + (e1[2] - e0[2]) * alpha;
    const ey = e0[3] + (e1[3] - e0[3]) * alpha;
    const ez = e0[4] + (e1[4] - e0[4]) * alpha;
    m.position.set(ex, ey, ez);
    m.rotation.y = (-e0[5] * Math.PI) / 180;
    const mobEq = Array.isArray(e0[9]) ? e0[9] : null;
    if (mobEq) {
      syncEntityEquipment(m, {
        mainhand: mobEq[0],
        offhand: mobEq[1],
        head: mobEq[2],
        chest: mobEq[3],
        legs: mobEq[4],
        feet: mobEq[5],
      });
    }
    const mSpdSq = (e1[2] - e0[2]) ** 2 + (e1[4] - e0[4]) ** 2;
    animateEntityBones(m, clamped + id * 1.7, mSpdSq > 0.0003);

    // Vanilla Minecraft 10-tick (0.5s) red damage flash + slight hit tilt
    const hurtArr = mobHurtMap.get(id);
    const isMobHurt = hurtArr ? hurtArr[i0] > 0 : false;
    m.rotation.z = isMobHurt ? 0.16 : 0;
    if (m.userData.bodyMat && m.userData.bodyMat.emissive) {
      if (isMobHurt) {
        m.userData.bodyMat.emissive.setHex(0xdc2626);
        m.userData.bodyMat.emissiveIntensity = 0.68;
      } else if (m.userData.isCreeper) {
        const fuse = Number(e0[8] || 0);
        const s = 1.0 + fuse * 0.25;
        m.scale.set(s, s, s);
        const flash = fuse > 0.15 && Math.floor(clamped * 2) % 2 === 0;
        m.userData.bodyMat.emissive.setHex(flash ? 0xffffff : 0x000000);
        m.userData.bodyMat.emissiveIntensity = flash ? 0.85 : 0.0;
      } else {
        m.userData.bodyMat.emissive.setHex(0x000000);
        m.userData.bodyMat.emissiveIntensity = 0.0;
      }
    }
  }
  for (const [id, m] of mobMeshes.entries()) {
    if (!seenIds.has(id)) {
      entityGroup.remove(m);
      mobMeshes.delete(id);
    }
  }

  // World block updates on chunk boundary (only rebuild large meshes if deltas changed)
  const chunkIdx = f0.chunkIdx;
  const chunk = currentReplay.chunks[chunkIdx];
  if (chunkIdx !== lastRenderedChunkIdx) {
    lastRenderedChunkIdx = chunkIdx;
    let deltaCount = 0;
    for (let ci = 0; ci <= chunkIdx && ci < currentReplay.chunks.length; ci++) {
      deltaCount += (currentReplay.chunks[ci].block_deltas || []).length;
    }
    const sig = `${currentReplay.id}:${deltaCount}`;
    if (!worldMeshBuilt || sig !== lastDeltaSig) {
      worldMeshBuilt = true;
      lastDeltaSig = sig;
      rebuildWorldMeshes(getWorldMapAtChunk(chunkIdx));
    }
    rebuildVoxelXray(chunk, [bx, by, bz]);
  }

  // X-Ray overlays (only when Neural Inspector is open & checked)
  const eyeHeight = sneaking ? 1.35 : 1.62;
  const eyePos = new THREE.Vector3(bx, by + eyeHeight, bz);
  const lookDir = yawPitchToDir(yawDeg, pitchDeg);
  aimArrow.visible = inspectorOpen && chkAim.checked && camMode !== 'pov';
  aimArrow.position.copy(eyePos);
  aimArrow.setDirection(lookDir);
  updateRadarOverlay(eyePos, f0.e || []);

  // Camera
  if (camMode === 'pov') {
    camera.position.copy(eyePos);
    camera.lookAt(eyePos.clone().add(lookDir));
  } else if (camMode === 'follow') {
    const back = lookDir.clone().setY(0).normalize().multiplyScalar(-6.0);
    const desired = new THREE.Vector3(bx + back.x, by + 3.8, bz + back.z);
    camera.position.lerp(desired, 0.14);
    controls.target.lerp(new THREE.Vector3(bx, by + 1.2, bz), 0.2);
  }

  // HUD
  hpFill.style.width = `${Math.max(0, Math.min(100, (hp / 20) * 100))}%`;
  hpVal.textContent = Number(hp).toFixed(0);
  foodFill.style.width = `${Math.max(0, Math.min(100, (food / 20) * 100))}%`;
  foodVal.textContent = String(food);
  hudHeld.textContent = `Held: ${held.replace(/_/g, ' ')}`;
  hudPos.textContent = `${bx.toFixed(1)}, ${by.toFixed(1)}, ${bz.toFixed(1)}`;

  scrubber.value = String(i0);
  tickCounter.textContent = `${(i0 / 20).toFixed(1)}s / ${(maxIdx / 20).toFixed(1)}s`;

  // Motor telemetry (Neural Inspector)
  if (chunk) {
    statRew.textContent = (chunk.reward >= 0 ? '+' : '') + chunk.reward.toFixed(3);
    statRew.style.color = chunk.reward > 0.01 ? '#4ade80' : chunk.reward < -0.01 ? '#f87171' : '#f1f5f9';
    statCumRew.textContent = (chunk.cum_reward >= 0 ? '+' : '') + chunk.cum_reward.toFixed(2);
    statValV.textContent = (chunk.value_v >= 0 ? '+' : '') + chunk.value_v.toFixed(3);
    statGate.textContent = `${Math.round((chunk.tool_gate_prob || 0) * 100)}%`;
    statTopTool.textContent = chunk.top_tool || 'none';

    const actRow = (chunk.actions && chunk.actions[f0.localTick]) || [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    statAimDelta.textContent = `${Number(actRow[0]).toFixed(1)}° / ${Number(actRow[1]).toFixed(1)}°`;
    statMoveVec.textContent = `${Number(actRow[2]).toFixed(2)}, ${Number(actRow[3]).toFixed(2)}`;
    const actFlags = {
      jump:   actRow[4] >= 0.5,
      sprint: actRow[5] >= 0.5 || (flags & 2) !== 0,
      sneak:  actRow[6] >= 0.5 || sneaking,
      attack: actRow[7] >= 0.5 || attacking,
      use:    actRow[8] >= 0.5 || (flags & 8) !== 0,
      dig:    (actRow[10] || 0) >= 0.5 || (flags & 16) !== 0,
    };
    actionPills.forEach((p) => p.classList.toggle('on', Boolean(actFlags[p.dataset.act])));
  }

  updateActiveThought(i0);
}

async function loadReplay(entry) {
  loadingOverlay.classList.remove('hidden');
  loadingText.textContent = `Loading ${entry.title}...`;

  document.querySelectorAll('.replay-card').forEach((c) => {
    c.classList.toggle('active', c.dataset.id === entry.id);
  });

  try {
    const data = await fetchGzipJson(entry.file);
    currentReplay = data;
    flatTicks = [];
    for (let ci = 0; ci < (data.chunks || []).length; ci++) {
      const ch = data.chunks[ci];
      const tks = ch.ticks || [];
      for (let lt = 0; lt < tks.length; lt++) {
        flatTicks.push({ chunkIdx: ci, localTick: lt, b: tks[lt].b, e: tks[lt].e || [] });
      }
    }

    // Precompute vanilla 10-tick (0.5s) hurtTime red flash timelines from per-tick HP drops
    const totalT = flatTicks.length;
    botHurtTicks = new Uint8Array(totalT);
    mobHurtMap = new Map();
    let prevBotHp = totalT > 0 ? Number(flatTicks[0].b[5]) : 20;
    const prevMobHp = new Map();
    for (let ti = 0; ti < totalT; ti++) {
      const curBotHp = Number(flatTicks[ti].b[5]);
      if (curBotHp < prevBotHp - 0.05) {
        for (let k = 0; k < 10 && ti + k < totalT; k++) botHurtTicks[ti + k] = 10 - k;
      }
      prevBotHp = curBotHp;

      for (const e of flatTicks[ti].e || []) {
        const id = e[0];
        const hp = Number(e[6] || 0);
        const prev = prevMobHp.get(id);
        if (prev !== undefined && hp < prev - 0.05) {
          let arr = mobHurtMap.get(id);
          if (!arr) {
            arr = new Uint8Array(totalT);
            mobHurtMap.set(id, arr);
          }
          for (let k = 0; k < 10 && ti + k < totalT; k++) arr[ti + k] = 10 - k;
        }
        prevMobHp.set(id, hp);
      }
    }

    for (const m of mobMeshes.values()) entityGroup.remove(m);
    mobMeshes.clear();

    lastRenderedChunkIdx = -1;
    worldMeshBuilt = false;
    lastDeltaSig = '';
    activeThoughtIndex = -1;
    playhead = 0;
    scrubber.max = String(Math.max(0, flatTicks.length - 1));
    scrubber.value = '0';

    epTitle.textContent = data.title || entry.title;
    const ob = OUTCOME_BADGES[data.outcome || entry.outcome] || { cls: 'badge-neutral', text: data.passed ? 'Victory' : 'Live Run' };
    epBadge.className = `badge ${ob.cls}`;
    epBadge.textContent = ob.text;

    renderThoughtsList(data);
    renderScrubberMarkers(data);

    if (flatTicks.length > 0 && camMode === 'free') {
      const b0 = flatTicks[0].b;
      controls.target.set(b0[0], b0[1] + 1.4, b0[2] + 2.5);
      camera.position.set(b0[0] + 10, b0[1] + 8, b0[2] - 9);
      controls.update();
    }

    applyFrame(0);
    isPlaying = true;
    btnPlay.textContent = '⏸';
  } catch (err) {
    console.error(err);
    epTitle.textContent = `Error loading scenario: ${err.message}`;
  } finally {
    loadingOverlay.classList.add('hidden');
  }
}

function getFilteredReplays(manifest) {
  const all = manifest?.replays || [];
  const hasDet = all.some((r) => (r.policy_mode || 'stochastic') === 'deterministic');
  if (!hasDet) return all;
  return all.filter((r) => {
    // Open-world survival clips appear in both views so the sidebar is always complete
    if (r.category === 'survival') return true;
    return (r.policy_mode || 'stochastic') === policyFilter;
  });
}

function renderPlaylist(manifest) {
  const replays = getFilteredReplays(manifest);
  playlistCount.textContent = `${replays.length} clips`;
  playlistContainer.innerHTML = '';

  if (!replays.length) {
    playlistContainer.innerHTML = '<div class="empty-state">No scenarios found.</div>';
    return;
  }

  for (const cat of SHOWCASE_CATEGORIES) {
    const items = replays.filter((r) => r.category === cat.key);
    if (!items.length) continue;

    const heading = document.createElement('div');
    heading.className = 'cat-heading';
    heading.innerHTML = `<span>${cat.label}</span><span>${items.length}</span>`;
    playlistContainer.appendChild(heading);

    for (const item of items) {
      const ob = OUTCOME_BADGES[item.outcome] || { cls: 'badge-neutral', text: item.passed ? 'Victory' : 'Live Run' };
      const card = document.createElement('div');
      card.className = 'replay-card';
      card.dataset.id = item.id;
      card.innerHTML = `
        <div class="rc-top">
          <span class="rc-title">${escapeHtml(item.title)}</span>
          <span class="badge ${ob.cls}">${ob.text}</span>
        </div>
        <div class="rc-summary">${escapeHtml(item.summary || '')}</div>
      `;
      card.addEventListener('click', () => loadReplay(item));
      playlistContainer.appendChild(card);
    }
  }
}

// Neural Inspector Drawer toggle
function setInspectorOpen(open) {
  inspectorOpen = open;
  workspace.classList.toggle('inspector-open', open);
  btnInspector.classList.toggle('active', open);
  btnInspector.setAttribute('aria-expanded', String(open));
  lastRenderedChunkIdx = -1;
  setTimeout(resize, 200);
  applyFrame(playhead);
}
btnInspector.addEventListener('click', () => setInspectorOpen(!inspectorOpen));
btnCloseInspector.addEventListener('click', () => setInspectorOpen(false));

// Playback controls
btnPlay.addEventListener('click', () => {
  isPlaying = !isPlaying;
  btnPlay.textContent = isPlaying ? '⏸' : '▶';
});
btnStepBack.addEventListener('click', () => {
  isPlaying = false;
  btnPlay.textContent = '▶';
  playhead = Math.max(0, Math.floor(playhead) - 1);
  applyFrame(playhead);
});
btnStepFwd.addEventListener('click', () => {
  isPlaying = false;
  btnPlay.textContent = '▶';
  playhead = Math.min(flatTicks.length - 1, Math.floor(playhead) + 1);
  applyFrame(playhead);
});
scrubber.addEventListener('input', () => {
  isPlaying = false;
  btnPlay.textContent = '▶';
  playhead = Number(scrubber.value);
  applyFrame(playhead);
});

document.querySelectorAll('.spd-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.spd-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    playbackSpeed = Number(btn.dataset.speed);
  });
});

document.querySelectorAll('.mode-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const nextPolicy = btn.dataset.policy;
    if (nextPolicy === policyFilter) return;
    document.querySelectorAll('.mode-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    policyFilter = nextPolicy;
    if (!manifestData) return;
    const prevArena = currentReplay?.arena_type;
    renderPlaylist(manifestData);
    const filtered = getFilteredReplays(manifestData);
    const matching = filtered.find((r) => r.arena_type === prevArena) || filtered[0];
    if (matching) loadReplay(matching);
  });
});

document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const prevMode = camMode;
    document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    camMode = btn.dataset.cam;
    controls.enabled = camMode !== 'pov';
    povCrosshair.classList.toggle('hidden', camMode !== 'pov');
    if (prevMode === 'pov' && camMode === 'free' && flatTicks.length > 0) {
      const f = flatTicks[Math.min(flatTicks.length - 1, Math.floor(playhead))];
      const b = f.b;
      controls.target.set(b[0], b[1] + 1.4, b[2]);
      camera.position.set(b[0] + 10, b[1] + 8, b[2] - 9);
      controls.update();
    }
    applyFrame(playhead);
  });
});

chkVoxels.addEventListener('change', () => {
  lastRenderedChunkIdx = -1;
  applyFrame(playhead);
});
chkAim.addEventListener('change', () => applyFrame(playhead));
chkRadar.addEventListener('change', () => applyFrame(playhead));

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    btnPlay.click();
  } else if (e.code === 'ArrowLeft') {
    btnStepBack.click();
  } else if (e.code === 'ArrowRight') {
    btnStepFwd.click();
  }
});

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, (now - lastAnimTime) / 1000);
  lastAnimTime = now;

  // Drift clouds gently around the bot's current area
  const cloudDrift = ((now * 0.00045) % 80) - 40;
  cloudGroup.position.set(botMesh.position.x + cloudDrift, botMesh.position.y, botMesh.position.z);

  if (isPlaying && flatTicks.length > 1) {
    playhead += dt * 20.0 * playbackSpeed;
    if (playhead >= flatTicks.length - 1) playhead = 0;
    applyFrame(playhead);
  }
  if (controls.enabled) controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

async function init() {
  try {
    await initEntityRegistry();
    entityGroup.remove(botMesh);
    botMesh = createAuthenticBotMesh();
    entityGroup.add(botMesh);

    const res = await fetch('replays/manifest.json');
    if (!res.ok) throw new Error(`manifest.json returned HTTP ${res.status}`);
    manifestData = await res.json();
    renderPlaylist(manifestData);
    const initialList = getFilteredReplays(manifestData);
    if (initialList.length > 0) {
      await loadReplay(initialList[0]);
    } else {
      loadingOverlay.classList.add('hidden');
    }
  } catch (err) {
    console.error(err);
    loadingText.textContent = `Could not load replays/manifest.json (${err.message}).`;
  }
}
init();
