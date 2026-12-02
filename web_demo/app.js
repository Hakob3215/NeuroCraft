import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// 32-class semantic block palette matching StateEncoder.java (0..31)
const SEMANTIC_BLOCKS = {
  1:  { name: 'Stone',          color: 0x7d8287, opacity: 1.0 },
  2:  { name: 'Cobblestone',    color: 0x676b70, opacity: 1.0 },
  3:  { name: 'Dirt',           color: 0x865d3d, opacity: 1.0 },
  4:  { name: 'Grass Block',    color: 0x4f9d45, opacity: 1.0 },
  5:  { name: 'Sand / Gravel',  color: 0xd9cb94, opacity: 1.0 },
  6:  { name: 'Clay',           color: 0x9ca5b0, opacity: 1.0 },
  7:  { name: 'Log',            color: 0x6b4728, opacity: 1.0 },
  8:  { name: 'Leaves',         color: 0x2f7a2d, opacity: 0.92 },
  9:  { name: 'Planks',         color: 0xb88b58, opacity: 1.0 },
  10: { name: 'Water',          color: 0x2563eb, opacity: 0.55 },
  11: { name: 'Lava',           color: 0xf97316, opacity: 0.9 },
  12: { name: 'Coal Ore',       color: 0x374151, opacity: 1.0 },
  13: { name: 'Iron Ore',       color: 0xd6b89c, opacity: 1.0 },
  14: { name: 'Gold Ore',       color: 0xfacc15, opacity: 1.0 },
  15: { name: 'Diamond Ore',    color: 0x22d3ee, opacity: 1.0 },
  16: { name: 'Gem Ore',        color: 0x34d399, opacity: 1.0 },
  17: { name: 'Crafting Table', color: 0xa16207, opacity: 1.0 },
  18: { name: 'Furnace',        color: 0x52525b, opacity: 1.0 },
  19: { name: 'Chest',          color: 0xb45309, opacity: 1.0 },
  20: { name: 'Torch',          color: 0xfde047, opacity: 1.0 },
  21: { name: 'Bedrock',        color: 0x27272a, opacity: 1.0 },
  22: { name: 'Obsidian',       color: 0x3b0764, opacity: 1.0 },
  23: { name: 'Glass',          color: 0xbae6fd, opacity: 0.45 },
  24: { name: 'Stone Bricks',   color: 0x71717a, opacity: 1.0 },
  25: { name: 'Ladder / Vine',  color: 0x92400e, opacity: 0.9 },
  26: { name: 'Farmland',       color: 0x5c3a21, opacity: 1.0 },
  27: { name: 'Crops',          color: 0xa3e635, opacity: 0.9 },
  28: { name: 'Gold Block',     color: 0xfbbf24, opacity: 1.0 },
  29: { name: 'Emerald Goal',   color: 0x10b981, opacity: 1.0 },
  30: { name: 'Nether / End',   color: 0x991b1b, opacity: 1.0 },
  31: { name: 'Interactive',    color: 0xe879f9, opacity: 1.0 },
};

const CATEGORY_META = [
  { key: 'top_wins',      label: 'Top Wins',            badge: 'badge-win',  pill: 'WIN' },
  { key: 'near_misses',   label: 'Near Misses',         badge: 'badge-warn', pill: 'NEAR' },
  { key: 'failure_cases', label: '0% Failure Audits',   badge: 'badge-fail', pill: '0% AUDIT' },
  { key: 'survival',      label: 'Open-World Survival', badge: 'badge-surv', pill: 'SURV' },
];

// DOM refs
const canvasHost = document.getElementById('canvasHost');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const playlistContainer = document.getElementById('playlistContainer');
const playlistCount = document.getElementById('playlistCount');
const epTitle = document.getElementById('epTitle');
const epBadge = document.getElementById('epBadge');
const povCrosshair = document.getElementById('povCrosshair');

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

// Three.js scene setup
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b101b);
scene.fog = new THREE.FogExp2(0x0b101b, 0.015);

const camera = new THREE.PerspectiveCamera(68, 1, 0.1, 200);
camera.position.set(11, 10, 11);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
canvasHost.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 1.5, 0);

// Lighting
scene.add(new THREE.HemisphereLight(0xcbe5ff, 0x1e293b, 0.95));
const sun = new THREE.DirectionalLight(0xffffff, 1.15);
sun.position.set(22, 36, 16);
scene.add(sun);

const gridHelper = new THREE.GridHelper(48, 48, 0x26344f, 0x151e2e);
gridHelper.position.y = -0.02;
scene.add(gridHelper);

// Dynamic groups
const worldGroup = new THREE.Group();
const entityGroup = new THREE.Group();
const xrayGroup = new THREE.Group();
scene.add(worldGroup, entityGroup, xrayGroup);

// Shared geometries
const unitBoxGeo = new THREE.BoxGeometry(1, 1, 1);
const voxelBoxGeo = new THREE.BoxGeometry(0.92, 0.92, 0.92);
const blockMat = new THREE.MeshStandardMaterial({ roughness: 0.85, metalness: 0.05 });
const voxelXrayMat = new THREE.MeshBasicMaterial({
  transparent: true,
  opacity: 0.24,
  depthWrite: false,
  wireframe: false,
});

// Bot articulated mesh
function createBotMesh() {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x0ea5e9, roughness: 0.5 });
  const legMat = new THREE.MeshStandardMaterial({ color: 0x1e3a5f, roughness: 0.6 });
  const headMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.4 });
  const visorMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.6 });

  const legs = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.72, 0.3), legMat);
  legs.position.y = 0.36;
  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.68, 0.32), bodyMat);
  torso.position.y = 1.06;

  const headPivot = new THREE.Group();
  headPivot.position.y = 1.62;
  const head = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.46, 0.46), headMat);
  const visor = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.14, 0.1), visorMat);
  visor.position.set(0, 0.03, 0.21);
  headPivot.add(head, visor);

  const armPivot = new THREE.Group();
  armPivot.position.set(0.38, 1.3, 0);
  const arm = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.62, 0.2), bodyMat);
  arm.position.y = -0.24;
  const sword = new THREE.Mesh(
    new THREE.BoxGeometry(0.08, 0.08, 0.75),
    new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.7, roughness: 0.2 })
  );
  sword.position.set(0, -0.45, 0.35);
  armPivot.add(arm, sword);

  g.add(legs, torso, headPivot, armPivot);
  g.userData = { headPivot, armPivot, torso, legs };
  return g;
}

function createMobMesh(type) {
  const g = new THREE.Group();
  let h = 1.8, w = 0.6, d = 0.6, color = 0xef4444, headColor = 0xfca5a5;
  if (type.includes('zombie')) {
    color = 0x16a34a; headColor = 0x4ade80;
  } else if (type.includes('skeleton')) {
    color = 0xd4d4d8; headColor = 0xf4f4f5; w = 0.52;
  } else if (type.includes('creeper')) {
    color = 0x22c55e; headColor = 0x15803d; h = 1.7;
  } else if (type.includes('spider')) {
    color = 0x27272a; headColor = 0xdc2626; h = 0.75; w = 1.2; d = 1.2;
  } else if (type.includes('player') || type.includes('vindicator') || type.includes('pillager')) {
    color = 0xdc2626; headColor = 0xfef08a;
  } else if (type.includes('arrow')) {
    const arr = new THREE.Mesh(
      new THREE.BoxGeometry(0.08, 0.08, 0.6),
      new THREE.MeshBasicMaterial({ color: 0xfef08a })
    );
    g.add(arr);
    g.userData = { bodyMat: arr.material, isProjectile: true };
    return g;
  } else if (type.includes('item')) {
    const it = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.28, 0.28),
      new THREE.MeshStandardMaterial({ color: 0xfacc15, emissive: 0xca8a04, emissiveIntensity: 0.4 })
    );
    it.position.y = 0.25;
    g.add(it);
    g.userData = { bodyMat: it.material, isItem: true };
    return g;
  }

  const bodyMat = new THREE.MeshStandardMaterial({ color, roughness: 0.6 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(w, h * 0.68, d * 0.75), bodyMat);
  body.position.y = h * 0.34;
  const head = new THREE.Mesh(
    new THREE.BoxGeometry(w * 0.85, h * 0.32, w * 0.85),
    new THREE.MeshStandardMaterial({ color: headColor, roughness: 0.5 })
  );
  head.position.y = h * 0.82;
  g.add(body, head);
  g.userData = { bodyMat, baseColor: color, isCreeper: type.includes('creeper') };
  return g;
}

const botMesh = createBotMesh();
entityGroup.add(botMesh);

// X-Ray objects
const aimArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 5.0, 0x38bdf8, 0.6, 0.35);
xrayGroup.add(aimArrow);

const radarLinesGroup = new THREE.Group();
xrayGroup.add(radarLinesGroup);

let worldMesh = null;
let voxelXrayMesh = null;
const mobMeshes = new Map();

// Playback state
let manifestData = null;
let currentReplay = null;
let flatTicks = [];       // [{chunkIdx, localTick, b, e}]
let blockSnapshots = [];  // rebuilt lazily on chunk change
let lastRenderedChunkIdx = -1;
let playhead = 0.0;       // continuous tick index [0 .. flatTicks.length - 1]
let isPlaying = true;
let playbackSpeed = 1.0;
let camMode = 'free';     // 'free' | 'follow' | 'pov'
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

// Decompress .json.gz natively using browser DecompressionStream
async function fetchGzipJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  if (url.endsWith('.gz')) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Browser does not support DecompressionStream("gzip")');
    }
    const ds = new DecompressionStream('gzip');
    const decompressed = res.body.pipeThrough(ds);
    const text = await new Response(decompressed).text();
    return JSON.parse(text);
  }
  return res.json();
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

function rebuildWorldInstancedMesh(blockMap) {
  if (worldMesh) {
    worldGroup.remove(worldMesh);
    worldMesh.dispose();
    worldMesh = null;
  }
  const entries = [];
  for (const [k, bid] of blockMap.entries()) {
    if (bid > 0 && SEMANTIC_BLOCKS[bid]) entries.push([k, bid]);
  }
  if (!entries.length) return;

  const mesh = new THREE.InstancedMesh(unitBoxGeo, blockMat, entries.length);
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  for (let i = 0; i < entries.length; i++) {
    const [key, bid] = entries[i];
    const [x, y, z] = key.split(',').map(Number);
    dummy.position.set(x + 0.5, y + 0.5, z + 0.5);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
    color.setHex(SEMANTIC_BLOCKS[bid].color);
    mesh.setColorAt(i, color);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  worldMesh = mesh;
  worldGroup.add(mesh);
}

function getWorldMapAtChunk(targetChunkIdx) {
  const map = new Map();
  for (const [x, y, z, bid] of currentReplay.initial_blocks) {
    if (bid > 0) map.set(`${x},${y},${z}`, bid);
  }
  for (let ci = 0; ci <= targetChunkIdx && ci < currentReplay.chunks.length; ci++) {
    const deltas = currentReplay.chunks[ci].block_deltas || [];
    for (const [x, y, z, bid] of deltas) {
      const k = `${x},${y},${z}`;
      if (bid === 0) map.delete(k);
      else map.set(k, bid);
    }
  }
  return map;
}

function rebuildVoxelXray(chunk, botPos) {
  if (voxelXrayMesh) {
    xrayGroup.remove(voxelXrayMesh);
    voxelXrayMesh.dispose();
    voxelXrayMesh = null;
  }
  if (!chkVoxels.checked || !chunk || !chunk.voxels_rle) return;

  const bx = Math.floor(botPos[0]);
  const by = Math.floor(botPos[1]);
  const bz = Math.floor(botPos[2]);

  // Decode RLE in StateEncoder order: dx=-7..7, dy=-3..11, dz=-7..7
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
  if (!chkRadar.checked) return;

  const lineMat = new THREE.LineBasicMaterial({ color: 0xa855f7, transparent: true, opacity: 0.75 });
  for (const e of entities) {
    const ex = e[2], ey = e[3] + 0.9, ez = e[4];
    const pts = [botEyePos, new THREE.Vector3(ex, ey, ez)];
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    radarLinesGroup.add(new THREE.Line(geo, lineMat));
  }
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
    el.dataset.idx = String(idx);
    const tcName = entry.toolCall ? entry.toolCall.name : '';
    el.innerHTML = `
      <div class="ti-head">
        <span>${entry.source === 'system1' ? 'SYS-1' : 'SYS-2'}${tcName ? ' · ' + tcName : ''}</span>
        <span>t=${entry.tick} (${(entry.tick / 20).toFixed(1)}s)</span>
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
  if (items[idx]) items[idx].scrollIntoView({ block: 'nearest', behavior: 'smooth' });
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
  for (const ch of replay.chunks || []) {
    if (ch.reward >= 0.15) {
      const dot = document.createElement('span');
      dot.className = 'scrubber-dot dot-reward';
      dot.style.left = `${Math.min(100, (ch.t0 / total) * 100)}%`;
      scrubberMarkers.appendChild(dot);
    }
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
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

  // Interpolated bot pose
  const bx = b0[0] + (b1[0] - b0[0]) * alpha;
  const by = b0[1] + (b1[1] - b0[1]) * alpha;
  const bz = b0[2] + (b1[2] - b0[2]) * alpha;

  // Shortest-angle yaw interpolation
  let dyaw = ((b1[3] - b0[3] + 540) % 360) - 180;
  const yawDeg = b0[3] + dyaw * alpha;
  const pitchDeg = b0[4] + (b1[4] - b0[4]) * alpha;
  const hp = b0[5];
  const food = b0[6];
  const flags = b0[7] || 0;
  const held = b0[8] || 'empty';

  const sneaking = (flags & 1) !== 0;
  const attacking = (flags & 4) !== 0;

  botMesh.position.set(bx, by, bz);
  botMesh.rotation.y = (-yawDeg * Math.PI) / 180;
  botMesh.userData.headPivot.rotation.x = (pitchDeg * Math.PI) / 180;
  botMesh.userData.headPivot.position.y = sneaking ? 1.42 : 1.62;
  botMesh.userData.armPivot.rotation.x = attacking ? -1.1 : 0.0;
  botMesh.visible = camMode !== 'pov';

  // Sync mobs
  const seenIds = new Set();
  const entMap1 = new Map((f1.e || []).map((r) => [r[0], r]));
  for (const e0 of f0.e || []) {
    const id = e0[0];
    seenIds.add(id);
    let m = mobMeshes.get(id);
    if (!m) {
      m = createMobMesh(String(e0[1]));
      mobMeshes.set(id, m);
      entityGroup.add(m);
    }
    const e1 = entMap1.get(id) || e0;
    const ex = e0[2] + (e1[2] - e0[2]) * alpha;
    const ey = e0[3] + (e1[3] - e0[3]) * alpha;
    const ez = e0[4] + (e1[4] - e0[4]) * alpha;
    m.position.set(ex, ey, ez);
    m.rotation.y = (-e0[5] * Math.PI) / 180;
    if (m.userData.isCreeper) {
      const fuse = Number(e0[8] || 0);
      const s = 1.0 + fuse * 0.25;
      m.scale.set(s, s, s);
      m.userData.bodyMat.color.setHex(fuse > 0.15 && Math.floor(clamped * 2) % 2 === 0 ? 0xffffff : m.userData.baseColor);
    }
  }
  for (const [id, m] of mobMeshes.entries()) {
    if (!seenIds.has(id)) {
      entityGroup.remove(m);
      mobMeshes.delete(id);
    }
  }

  // World block updates + X-Ray voxels on chunk change
  const chunkIdx = f0.chunkIdx;
  const chunk = currentReplay.chunks[chunkIdx];
  if (chunkIdx !== lastRenderedChunkIdx) {
    lastRenderedChunkIdx = chunkIdx;
    rebuildWorldInstancedMesh(getWorldMapAtChunk(chunkIdx));
    rebuildVoxelXray(chunk, [bx, by, bz]);
  }

  // X-Ray Aim Vector
  const eyeHeight = sneaking ? 1.35 : 1.62;
  const eyePos = new THREE.Vector3(bx, by + eyeHeight, bz);
  const lookDir = yawPitchToDir(yawDeg, pitchDeg);
  aimArrow.visible = chkAim.checked && camMode !== 'pov';
  aimArrow.position.copy(eyePos);
  aimArrow.setDirection(lookDir);

  // X-Ray Radar
  updateRadarOverlay(eyePos, f0.e || []);

  // Camera modes
  if (camMode === 'pov') {
    camera.position.copy(eyePos);
    camera.lookAt(eyePos.clone().add(lookDir));
  } else if (camMode === 'follow') {
    const back = lookDir.clone().setY(0).normalize().multiplyScalar(-5.5);
    const desired = new THREE.Vector3(bx + back.x, by + 3.6, bz + back.z);
    camera.position.lerp(desired, 0.14);
    controls.target.lerp(new THREE.Vector3(bx, by + 1.2, bz), 0.2);
  }

  // HUD updates
  hpFill.style.width = `${Math.max(0, Math.min(100, (hp / 20) * 100))}%`;
  hpVal.textContent = Number(hp).toFixed(1);
  foodFill.style.width = `${Math.max(0, Math.min(100, (food / 20) * 100))}%`;
  foodVal.textContent = String(food);
  hudHeld.textContent = `Hand: ${held || 'empty'}`;
  hudPos.textContent = `Pos: ${bx.toFixed(1)}, ${by.toFixed(1)}, ${bz.toFixed(1)}`;

  scrubber.value = String(i0);
  tickCounter.textContent = `Tick ${i0} / ${maxIdx} (${(i0 / 20).toFixed(1)}s)`;

  // Motor telemetry
  if (chunk) {
    statRew.textContent = (chunk.reward >= 0 ? '+' : '') + chunk.reward.toFixed(3);
    statRew.style.color = chunk.reward > 0.01 ? '#4ade80' : chunk.reward < -0.01 ? '#f87171' : '#e8eefc';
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
  loadingText.textContent = `Decompressing ${entry.file}...`;

  // Highlight active playlist card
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

    // Clear old mobs
    for (const m of mobMeshes.values()) entityGroup.remove(m);
    mobMeshes.clear();

    lastRenderedChunkIdx = -1;
    activeThoughtIndex = -1;
    playhead = 0;
    scrubber.max = String(Math.max(0, flatTicks.length - 1));
    scrubber.value = '0';

    epTitle.textContent = data.title || entry.title;
    const meta = CATEGORY_META.find((c) => c.key === data.category) || { badge: 'badge-neutral', pill: data.passed ? 'PASS' : 'FAIL' };
    epBadge.className = `badge ${meta.badge}`;
    epBadge.textContent = meta.pill;

    renderThoughtsList(data);
    renderScrubberMarkers(data);

    // Frame camera neatly around starting bot position
    if (flatTicks.length > 0 && camMode === 'free') {
      const b0 = flatTicks[0].b;
      controls.target.set(b0[0], b0[1] + 1.2, b0[2] + 2.5);
      camera.position.set(b0[0] + 10, b0[1] + 9, b0[2] - 8);
      controls.update();
    }

    applyFrame(0);
    isPlaying = true;
    btnPlay.textContent = '⏸';
  } catch (err) {
    console.error(err);
    epTitle.textContent = `Error loading replay: ${err.message}`;
  } finally {
    loadingOverlay.classList.add('hidden');
  }
}

function renderPlaylist(manifest) {
  const replays = manifest.replays || [];
  playlistCount.textContent = `${replays.length} replays`;
  playlistContainer.innerHTML = '';

  if (!replays.length) {
    playlistContainer.innerHTML = '<div class="empty-state">No replays found in replays/manifest.json.</div>';
    return;
  }

  for (const cat of CATEGORY_META) {
    const items = replays.filter((r) => r.category === cat.key);
    if (!items.length) continue;

    const heading = document.createElement('div');
    heading.className = 'cat-heading';
    heading.innerHTML = `<span>${cat.label}</span><span>${items.length}</span>`;
    playlistContainer.appendChild(heading);

    for (const item of items) {
      const card = document.createElement('div');
      card.className = 'replay-card';
      card.dataset.id = item.id;
      card.innerHTML = `
        <div class="rc-top">
          <span class="rc-title">${escapeHtml(item.title)}</span>
          <span class="badge ${cat.badge}">${cat.pill}</span>
        </div>
        <div class="rc-summary">${escapeHtml(item.summary || '')}</div>
        <div class="rc-meta">
          <span>${item.duration_ticks}t (${(item.duration_ticks / 20).toFixed(1)}s)</span>
          <span>${item.size_kb} KB</span>
        </div>
      `;
      card.addEventListener('click', () => loadReplay(item));
      playlistContainer.appendChild(card);
    }
  }
}

// UI event bindings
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

document.querySelectorAll('.seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const prevMode = camMode;
    document.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    camMode = btn.dataset.cam;
    controls.enabled = camMode !== 'pov';
    povCrosshair.classList.toggle('hidden', camMode !== 'pov');
    if (prevMode === 'pov' && camMode === 'free' && flatTicks.length > 0) {
      const f = flatTicks[Math.min(flatTicks.length - 1, Math.floor(playhead))];
      const b = f.b;
      controls.target.set(b[0], b[1] + 1.2, b[2]);
      camera.position.set(b[0] + 10, b[1] + 9, b[2] - 8);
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

// Animation loop (20Hz Minecraft ticks * playbackSpeed)
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, (now - lastAnimTime) / 1000);
  lastAnimTime = now;

  if (isPlaying && flatTicks.length > 1) {
    playhead += dt * 20.0 * playbackSpeed;
    if (playhead >= flatTicks.length - 1) {
      playhead = 0; // loop smoothly
    }
    applyFrame(playhead);
  }
  if (controls.enabled) controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

// Boot
async function init() {
  try {
    const res = await fetch('replays/manifest.json');
    if (!res.ok) throw new Error(`manifest.json returned HTTP ${res.status}`);
    manifestData = await res.json();
    renderPlaylist(manifestData);
    if (manifestData.replays && manifestData.replays.length > 0) {
      await loadReplay(manifestData.replays[0]);
    } else {
      loadingOverlay.classList.add('hidden');
    }
  } catch (err) {
    console.error(err);
    loadingText.textContent = `Could not load replays/manifest.json (${err.message}).`;
  }
}
init();
