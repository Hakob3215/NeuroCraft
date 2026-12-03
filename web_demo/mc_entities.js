import * as THREE from 'three';

const MC_ASSETS_BASE = 'https://cdn.jsdelivr.net/gh/InventivetalentDev/minecraft-assets@1.20.4/assets/minecraft';
const PRISMARINE_ENTITIES_URL = 'https://cdn.jsdelivr.net/gh/PrismarineJS/prismarine-viewer@master/viewer/lib/entity/entities.json';
const PX = 1 / 16; // 1 Minecraft pixel = 0.0625 blocks

// Small map for the few Bedrock -> Java 1.20.4 texture path differences
const TEXTURE_ALIASES = {
  'textures/entity/steve': 'textures/entity/player/wide/steve',
  'textures/entity/alex': 'textures/entity/player/slim/alex',
  'textures/entity/arrow': 'textures/entity/projectiles/arrow',
  'textures/entity/arrows': 'textures/entity/projectiles/arrow',
  'textures/entity/pig/pig': 'textures/entity/pig/pig',
  'textures/entity/cow/cow': 'textures/entity/cow/cow',
  'textures/entity/sheep/sheep': 'textures/entity/sheep/sheep',
  'textures/entity/chicken': 'textures/entity/chicken',
  'textures/entity/bat': 'textures/entity/bat',
  'textures/entity/enderman/enderman': 'textures/entity/enderman/enderman',
  'textures/entity/zombie/zombie': 'textures/entity/zombie/zombie',
  'textures/entity/skeleton/skeleton': 'textures/entity/skeleton/skeleton',
  'textures/entity/creeper/creeper': 'textures/entity/creeper/creeper',
  'textures/entity/spider/spider': 'textures/entity/spider/spider',
  'textures/entity/fish/cod': 'textures/entity/fish/cod',
  'textures/entity/squid/squid': 'textures/entity/squid/squid',
  'textures/entity/dolphin': 'textures/entity/dolphin',
};

let prismarineEntities = null;
const entityTexCache = new Map();
const extrudedItemCache = new Map();
const texLoader = new THREE.TextureLoader();
texLoader.setCrossOrigin('anonymous');

export async function initEntityRegistry() {
  if (prismarineEntities) return prismarineEntities;
  try {
    const res = await fetch(PRISMARINE_ENTITIES_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    prismarineEntities = await res.json();
  } catch (err) {
    console.warn('[mc_entities] Could not load Prismarine entities.json:', err);
    prismarineEntities = {};
  }
  return prismarineEntities;
}

function loadNearestTexture(relPath, onImageReady = null) {
  const cleanPath = (TEXTURE_ALIASES[relPath] || relPath).replace(/^\/+/, '');
  const fullRel = cleanPath.endsWith('.png') ? cleanPath : `${cleanPath}.png`;
  const withPrefix = fullRel.startsWith('textures/') ? fullRel : `textures/${fullRel}`;

  let tex = entityTexCache.get(withPrefix);
  if (tex) {
    if (onImageReady && tex.image && tex.image.width > 0) {
      onImageReady(tex.image.width, tex.image.height);
    } else if (onImageReady) {
      tex.userData.waiters = tex.userData.waiters || [];
      tex.userData.waiters.push(onImageReady);
    }
    return tex;
  }

  tex = texLoader.load(`${MC_ASSETS_BASE}/${withPrefix}`, (loadedTex) => {
    const iw = loadedTex.image?.width || 64;
    const ih = loadedTex.image?.height || 64;
    const waiters = loadedTex.userData.waiters || [];
    loadedTex.userData.waiters = [];
    for (const fn of waiters) fn(iw, ih);
  });
  tex.userData = { waiters: onImageReady ? [onImageReady] : [] };
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.colorSpace = THREE.SRGBColorSpace;
  entityTexCache.set(withPrefix, tex);
  return tex;
}

/**
 * Exact Mojang/Bedrock box UV unwrapping.
 * Three.js BoxGeometry face order: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z (Front), 5:-Z (Back)
 */
function makeMcBox(w, h, d, u, v, texW, texH, mat, inflate = 0, mirror = false) {
  const geo = new THREE.BoxGeometry(
    (w + inflate * 2) * PX,
    (h + inflate * 2) * PX,
    (d + inflate * 2) * PX
  );
  const uv = geo.attributes.uv;

  const setFace = (faceIdx, px, py, pw, ph, flipX = false) => {
    let u0 = px / texW;
    let u1 = (px + pw) / texW;
    const vTop = 1.0 - py / texH;
    const vBot = 1.0 - (py + ph) / texH;
    if (flipX) {
      const tmp = u0; u0 = u1; u1 = tmp;
    }
    const base = faceIdx * 4;
    uv.setXY(base + 0, u0, vTop);
    uv.setXY(base + 1, u1, vTop);
    uv.setXY(base + 2, u0, vBot);
    uv.setXY(base + 3, u1, vBot);
  };

  // Prismarine/Bedrock geometry faces -Z as front; we rotate root Y by PI so front faces +Z.
  // With mirror support matching Bedrock ModelPart:
  if (!mirror) {
    setFace(0, u + d + w,     v + d, d, h);       // +X
    setFace(1, u,             v + d, d, h);       // -X
    setFace(2, u + d,         v,     w, d);       // +Y
    setFace(3, u + d + w,     v,     w, d);       // -Y
    setFace(4, u + d + w + d, v + d, w, h);       // +Z (back in Bedrock, becomes -Z after PI flip)
    setFace(5, u + d,         v + d, w, h);       // -Z (front in Bedrock, becomes +Z after PI flip)
  } else {
    setFace(0, u,             v + d, d, h, true);
    setFace(1, u + d + w,     v + d, d, h, true);
    setFace(2, u + d,         v,     w, d, true);
    setFace(3, u + d + w,     v,     w, d, true);
    setFace(4, u + d + w + d, v + d, w, h, true);
    setFace(5, u + d,         v + d, w, h, true);
  }
  uv.needsUpdate = true;
  return new THREE.Mesh(geo, mat);
}

/**
 * Universal data-driven builder for ALL 95 Minecraft entities from PrismarineJS entities.json.
 * Builds full parent-child bone hierarchy with exact Mojang pivot points for automatic animation!
 */
function buildFromPrismarineDef(def, textureOverride = null, { extraArmor = false, heldItem = '' } = {}) {
  const geom = def.geometry?.default || Object.values(def.geometry || {})[0];
  if (!geom || !Array.isArray(geom.bones)) return null;

  const texW = geom.texturewidth || 64;
  const texH = geom.textureheight || 64;
  const rawTex = textureOverride || def.textures?.default || 'textures/entity/zombie/zombie';
  const createdGeos = [];
  let uvFixed = false;
  const rescaleUvs = (actualW, actualH) => {
    if (uvFixed || !createdGeos.length) return;
    uvFixed = true;
    if (actualW !== texW || actualH !== texH) {
      const sx = texW / actualW;
      const sy = texH / actualH;
      for (const geo of createdGeos) {
        const uv = geo.attributes.uv;
        for (let i = 0; i < uv.count; i++) {
          const u = uv.getX(i) * sx;
          const v = 1.0 - (1.0 - uv.getY(i)) * sy;
          uv.setXY(i, u, v);
        }
        uv.needsUpdate = true;
      }
    }
  };
  const tex = loadNearestTexture(rawTex, rescaleUvs);
  const mat = new THREE.MeshLambertMaterial({
    map: tex,
    alphaTest: 0.1,
    transparent: true,
    side: THREE.DoubleSide,
  });

  const root = new THREE.Group();
  const modelFlip = new THREE.Group();
  // Bedrock geometry faces -Z; rotate 180 deg so entity front faces +Z (matching Minecraft yRot=0)
  modelFlip.rotation.y = Math.PI;
  root.add(modelFlip);

  const boneGroups = {};
  const bonePivots = {};

  // Pass 1: Create a Group for every bone at its world pivot
  for (const b of geom.bones) {
    const g = new THREE.Group();
    g.name = b.name;
    const pv = b.pivot || [0, 0, 0];
    boneGroups[b.name] = g;
    bonePivots[b.name] = [pv[0] * PX, pv[1] * PX, pv[2] * PX];
  }

  // Pass 2: Attach parent-child hierarchy with relative pivot offsets & initial rotations
  for (const b of geom.bones) {
    const g = boneGroups[b.name];
    const [px, py, pz] = bonePivots[b.name];
    if (b.parent && boneGroups[b.parent]) {
      const [ppx, ppy, ppz] = bonePivots[b.parent];
      g.position.set(px - ppx, py - ppy, pz - ppz);
      boneGroups[b.parent].add(g);
    } else {
      g.position.set(px, py, pz);
      modelFlip.add(g);
    }

    if (Array.isArray(b.rotation)) {
      g.rotation.order = 'ZYX';
      g.rotation.set(
        THREE.MathUtils.degToRad(-b.rotation[0]),
        THREE.MathUtils.degToRad(-b.rotation[1]),
        THREE.MathUtils.degToRad(b.rotation[2])
      );
    }
    g.userData.baseRotX = g.rotation.x;
    g.userData.baseRotY = g.rotation.y;
    g.userData.baseRotZ = g.rotation.z;

    // Build all cubes belonging to this bone
    for (const c of b.cubes || []) {
      const [ox, oy, oz] = c.origin || [0, 0, 0];
      const [sx, sy, sz] = c.size || [1, 1, 1];
      const [u, v] = Array.isArray(c.uv) ? c.uv : [0, 0];
      const inflate = c.inflate || 0;
      const mirror = c.mirror !== undefined ? Boolean(c.mirror) : Boolean(b.mirror);
      const mesh = makeMcBox(sx, sy, sz, u, v, texW, texH, mat, inflate, mirror);
      createdGeos.push(mesh.geometry);

      // Center of cube relative to bone pivot
      const cx = (ox + sx * 0.5) * PX - px;
      const cy = (oy + sy * 0.5) * PX - py;
      const cz = (oz + sz * 0.5) * PX - pz;
      mesh.position.set(cx, cy, cz);
      g.add(mesh);
    }
  }

  // If the texture was already cached before Pass 2 populated createdGeos, apply UV rescale now!
  if (tex.image && tex.image.width > 0) {
    rescaleUvs(tex.image.width, tex.image.height);
  }

  // Optional Iron Armor overlay (for PvP Duel armored opponent)
  if (extraArmor) {
    const armor1 = new THREE.MeshLambertMaterial({ map: loadNearestTexture('textures/models/armor/iron_layer_1'), alphaTest: 0.1, transparent: true, side: THREE.DoubleSide });
    const armor2 = new THREE.MeshLambertMaterial({ map: loadNearestTexture('textures/models/armor/iron_layer_2'), alphaTest: 0.1, transparent: true, side: THREE.DoubleSide });
    if (boneGroups.head) {
      const helm = makeMcBox(8, 8, 8, 0, 0, 64, 32, armor1, 0.75);
      helm.position.set(0, 4 * PX, 0);
      boneGroups.head.add(helm);
    }
    if (boneGroups.body) {
      const chest = makeMcBox(8, 12, 4, 16, 16, 64, 32, armor1, 0.6);
      const [px, py, pz] = bonePivots.body;
      chest.position.set(-px, 18 * PX - py, -pz);
      boneGroups.body.add(chest);
    }
    if (boneGroups.rightLeg) {
      const rl = makeMcBox(4, 12, 4, 0, 16, 64, 32, armor2, 0.45);
      rl.position.set(0, -6 * PX, 0);
      boneGroups.rightLeg.add(rl);
    }
    if (boneGroups.leftLeg) {
      const ll = makeMcBox(4, 12, 4, 0, 16, 64, 32, armor2, 0.45, true);
      ll.position.set(0, -6 * PX, 0);
      boneGroups.leftLeg.add(ll);
    }
  }

  // In Bedrock-flipped frame (rotated PI on Y), Bedrock's `leftArm` (+X -> -X) is the
  // character's actual RIGHT hand in right-handed Three.js (+Y up, +Z forward)!
  const rightHandBone = boneGroups.leftArm || boneGroups.rightArm || boneGroups.arm0;
  const leftHandBone = boneGroups.rightArm || boneGroups.arm1 || null;
  let heldMesh = null;
  if (heldItem && rightHandBone) {
    heldMesh = makeHeldItemMesh(heldItem, true);
    rightHandBone.add(heldMesh);
  }

  root.userData = {
    bodyMat: mat,
    bones: boneGroups,
    bonePivots,
    headPivot: boneGroups.head || null,
    armPivot: rightHandBone || null,
    leftArmPivot: leftHandBone,
    heldMesh,
    heldName: heldItem,
    equipMeshes: [],
    equipSig: '',
    hasShield: false,
    modelFlip,
  };
  return root;
}

function armorTierFromItem(itemName) {
  const n = (itemName || '').toLowerCase();
  if (n.startsWith('netherite_')) return { tier: 'netherite', tint: 0xffffff };
  if (n.startsWith('diamond_')) return { tier: 'diamond', tint: 0xffffff };
  if (n.startsWith('iron_')) return { tier: 'iron', tint: 0xffffff };
  if (n.startsWith('golden_')) return { tier: 'gold', tint: 0xffffff };
  if (n.startsWith('chainmail_')) return { tier: 'chainmail', tint: 0xffffff };
  if (n.startsWith('leather_')) return { tier: 'leather', tint: 0xa06540 };
  if (n.startsWith('turtle_')) return { tier: 'turtle', tint: 0xffffff };
  return null;
}

function makeShieldMesh() {
  const g = new THREE.Group();
  const mat = new THREE.MeshLambertMaterial({
    map: loadNearestTexture('textures/entity/shield_base_nopattern'),
    alphaTest: 0.1,
    side: THREE.DoubleSide,
  });
  // Official Mojang ShieldModel: 12x22x1 plate at UV (0, 0) on 64x64 shield_base_nopattern.png
  const plate = makeMcBox(12, 22, 1, 0, 0, 64, 64, mat);
  const handle = makeMcBox(2, 6, 6, 26, 0, 64, 64, mat);
  handle.position.set(0, 0, 3.5 * PX);
  g.add(plate, handle);
  // Mount neatly on the outer left forearm (Bedrock +X side = Three.js -X, wait: leftArmPivot is Bedrock rightArm at -X -> Three.js +X!)
  g.position.set(-2.5 * PX, -9 * PX, -2 * PX);
  g.rotation.set(0, Math.PI * 0.42, 0);
  return g;
}

/**
 * Generic 1-to-1 Minecraft equipment renderer for Steve AND all mobs!
 * Automatically equips ANY armor tier (leather/chainmail/iron/gold/diamond/netherite),
 * offhand shield (with blocking animation), and mainhand weapon/item from recorded frame data.
 */
export function syncEntityEquipment(mesh, equip) {
  if (!mesh || !mesh.userData || !mesh.userData.bones) return;
  const mh = equip?.mainhand || '';
  const oh = equip?.offhand || '';
  const hd = equip?.head || '';
  const ch = equip?.chest || '';
  const lg = equip?.legs || '';
  const ft = equip?.feet || '';
  const sig = `${mh}|${oh}|${hd}|${ch}|${lg}|${ft}`;
  if (mesh.userData.equipSig === sig) return;
  mesh.userData.equipSig = sig;

  // Clear previous dynamic equipment overlays
  for (const { parent, child } of mesh.userData.equipMeshes || []) {
    parent.remove(child);
  }
  mesh.userData.equipMeshes = [];
  mesh.userData.hasShield = oh === 'shield';

  const bones = mesh.userData.bones;
  const pivots = mesh.userData.bonePivots || {};
  const attach = (parent, child) => {
    if (!parent || !child) return;
    parent.add(child);
    mesh.userData.equipMeshes.push({ parent, child });
  };

  // Mainhand weapon / item
  if (mh && mh !== 'empty' && mesh.userData.armPivot) {
    // Remove any static initial heldMesh if present
    if (mesh.userData.heldMesh) {
      mesh.userData.armPivot.remove(mesh.userData.heldMesh);
      mesh.userData.heldMesh = null;
    }
    attach(mesh.userData.armPivot, makeHeldItemMesh(mh, true));
  } else if (mesh.userData.heldMesh && mesh.userData.armPivot) {
    mesh.userData.armPivot.remove(mesh.userData.heldMesh);
    mesh.userData.heldMesh = null;
  }

  // Offhand shield (or offhand item)
  if (oh === 'shield' && mesh.userData.leftArmPivot) {
    attach(mesh.userData.leftArmPivot, makeShieldMesh());
  }

  const mkArmorMat = (info, layer) =>
    new THREE.MeshLambertMaterial({
      map: loadNearestTexture(`textures/models/armor/${info.tier}_layer_${layer}`),
      color: info.tint,
      alphaTest: 0.1,
      transparent: true,
      side: THREE.DoubleSide,
    });

  // Helmet (layer 1)
  const hdInfo = armorTierFromItem(hd);
  if (hdInfo && bones.head) {
    const helm = makeMcBox(8, 8, 8, 0, 0, 64, 32, mkArmorMat(hdInfo, 1), 0.75);
    helm.position.set(0, 4 * PX, 0);
    attach(bones.head, helm);
  }

  // Chestplate + Pauldrons (layer 1)
  const chInfo = armorTierFromItem(ch);
  if (chInfo && bones.body) {
    const chMat = mkArmorMat(chInfo, 1);
    const bp = pivots.body || [0, 24 * PX, 0];
    const chest = makeMcBox(8, 12, 4, 16, 16, 64, 32, chMat, 0.6);
    chest.position.set(-bp[0], 18 * PX - bp[1], -bp[2]);
    attach(bones.body, chest);
    if (bones.rightArm) {
      const rp = makeMcBox(4, 12, 4, 40, 16, 64, 32, chMat, 0.55);
      rp.position.set(-1 * PX, -4 * PX, 0);
      attach(bones.rightArm, rp);
    }
    if (bones.leftArm) {
      const lp = makeMcBox(4, 12, 4, 40, 16, 64, 32, chMat, 0.55, true);
      lp.position.set(1 * PX, -4 * PX, 0);
      attach(bones.leftArm, lp);
    }
  }

  // Leggings (layer 2)
  const lgInfo = armorTierFromItem(lg);
  if (lgInfo) {
    const lgMat = mkArmorMat(lgInfo, 2);
    if (bones.rightLeg) {
      const rl = makeMcBox(4, 12, 4, 0, 16, 64, 32, lgMat, 0.45);
      rl.position.set(0, -6 * PX, 0);
      attach(bones.rightLeg, rl);
    }
    if (bones.leftLeg) {
      const ll = makeMcBox(4, 12, 4, 0, 16, 64, 32, lgMat, 0.45, true);
      ll.position.set(0, -6 * PX, 0);
      attach(bones.leftLeg, ll);
    }
  }

  // Boots (layer 1)
  const ftInfo = armorTierFromItem(ft);
  if (ftInfo) {
    const ftMat = mkArmorMat(ftInfo, 1);
    if (bones.rightLeg) {
      const rb = makeMcBox(4, 12, 4, 0, 16, 64, 32, ftMat, 0.6);
      rb.position.set(0, -6 * PX, 0);
      attach(bones.rightLeg, rb);
    }
    if (bones.leftLeg) {
      const lb = makeMcBox(4, 12, 4, 0, 16, 64, 32, ftMat, 0.6, true);
      lb.position.set(0, -6 * PX, 0);
      attach(bones.leftLeg, lb);
    }
  }
}

/**
 * Universal Minecraft item/block renderer:
 * Automatically tries textures/item/<name>.png (extruded 1px-thick 3D voxel item),
 * and falls back to textures/block/<name>.png (miniature 3D held block) — zero hardcoded lists!
 */
function makeHeldItemMesh(itemName, inBedrockFlippedFrame = false) {
  const clean = (itemName || '').replace(/^minecraft:/, '').trim();
  const holder = new THREE.Group();
  const inner = new THREE.Group();
  holder.add(inner);

  // In Bedrock-flipped frame (rotated PI on Y), forward is -Z!
  const zSign = inBedrockFlippedFrame ? -1 : 1;
  const isBow = clean.includes('bow');
  if (isBow) {
    // Skeleton's arm is raised forward (+PI*0.45 on X); counter-rotate X so bow stands upright vertically!
    holder.position.set(0, -10.5 * PX, zSign * 1.5 * PX);
    holder.rotation.set(-Math.PI * 0.45, 0, 0);
    // In bow.png, wood stave bulges top-left (-X,+Y) and string is bottom-right (+X,-Y).
    // +45° on Z puts wood bulge on -X (string on +X, tips vertical); -90° on Y maps -X -> -Z (forward)!
    inner.rotation.order = 'YXZ';
    inner.rotation.set(0, -Math.PI / 2, Math.PI / 4);
  } else {
    holder.position.set(0, -10 * PX, zSign * 2.5 * PX);
    inner.rotation.set(0, inBedrockFlippedFrame ? Math.PI / 2 : -Math.PI / 2, -0.22);
  }

  if (!clean || clean === 'empty') return holder;

  const cacheKey = `${clean}`;
  if (extrudedItemCache.has(cacheKey)) {
    inner.add(extrudedItemCache.get(cacheKey).clone());
    return holder;
  }

  const buildExtrudedFromImg = (img) => {
    const w = img.width || 16;
    const h = img.height || 16;
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, w, h).data;

    const pxSize = 0.72 / w;
    const opaque = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        if (data[idx + 3] > 128) {
          opaque.push([x, y, data[idx], data[idx + 1], data[idx + 2]]);
        }
      }
    }
    if (!opaque.length) return;

    const boxGeo = new THREE.BoxGeometry(pxSize, pxSize, pxSize);
    const mat = new THREE.MeshLambertMaterial({ color: 0xffffff });
    const inst = new THREE.InstancedMesh(boxGeo, mat, opaque.length);
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    // Bow grip is centered at (7, 7); swords/tools grip near bottom-left handle (3, h-3.5)
    const ox = isBow ? w * 0.45 : 3.0;
    const oy = isBow ? h * 0.45 : h - 3.5;
    for (let i = 0; i < opaque.length; i++) {
      const [x, y, r, g, b] = opaque[i];
      dummy.position.set((x - ox) * pxSize, (oy - y) * pxSize, 0);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      col.setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
      inst.setColorAt(i, col);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    extrudedItemCache.set(cacheKey, inst);
    inner.add(inst.clone());
  };

  // Try item/<name>.png first; if 404, automatically render as miniature 3D block/<name>.png!
  const itemImg = new Image();
  itemImg.crossOrigin = 'anonymous';
  itemImg.onload = () => buildExtrudedFromImg(itemImg);
  itemImg.onerror = () => {
    const cube = new THREE.Mesh(
      new THREE.BoxGeometry(0.36, 0.36, 0.36),
      new THREE.MeshLambertMaterial({ map: loadNearestTexture(`textures/block/${clean}.png`) })
    );
    cube.position.set(0.12, 0.05, 0);
    cube.rotation.set(0.35, 0.65, 0.2);
    extrudedItemCache.set(cacheKey, cube);
    inner.add(cube.clone());
  };
  itemImg.src = `${MC_ASSETS_BASE}/textures/item/${clean}.png`;
  return holder;
}

export function createAuthenticBotMesh() {
  // Use Prismarine's official player/humanoid skeleton if loaded, else minimal fallback
  const def = prismarineEntities?.player || prismarineEntities?.zombie;
  if (def) {
    const m = buildFromPrismarineDef(def, 'textures/entity/player/wide/steve', { heldItem: 'iron_sword' });
    if (m) {
      m.scale.set(0.9375, 0.9375, 0.9375);
      m.userData.isPlayer = true;
      return m;
    }
  }
  const fallback = new THREE.Group();
  fallback.userData = { bones: {}, headPivot: new THREE.Group(), armPivot: new THREE.Group() };
  return fallback;
}

export function updateBotHeldItem(botMesh, heldName) {
  const clean = heldName || '';
  if (botMesh.userData.heldName === clean) return;
  botMesh.userData.heldName = clean;
  const arm = botMesh.userData.armPivot;
  if (!arm) return;
  if (botMesh.userData.heldMesh) {
    arm.remove(botMesh.userData.heldMesh);
    botMesh.userData.heldMesh = null;
  }
  if (clean && clean !== 'empty') {
    const m = makeHeldItemMesh(clean, true);
    arm.add(m);
    botMesh.userData.heldMesh = m;
  }
}

export function createAuthenticMobMesh(type, arenaType = '') {
  const cleanType = String(type || '').replace(/^minecraft:/, '').toLowerCase();

  // Experience Orb — glowing Minecraft XP sprite
  if (cleanType === 'experience_orb') {
    const g = new THREE.Group();
    const map = loadNearestTexture('textures/entity/experience_orb');
    const mat = new THREE.SpriteMaterial({ map, color: 0xbef264, transparent: true });
    map.repeat.set(0.25, 0.25);
    map.offset.set(0, 0.75);
    const sp = new THREE.Sprite(mat);
    sp.scale.set(0.32, 0.32, 0.32);
    sp.position.y = 0.26;
    g.add(sp);
    g.userData = { isOrb: true, bones: {} };
    return g;
  }

  // Dropped item entity
  if (cleanType === 'item') {
    const g = new THREE.Group();
    const it = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.28, 0.28),
      new THREE.MeshLambertMaterial({ color: 0xfacc15, emissive: 0xca8a04, emissiveIntensity: 0.35 })
    );
    it.position.y = 0.28;
    g.add(it);
    g.userData = { isItem: true, bones: {} };
    return g;
  }

  // Look up ANY of the 95 Minecraft entities directly from PrismarineJS entities.json!
  const def = prismarineEntities?.[cleanType];
  if (def) {
    const isPvpOpp = arenaType === 'pvp_duel_melee' && cleanType === 'zombie';
    const mesh = buildFromPrismarineDef(def, null, { extraArmor: false, heldItem: '' });
    if (mesh) {
      if (cleanType === 'zombie' || cleanType === 'skeleton' || cleanType === 'player') {
        mesh.scale.set(0.9375, 0.9375, 0.9375);
      }
      if (cleanType === 'zombie' && !isPvpOpp) {
        mesh.userData.zombieArms = true;
        if (mesh.userData.bones.rightArm) mesh.userData.bones.rightArm.rotation.x = Math.PI * 0.45;
        if (mesh.userData.bones.leftArm) mesh.userData.bones.leftArm.rotation.x = Math.PI * 0.45;
      }
      if (cleanType === 'skeleton') {
        mesh.userData.bowArms = true;
        if (mesh.userData.bones.rightArm) mesh.userData.bones.rightArm.rotation.x = Math.PI * 0.45;
        if (mesh.userData.bones.leftArm) mesh.userData.bones.leftArm.rotation.x = Math.PI * 0.42;
      }
      if (cleanType === 'creeper') {
        mesh.userData.isCreeper = true;
      }
      if (cleanType === 'spider' || cleanType === 'cave_spider') {
        // Apply Mojang SpiderModel.setupAnim() leg rest angles (legs are flat in base JSON!)
        const yFans = [-0.785, 0.785, -0.392, 0.392, 0.392, -0.392, 0.785, -0.785];
        for (let i = 0; i < 8; i++) {
          const leg = mesh.userData.bones[`leg${i}`];
          if (!leg) continue;
          const isLeft = (i % 2 === 1); // leg0,2,4,6 are -X; leg1,3,5,7 are +X
          leg.rotation.order = 'YXZ';
          leg.rotation.z = isLeft ? -0.58 : 0.58;
          leg.rotation.y = yFans[i];
          leg.userData.baseRotY = leg.rotation.y;
          leg.userData.baseRotZ = leg.rotation.z;
        }
        // Add glowing red spider_eyes.png overlay to head bone
        const headBone = mesh.userData.bones.head;
        if (headBone) {
          const eyesMat = new THREE.MeshBasicMaterial({
            map: loadNearestTexture('textures/entity/spider_eyes'),
            transparent: true,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          });
          const eyesBox = makeMcBox(8, 8, 8, 32, 4, 64, 32, eyesMat, 0.12);
          eyesBox.position.set(0, 0, -4 * PX);
          headBone.add(eyesBox);
        }
      }
      return mesh;
    }
  }

  // Fallback for unknown non-living entities
  const g = new THREE.Group();
  const neutral = new THREE.Mesh(
    new THREE.BoxGeometry(0.42, 0.42, 0.42),
    new THREE.MeshLambertMaterial({ color: 0x94a3b8 })
  );
  neutral.position.y = 0.25;
  g.add(neutral);
  g.userData = { bodyMat: neutral.material, bones: {} };
  return g;
}

/**
 * Universal bone-based walking, scuttling, swimming & wing-flapping animator for ALL 95 entities!
 */
export function animateEntityBones(mesh, timeTick, isMoving, { attacking = false, pitchDeg = 0, sneaking = false, blocking = false } = {}) {
  const bones = mesh.userData.bones || {};
  const swing = isMoving ? Math.sin(timeTick * 0.65) * 0.65 : 0;

  // Head pitch (for player/bot)
  if (mesh.userData.isPlayer && bones.head) {
    bones.head.rotation.x = (-pitchDeg * Math.PI) / 180;
    if (bones.body) bones.body.rotation.x = sneaking ? -0.35 : 0;
  }

  // Humanoid legs (leftLeg / rightLeg)
  if (bones.leftLeg)  bones.leftLeg.rotation.x  = (bones.leftLeg.userData.baseRotX || 0) + swing;
  if (bones.rightLeg) bones.rightLeg.rotation.x = (bones.rightLeg.userData.baseRotX || 0) - swing;

  // Quadruped / Creeper / Spider legs (leg0..leg7)
  for (let i = 0; i < 8; i++) {
    const leg = bones[`leg${i}`];
    if (!leg) continue;
    const sign = (i % 2 === 0) ? 1 : -1;
    // Spider legs scuttle around Y/Z; quadruped & creeper legs swing around X
    if (bones.leg4) {
      leg.rotation.y = (leg.userData.baseRotY || 0) + sign * swing * 0.45;
    } else {
      leg.rotation.x = (leg.userData.baseRotX || 0) + sign * swing * 0.85;
    }
  }

  // Arms (respecting Zombie outstretched arms, Skeleton bow pose, and right-hand attack swing)
  const swingArm = mesh.userData.armPivot;
  const offArm = mesh.userData.leftArmPivot;
  if (swingArm) {
    if (attacking) {
      swingArm.rotation.x = Math.PI * 0.65;
    } else if (!mesh.userData.zombieArms && !mesh.userData.bowArms) {
      swingArm.rotation.x = (swingArm.userData.baseRotX || 0) + swing * 0.7;
    }
  }
  if (offArm && !mesh.userData.zombieArms && !mesh.userData.bowArms) {
    if (blocking && mesh.userData.hasShield) {
      // Raise offhand shield across front chest just like Minecraft blocking!
      offArm.rotation.x = Math.PI * 0.36;
      offArm.rotation.y = 0.55;
    } else {
      offArm.rotation.x = (offArm.userData.baseRotX || 0) - swing * 0.7;
      offArm.rotation.y = offArm.userData.baseRotY || 0;
    }
  }

  // Wings (chickens, bees, bats, Ender Dragon)
  const flap = Math.sin(timeTick * 1.2) * 0.55;
  if (bones.wing0) bones.wing0.rotation.z = flap;
  if (bones.wing1) bones.wing1.rotation.z = -flap;
  if (bones.leftWing)  bones.leftWing.rotation.z  = flap;
  if (bones.rightWing) bones.rightWing.rotation.z = -flap;

  // Fish / Dolphin tail swish
  if (bones.tail) bones.tail.rotation.y = Math.sin(timeTick * 0.9) * 0.35;
}
