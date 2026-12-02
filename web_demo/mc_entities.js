import * as THREE from 'three';

const MC_ASSETS_BASE = 'https://cdn.jsdelivr.net/gh/InventivetalentDev/minecraft-assets@1.20.4/assets/minecraft/textures';
const PX = 1 / 16; // 1 Minecraft pixel = 0.0625 blocks

const entityTexCache = new Map();
const texLoader = new THREE.TextureLoader();
texLoader.setCrossOrigin('anonymous');

function loadNearestTexture(relPath) {
  if (entityTexCache.has(relPath)) return entityTexCache.get(relPath);

  const tex = texLoader.load(`${MC_ASSETS_BASE}/${relPath}`);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.colorSpace = THREE.SRGBColorSpace;
  entityTexCache.set(relPath, tex);
  return tex;
}

function makeEntityMaterial(relPath, _fallbackHex = 0x94a3b8, opts = {}) {
  return new THREE.MeshLambertMaterial({
    map: loadNearestTexture(relPath),
    alphaTest: 0.1,
    transparent: Boolean(opts.transparent),
    side: opts.doubleSide ? THREE.DoubleSide : THREE.FrontSide,
    ...opts,
  });
}

/**
 * Applies exact Mojang Minecraft box UV unwrapping to a Three.js BoxGeometry.
 * Three.js BoxGeometry face order: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z (Front), 5:-Z (Back)
 */
function makeMcBox(w, h, d, u, v, texW, texH, mat, inflate = 0) {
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

  // Standard Mojang net:
  //          [Top w×d]   [Bot w×d]
  // [Right d×h][Front w×h][Left d×h][Back w×h]
  setFace(0, u,             v + d, d, h);       // +X (character's left / viewer's right when facing +Z)
  setFace(1, u + d + w,     v + d, d, h);       // -X (character's right)
  setFace(2, u + d,         v,     w, d);       // +Y (top)
  setFace(3, u + d + w,     v,     w, d);       // -Y (bottom)
  setFace(4, u + d,         v + d, w, h);       // +Z (front face)
  setFace(5, u + d + w + d, v + d, w, h);       // -Z (back face)
  uv.needsUpdate = true;

  return new THREE.Mesh(geo, mat);
}

const extrudedItemCache = new Map();

/**
 * Builds a real 1-pixel-thick 3D extruded Minecraft item mesh from a 16x16 item PNG
 * (or a miniature 3D block cube for held blocks), positioned & angled cleanly in the
 * character's right hand (+Z forward).
 */
function makeHeldItemSprite(itemName) {
  const clean = (itemName || '').replace(/^minecraft:/, '');
  const isBlock = clean.includes('cobblestone') || clean.includes('stone') || clean.includes('planks')
    || clean.includes('log') || clean.includes('dirt') || clean.includes('sand')
    || clean.includes('crafting_table') || clean.includes('furnace');

  if (isBlock) {
    const cube = new THREE.Mesh(
      new THREE.BoxGeometry(0.36, 0.36, 0.36),
      new THREE.MeshLambertMaterial({ map: loadNearestTexture(`block/${clean}.png`) })
    );
    cube.position.set(0, -10.5 * PX, 3.5 * PX);
    cube.rotation.set(0.35, 0.65, 0.2);
    return cube;
  }

  let rel = 'item/iron_sword.png';
  if (clean.includes('bow')) rel = 'item/bow.png';
  else if (clean.includes('sword') || clean.includes('pickaxe') || clean.includes('axe') || clean.includes('shovel')) {
    rel = `item/${clean}.png`;
  }

  const holder = new THREE.Group();
  // Position right in the bottom of the right hand, pointing forward (+Z)
  holder.position.set(0, -10 * PX, 2.5 * PX);
  // In Minecraft item PNGs, handle is bottom-left (0,0) and tip is top-right (1,1).
  // Rotating Y by -PI/2 maps +X -> +Z (forward); Z tilt aims the 45° diagonal blade forward & slightly up.
  holder.rotation.set(0, -Math.PI / 2, -0.22);

  if (extrudedItemCache.has(rel)) {
    holder.add(extrudedItemCache.get(rel).clone());
    return holder;
  }

  // Fallback plane while PNG loads, then swap to true 3D 1-pixel-thick extruded voxel item
  const fallbackPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(0.72, 0.72),
    new THREE.MeshBasicMaterial({ map: loadNearestTexture(rel), alphaTest: 0.4, side: THREE.DoubleSide })
  );
  fallbackPlane.position.set(0.24, 0.24, 0);
  holder.add(fallbackPlane);

  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    const w = img.width || 16;
    const h = img.height || 16;
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, w, h).data;

    const pxSize = 0.72 / w;
    const depth = pxSize; // 1 pixel thick, just like Minecraft!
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

    const boxGeo = new THREE.BoxGeometry(pxSize, pxSize, depth);
    const mat = new THREE.MeshLambertMaterial({ color: 0xffffff });
    const inst = new THREE.InstancedMesh(boxGeo, mat, opaque.length);
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    // Anchor handle (bottom-left around pixel (3, h-4)) near origin (0,0,0)
    const ox = 3.0;
    const oy = h - 3.5;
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

    extrudedItemCache.set(rel, inst);
    holder.remove(fallbackPlane);
    holder.add(inst.clone());
  };
  img.src = `${MC_ASSETS_BASE}/${rel}`;
  return holder;
}

/**
 * Builds an authentic Minecraft humanoid (Steve / Zombie / Iron-Armored PvP Fighter)
 */
function buildHumanoid(skinPath, fallbackHex, { zombieArms = false, ironArmor = false, heldItem = '' } = {}) {
  const root = new THREE.Group();
  const scale = 0.9375; // Exact Mojang PlayerRenderer / Humanoid scale (1.875 blocks tall)
  const model = new THREE.Group();
  model.scale.set(scale, scale, scale);
  root.add(model);

  const mat = makeEntityMaterial(skinPath, fallbackHex, { doubleSide: false });
  const overlayMat = makeEntityMaterial(skinPath, fallbackHex, { transparent: true, doubleSide: true });

  // Head pivot at y = 24px (1.5 blocks)
  const headPivot = new THREE.Group();
  headPivot.position.set(0, 24 * PX, 0);
  const head = makeMcBox(8, 8, 8, 0, 0, 64, 64, mat);
  head.position.y = 4 * PX;
  const hat = makeMcBox(8, 8, 8, 32, 0, 64, 64, overlayMat, 0.5);
  hat.position.y = 4 * PX;
  headPivot.add(head, hat);

  // Torso (y = 12..24px)
  const torso = makeMcBox(8, 12, 4, 16, 16, 64, 64, mat);
  torso.position.y = 18 * PX;
  const jacket = makeMcBox(8, 12, 4, 16, 32, 64, 64, overlayMat, 0.25);
  jacket.position.y = 18 * PX;

  // Arms (pivoted at shoulder y = 22px)
  const rightArmPivot = new THREE.Group();
  rightArmPivot.position.set(-6 * PX, 22 * PX, 0);
  const rightArm = makeMcBox(4, 12, 4, 40, 16, 64, 64, mat);
  rightArm.position.y = -4 * PX;
  rightArmPivot.add(rightArm);

  const leftArmPivot = new THREE.Group();
  leftArmPivot.position.set(6 * PX, 22 * PX, 0);
  const leftArm = makeMcBox(4, 12, 4, 32, 48, 64, 64, mat);
  leftArm.position.y = -4 * PX;
  leftArmPivot.add(leftArm);

  // Legs (pivoted at hip y = 12px)
  const rightLegPivot = new THREE.Group();
  rightLegPivot.position.set(-2 * PX, 12 * PX, 0);
  const rightLeg = makeMcBox(4, 12, 4, 0, 16, 64, 64, mat);
  rightLeg.position.y = -6 * PX;
  rightLegPivot.add(rightLeg);

  const leftLegPivot = new THREE.Group();
  leftLegPivot.position.set(2 * PX, 12 * PX, 0);
  const leftLeg = makeMcBox(4, 12, 4, 16, 48, 64, 64, mat);
  leftLeg.position.y = -6 * PX;
  leftLegPivot.add(leftLeg);

  if (ironArmor) {
    const armor1 = makeEntityMaterial('models/armor/iron_layer_1.png', 0xd4d4d8, { transparent: true, doubleSide: true });
    const armor2 = makeEntityMaterial('models/armor/iron_layer_2.png', 0xd4d4d8, { transparent: true, doubleSide: true });
    const helm = makeMcBox(8, 8, 8, 0, 0, 64, 32, armor1, 0.75); helm.position.y = 4 * PX;
    headPivot.add(helm);
    const chest = makeMcBox(8, 12, 4, 16, 16, 64, 32, armor1, 0.6); chest.position.y = 18 * PX;
    model.add(chest);
    const rPauldron = makeMcBox(4, 12, 4, 40, 16, 64, 32, armor1, 0.55); rPauldron.position.y = -4 * PX;
    rightArmPivot.add(rPauldron);
    const lPauldron = makeMcBox(4, 12, 4, 40, 16, 64, 32, armor1, 0.55); lPauldron.position.y = -4 * PX;
    leftArmPivot.add(lPauldron);
    const rLegArm = makeMcBox(4, 12, 4, 0, 16, 64, 32, armor2, 0.45); rLegArm.position.y = -6 * PX;
    rightLegPivot.add(rLegArm);
    const lLegArm = makeMcBox(4, 12, 4, 0, 16, 64, 32, armor2, 0.45); lLegArm.position.y = -6 * PX;
    leftLegPivot.add(lLegArm);
  }

  let heldMesh = null;
  if (heldItem) {
    heldMesh = makeHeldItemSprite(heldItem);
    rightArmPivot.add(heldMesh);
  }

  if (zombieArms) {
    rightArmPivot.rotation.x = -Math.PI * 0.48;
    leftArmPivot.rotation.x = -Math.PI * 0.48;
  }

  model.add(headPivot, torso, jacket, rightArmPivot, leftArmPivot, rightLegPivot, leftLegPivot);
  root.userData = {
    headPivot,
    armPivot: rightArmPivot,
    leftArmPivot,
    leftLeg: leftLegPivot,
    rightLeg: rightLegPivot,
    heldMesh,
    heldName: heldItem,
    zombieArms,
  };
  return root;
}

export function createAuthenticBotMesh() {
  return buildHumanoid('entity/player/wide/steve.png', 0x06b6d4, {
    zombieArms: false,
    ironArmor: false,
    heldItem: 'iron_sword',
  });
}

export function updateBotHeldItem(botMesh, heldName) {
  const clean = heldName || '';
  if (botMesh.userData.heldName === clean) return;
  botMesh.userData.heldName = clean;
  if (botMesh.userData.heldMesh) {
    botMesh.userData.armPivot.remove(botMesh.userData.heldMesh);
    botMesh.userData.heldMesh = null;
  }
  if (clean && clean !== 'empty') {
    const sp = makeHeldItemSprite(clean);
    botMesh.userData.armPivot.add(sp);
    botMesh.userData.heldMesh = sp;
  }
}

export function createAuthenticMobMesh(type, arenaType = '') {
  // 1. Experience Orb — glowing Minecraft XP sprite
  if (type.includes('experience_orb')) {
    const g = new THREE.Group();
    const mat = new THREE.SpriteMaterial({
      map: loadNearestTexture('entity/experience_orb.png', 0xa3e635),
      color: 0xbef264,
      transparent: true,
    });
    // Crop top-left 16x16 cell of the 64x64 orb sheet
    mat.map.repeat.set(0.25, 0.25);
    mat.map.offset.set(0, 0.75);
    const sp = new THREE.Sprite(mat);
    sp.scale.set(0.32, 0.32, 0.32);
    sp.position.y = 0.26;
    g.add(sp);
    g.userData = { isOrb: true };
    return g;
  }

  // 2. Arrow projectile
  if (type.includes('arrow')) {
    const g = new THREE.Group();
    const mat = makeEntityMaterial('entity/projectiles/arrow.png', 0xfef08a, { transparent: true, doubleSide: true });
    const p1 = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.65), mat);
    p1.rotation.x = Math.PI / 2;
    const p2 = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.65), mat);
    p2.rotation.set(Math.PI / 2, 0, Math.PI / 2);
    g.add(p1, p2);
    g.userData = { isProjectile: true };
    return g;
  }

  // 3. Dropped item
  if (type.includes('item')) {
    const g = new THREE.Group();
    const it = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.28, 0.28),
      new THREE.MeshLambertMaterial({ color: 0xfacc15, emissive: 0xca8a04, emissiveIntensity: 0.35 })
    );
    it.position.y = 0.28;
    g.add(it);
    g.userData = { isItem: true };
    return g;
  }

  // 4. Spider (64x32 + glowing spider_eyes.png)
  if (type.includes('spider')) {
    const g = new THREE.Group();
    const mat = makeEntityMaterial('entity/spider/spider.png', 0x262228);
    const eyesMat = new THREE.MeshBasicMaterial({
      map: loadNearestTexture('entity/spider_eyes.png', 0xef4444),
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const head = makeMcBox(8, 8, 8, 32, 4, 64, 32, mat);
    head.position.set(0, 9 * PX, 6 * PX);
    const headEyes = makeMcBox(8, 8, 8, 32, 4, 64, 32, eyesMat, 0.15);
    headEyes.position.copy(head.position);

    const neck = makeMcBox(6, 6, 6, 0, 0, 64, 32, mat);
    neck.position.set(0, 9 * PX, 0);

    const abdomen = makeMcBox(10, 8, 12, 0, 12, 64, 32, mat);
    abdomen.position.set(0, 9 * PX, -9 * PX);

    g.add(head, headEyes, neck, abdomen);

    const legAnglesY = [-0.75, -0.35, 0.35, 0.75];
    for (const side of [-1, 1]) {
      for (let k = 0; k < 4; k++) {
        const legPivot = new THREE.Group();
        legPivot.position.set(side * 4 * PX, 9 * PX, (k - 1.5) * 2.5 * PX);
        const leg = makeMcBox(16, 2, 2, 18, 0, 64, 32, mat);
        leg.position.x = side * 8 * PX;
        legPivot.add(leg);
        legPivot.rotation.z = side * -0.58;
        legPivot.rotation.y = side * legAnglesY[k];
        g.add(legPivot);
      }
    }
    g.userData = { bodyMat: mat };
    return g;
  }

  // 5. Creeper (64x32 exact CreeperModel)
  if (type.includes('creeper')) {
    const g = new THREE.Group();
    const mat = makeEntityMaterial('entity/creeper/creeper.png', 0x4ab53c);
    const head = makeMcBox(8, 8, 8, 0, 0, 64, 32, mat);
    head.position.set(0, 22 * PX, 0);
    const torso = makeMcBox(8, 12, 4, 16, 16, 64, 32, mat);
    torso.position.set(0, 12 * PX, 0);

    const legOffsets = [
      [-2, 4], [2, 4], [-2, -4], [2, -4],
    ];
    for (const [lx, lz] of legOffsets) {
      const leg = makeMcBox(4, 6, 4, 0, 16, 64, 32, mat);
      leg.position.set(lx * PX, 3 * PX, lz * PX);
      g.add(leg);
    }
    g.add(head, torso);
    g.userData = { bodyMat: mat, isCreeper: true };
    return g;
  }

  // 6. Skeleton (64x32 thin bones + real bow.png)
  if (type.includes('skeleton')) {
    const g = new THREE.Group();
    const model = new THREE.Group();
    model.scale.set(0.9375, 0.9375, 0.9375);
    g.add(model);

    const mat = makeEntityMaterial('entity/skeleton/skeleton.png', 0xd8d8d8, { transparent: true, doubleSide: true });
    const head = makeMcBox(8, 8, 8, 0, 0, 64, 32, mat);
    head.position.set(0, 28 * PX, 0);
    const torso = makeMcBox(8, 12, 4, 16, 16, 64, 32, mat);
    torso.position.set(0, 18 * PX, 0);

    const rArmPivot = new THREE.Group();
    rArmPivot.position.set(-5 * PX, 22 * PX, 0);
    const rArm = makeMcBox(2, 12, 2, 40, 16, 64, 32, mat);
    rArm.position.y = -4 * PX;
    rArmPivot.add(rArm, makeHeldItemSprite('bow'));
    rArmPivot.rotation.x = -Math.PI * 0.45;

    const lArmPivot = new THREE.Group();
    lArmPivot.position.set(5 * PX, 22 * PX, 0);
    const lArm = makeMcBox(2, 12, 2, 40, 16, 64, 32, mat);
    lArm.position.y = -4 * PX;
    lArmPivot.add(lArm);
    lArmPivot.rotation.x = -Math.PI * 0.42;

    const rLeg = makeMcBox(2, 12, 2, 0, 16, 64, 32, mat);
    rLeg.position.set(-2 * PX, 6 * PX, 0);
    const lLeg = makeMcBox(2, 12, 2, 0, 16, 64, 32, mat);
    lLeg.position.set(2 * PX, 6 * PX, 0);

    model.add(head, torso, rArmPivot, lArmPivot, rLeg, lLeg);
    g.userData = { bodyMat: mat };
    return g;
  }

  // 7. PvP Melee Duel Opponent (Iron Armored Fighter + Iron Sword)
  if (arenaType === 'pvp_duel_melee' || type.includes('player') || type.includes('vindicator') || type.includes('pillager')) {
    return buildHumanoid('entity/zombie/zombie.png', 0xcbd5e1, {
      zombieArms: false,
      ironArmor: true,
      heldItem: 'iron_sword',
    });
  }

  // 8. Zombie (64x64 exact Mojang ZombieModel)
  if (type.includes('zombie')) {
    return buildHumanoid('entity/zombie/zombie.png', 0x4f8342, {
      zombieArms: true,
      ironArmor: false,
      heldItem: '',
    });
  }

  // 9. Cod (32x32 exact CodModel)
  if (type.includes('cod') || type.includes('salmon') || type.includes('fish')) {
    const g = new THREE.Group();
    const mat = makeEntityMaterial('entity/fish/cod.png', 0xb59b78);
    const body = makeMcBox(2, 4, 7, 0, 0, 32, 32, mat);
    body.position.set(0, 3 * PX, 0);
    const head = makeMcBox(2, 4, 3, 11, 0, 32, 32, mat);
    head.position.set(0, 3 * PX, 5 * PX);
    const tail = makeMcBox(0.5, 4, 4, 22, 3, 32, 32, mat);
    tail.position.set(0, 3 * PX, -5.5 * PX);
    g.add(body, head, tail);
    g.userData = { isPassive: true };
    return g;
  }

  // 10. Squid (64x32 exact SquidModel with 8 tentacles)
  if (type.includes('squid')) {
    const g = new THREE.Group();
    const mat = makeEntityMaterial('entity/squid/squid.png', 0x2a4066);
    const body = makeMcBox(12, 16, 12, 0, 0, 64, 32, mat);
    body.position.y = 14 * PX;
    g.add(body);
    for (let i = 0; i < 8; i++) {
      const ang = (i / 8) * Math.PI * 2;
      const tent = makeMcBox(2, 14, 2, 48, 0, 64, 32, mat);
      tent.position.set(Math.cos(ang) * 4 * PX, 3 * PX, Math.sin(ang) * 4 * PX);
      g.add(tent);
    }
    g.userData = { isPassive: true };
    return g;
  }

  // 11. Dolphin (64x64 exact DolphinModel)
  if (type.includes('dolphin')) {
    const g = new THREE.Group();
    const mat = makeEntityMaterial('entity/dolphin.png', 0x9db4c8);
    const body = makeMcBox(8, 7, 13, 22, 0, 64, 64, mat);
    body.position.set(0, 5 * PX, 0);
    const head = makeMcBox(8, 7, 6, 0, 0, 64, 64, mat);
    head.position.set(0, 5 * PX, 9.5 * PX);
    const nose = makeMcBox(4, 2, 4, 0, 13, 64, 64, mat);
    nose.position.set(0, 3 * PX, 14.5 * PX);
    const tail = makeMcBox(4, 5, 11, 0, 19, 64, 64, mat);
    tail.position.set(0, 5 * PX, -12 * PX);
    const fin = makeMcBox(1, 4, 5, 51, 0, 64, 64, mat);
    fin.position.set(0, 10 * PX, -1 * PX);
    fin.rotation.x = -0.35;
    g.add(body, head, nose, tail, fin);
    g.userData = { isPassive: true };
    return g;
  }

  // Neutral fallback
  const g = new THREE.Group();
  const neutral = new THREE.Mesh(
    new THREE.BoxGeometry(0.45, 0.45, 0.45),
    new THREE.MeshLambertMaterial({ color: 0x94a3b8 })
  );
  neutral.position.y = 0.25;
  g.add(neutral);
  g.userData = { bodyMat: neutral.material };
  return g;
}
