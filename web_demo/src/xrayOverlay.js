/**
 * Optional 3D X-Ray overlay (aim vector, entity radar links, semantic voxel volume).
 * Tucked behind the collapsed-by-default "Neural Inspector / X-Ray" toggle.
 */
import * as THREE from 'three';

export class XRayOverlay {
  constructor(scene) {
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);

    // 1. Aim ray line
    const aimGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, 5)
    ]);
    const aimMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 });
    this.aimLine = new THREE.Line(aimGeo, aimMat);
    this.group.add(this.aimLine);

    // 2. 15x15x15 semantic voxel perception volume wireframe
    const boxGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(15, 15, 15));
    const boxMat = new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.25 });
    this.voxelBox = new THREE.LineSegments(boxGeo, boxMat);
    this.group.add(this.voxelBox);

    // 3. Entity radar lines (dynamic pool)
    this.radarGroup = new THREE.Group();
    this.group.add(this.radarGroup);
  }

  setVisible(visible) {
    this.group.visible = Boolean(visible);
  }

  update(primaryEntity, entities, telemetryFrame) {
    if (!this.group.visible || !primaryEntity) return;

    const eyeY = primaryEntity.pos.y + (primaryEntity.height ? primaryEntity.height * 0.9 : 1.62);
    const origin = new THREE.Vector3(primaryEntity.pos.x, eyeY, primaryEntity.pos.z);

    // Compute look direction from viewer yaw/pitch (+ optional aimDelta nudge)
    const yaw = primaryEntity.yaw || 0;
    const pitch = primaryEntity.pitch || 0;
    const dir = new THREE.Vector3(
      -Math.sin(yaw) * Math.cos(pitch),
      Math.sin(pitch),
      -Math.cos(yaw) * Math.cos(pitch)
    ).normalize();

    const target = origin.clone().addScaledVector(dir, 6.0);
    const posAttr = this.aimLine.geometry.getAttribute('position');
    posAttr.setXYZ(0, origin.x, origin.y, origin.z);
    posAttr.setXYZ(1, target.x, target.y, target.z);
    posAttr.needsUpdate = true;

    // Position 15x15x15 perception wireframe centered on primary entity
    this.voxelBox.position.set(
      Math.floor(primaryEntity.pos.x) + 0.5,
      Math.floor(primaryEntity.pos.y) + 1.5,
      Math.floor(primaryEntity.pos.z) + 0.5
    );

    // Rebuild entity radar lines to nearby entities
    while (this.radarGroup.children.length > 0) {
      const child = this.radarGroup.children.pop();
      child.geometry.dispose();
      child.material.dispose();
    }

    if (entities) {
      for (const ent of entities.values()) {
        if (ent.id === primaryEntity.id) continue;
        const ePos = new THREE.Vector3(ent.pos.x, ent.pos.y + (ent.height || 1.0) * 0.5, ent.pos.z);
        if (origin.distanceTo(ePos) > 24) continue;
        const geo = new THREE.BufferGeometry().setFromPoints([origin, ePos]);
        const isHostile = ['zombie', 'skeleton', 'creeper', 'spider', 'enderman', 'blaze', 'wither_skeleton'].includes(ent.name);
        const mat = new THREE.LineBasicMaterial({
          color: isHostile ? 0xf87171 : 0xfbbf24,
          transparent: true,
          opacity: 0.65
        });
        this.radarGroup.add(new THREE.Line(geo, mat));
      }
    }

    // Slightly brighten voxel box when tool_gate is active in sidecar
    const gate = telemetryFrame?.sys1?.toolGate ?? 0;
    this.voxelBox.material.opacity = gate > 0.5 ? 0.5 : 0.22;
  }
}
