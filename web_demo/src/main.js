import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

// prismarine-viewer/viewer/lib/entity/Entity.js reads global THREE
globalThis.THREE = THREE;

import { Viewer } from 'prismarine-viewer/viewer/lib/viewer.js';
import { McprPlayer } from './mcprPlayer.js';
import { TelemetrySidecar } from './sidecar.js';
import { XRayOverlay } from './xrayOverlay.js';

function formatTime(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

class ShowcaseApp {
  constructor() {
    this.canvasHost = document.getElementById('viewport');
    this.scenarioSelect = document.getElementById('scenario-select');
    this.openFileBtn = document.getElementById('open-file-btn');
    this.fileInput = document.getElementById('file-input');
    this.inspectorToggle = document.getElementById('inspector-toggle');
    this.inspectorDrawer = document.getElementById('inspector-drawer');
    this.dropOverlay = document.getElementById('drop-overlay');
    this.statusBadge = document.getElementById('status-badge');

    this.playPauseBtn = document.getElementById('play-pause-btn');
    this.speedSelect = document.getElementById('speed-select');
    this.scrubber = document.getElementById('timeline-scrubber');
    this.timeDisplay = document.getElementById('time-display');
    this.camButtons = Array.from(document.querySelectorAll('[data-cam]'));

    // Neural Inspector fields
    this.inspSidecarBadge = document.getElementById('insp-sidecar-badge');
    this.inspGoal = document.getElementById('insp-goal');
    this.inspThought = document.getElementById('insp-thought');
    this.inspTool = document.getElementById('insp-tool');
    this.inspValue = document.getElementById('insp-value');
    this.inspGate = document.getElementById('insp-gate');
    this.inspAim = document.getElementById('insp-aim');
    this.inspAction = document.getElementById('insp-action');
    this.inspMeta = document.getElementById('insp-meta');

    // Three.js WebGLRenderer + prismarine-viewer Viewer
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.canvasHost.appendChild(this.renderer.domElement);

    this.viewer = new Viewer(this.renderer);
    // Warm daylight Minecraft sky & subtle distance fog
    this.viewer.scene.background = new THREE.Color(0x88b8f2);
    this.viewer.scene.fog = new THREE.Fog(0x88b8f2, 90, 220);

    // OrbitControls for Free-Cam & Follow modes
    this.controls = new OrbitControls(this.viewer.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 160;
    this.controls.minDistance = 2;

    this.player = new McprPlayer(this.viewer);
    this.xray = new XRayOverlay(this.viewer.scene);
    this.sidecar = null;
    this.manifest = [];

    this.cameraMode = 'follow'; // 'free' | 'follow' | 'pov'
    this.inspectorOpen = false;
    this.isScrubbing = false;
    this.keysDown = new Set();
    this.lastFollowPos = new THREE.Vector3();
    this.hasInitializedCamera = false;
    this.lastFrameTs = performance.now();

    this.player.onStateChange = (snap) => this._onPlayerState(snap);

    this._bindEvents();
    this._animate();
    this._loadManifest();
  }

  _bindEvents() {
    window.addEventListener('resize', () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      this.viewer.camera.aspect = w / h;
      this.viewer.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    });

    this.scenarioSelect.addEventListener('change', () => {
      const idx = Number(this.scenarioSelect.value);
      if (this.manifest[idx]) {
        this._loadScenario(this.manifest[idx]);
      }
    });

    this.openFileBtn.addEventListener('click', () => this.fileInput.click());
    this.fileInput.addEventListener('change', async (e) => {
      const files = Array.from(e.target.files || []);
      if (files.length > 0) {
        await this._loadDroppedFiles(files);
      }
      this.fileInput.value = '';
    });

    // Drag & drop anywhere on window
    let dragDepth = 0;
    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragDepth++;
      this.dropOverlay.classList.add('visible');
    });
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
    });
    window.addEventListener('dragleave', () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) this.dropOverlay.classList.remove('visible');
    });
    window.addEventListener('drop', async (e) => {
      e.preventDefault();
      dragDepth = 0;
      this.dropOverlay.classList.remove('visible');
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length > 0) {
        await this._loadDroppedFiles(files);
      }
    });

    // Playback controls
    this.playPauseBtn.addEventListener('click', () => this.togglePlay());
    this.speedSelect.addEventListener('change', () => {
      this.player.speed = parseFloat(this.speedSelect.value) || 1.0;
    });

    this.scrubber.addEventListener('pointerdown', () => { this.isScrubbing = true; });
    this.scrubber.addEventListener('input', () => {
      const ms = Number(this.scrubber.value);
      this.player.seek(ms);
    });
    this.scrubber.addEventListener('change', () => {
      this.isScrubbing = false;
      this.player.seek(Number(this.scrubber.value));
    });

    // Camera mode pills
    for (const btn of this.camButtons) {
      btn.addEventListener('click', () => {
        this.setCameraMode(btn.dataset.cam);
      });
    }

    // Collapsed-by-default Neural Inspector / X-Ray toggle
    this.inspectorToggle.addEventListener('click', () => {
      this.inspectorOpen = !this.inspectorOpen;
      this.inspectorDrawer.classList.toggle('open', this.inspectorOpen);
      this.inspectorToggle.classList.toggle('active', this.inspectorOpen);
      this.inspectorToggle.setAttribute('aria-expanded', String(this.inspectorOpen));
      this.xray.setVisible(this.inspectorOpen);
      this._updateInspector(this.player.getSnapshot());
    });

    // Keyboard shortcuts (Space play/pause, WASD + Space/Shift fly in Free-Cam, 1/2/3 camera modes)
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      const code = e.code;
      this.keysDown.add(code);
      if (code === 'Space' && this.cameraMode !== 'free') {
        e.preventDefault();
        this.togglePlay();
      } else if (code === 'KeyP') {
        this.togglePlay();
      } else if (code === 'Digit1') {
        this.setCameraMode('free');
      } else if (code === 'Digit2') {
        this.setCameraMode('follow');
      } else if (code === 'Digit3') {
        this.setCameraMode('pov');
      }
    });
    window.addEventListener('keyup', (e) => {
      this.keysDown.delete(e.code);
    });
  }

  setCameraMode(mode) {
    this.cameraMode = mode;
    for (const btn of this.camButtons) {
      btn.classList.toggle('active', btn.dataset.cam === mode);
    }
    this.controls.enabled = mode !== 'pov';
    if (mode === 'follow') {
      const ent = this.player.getPrimaryEntity();
      if (ent) {
        this.lastFollowPos.set(ent.pos.x, ent.pos.y + 1.2, ent.pos.z);
        this.controls.target.copy(this.lastFollowPos);
      }
    }
  }

  togglePlay() {
    if (this.player.currentTimeMs >= this.player.durationMs && this.player.durationMs > 0) {
      this.player.seek(0);
    }
    this.player.playing = !this.player.playing;
    this._updatePlayButton();
  }

  _updatePlayButton() {
    this.playPauseBtn.textContent = this.player.playing ? '❚❚ Pause' : '▶ Play';
  }

  _setStatus(text, isError = false) {
    this.statusBadge.textContent = text;
    this.statusBadge.classList.toggle('error', isError);
    this.statusBadge.classList.toggle('visible', Boolean(text));
  }

  async _loadManifest() {
    try {
      const res = await fetch('./replays/manifest.json');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      this.manifest = Array.isArray(data.replays) ? data.replays : [];
      this.scenarioSelect.innerHTML = '';
      this.manifest.forEach((item, idx) => {
        const opt = document.createElement('option');
        opt.value = String(idx);
        opt.textContent = item.title || item.file;
        this.scenarioSelect.appendChild(opt);
      });
      if (this.manifest.length > 0) {
        await this._loadScenario(this.manifest[0]);
      } else {
        this._setStatus('Drop any Minecraft 1.20.4 .mcpr file to begin');
      }
    } catch (err) {
      console.warn('[ShowcaseApp] No bundled manifest.json found:', err);
      this._setStatus('Drop any Minecraft 1.20.4 .mcpr file to begin');
    }
  }

  async _loadScenario(item) {
    try {
      this._setStatus(`Loading ${item.title || item.file}...`);
      const mcprRes = await fetch(`./replays/${item.file}`);
      if (!mcprRes.ok) throw new Error(`Failed to fetch ${item.file} (${mcprRes.status})`);
      const mcprBuf = await mcprRes.arrayBuffer();

      // Load optional sidecar in parallel (missing sidecar returns null cleanly)
      const sidecarPromise = item.sidecar
        ? TelemetrySidecar.tryFetch(`./replays/${item.sidecar}`)
        : Promise.resolve(null);

      const [info, sidecar] = await Promise.all([
        this.player.loadBuffer(mcprBuf),
        sidecarPromise
      ]);

      this.sidecar = sidecar;
      this._onReplayLoaded(item.title || item.file, info);
    } catch (err) {
      console.error('[ShowcaseApp] Failed to load scenario:', err);
      this._setStatus(`Error: ${err.message}`, true);
    }
  }

  async _loadDroppedFiles(files) {
    const mcprFile = files.find((f) => f.name.toLowerCase().endsWith('.mcpr'));
    const sidecarFile = files.find((f) =>
      f.name.toLowerCase().endsWith('.telemetry.json.gz') ||
      f.name.toLowerCase().endsWith('.telemetry.json') ||
      f.name.toLowerCase().endsWith('.json.gz')
    );

    if (!mcprFile && sidecarFile) {
      // Attach sidecar to currently loaded replay
      try {
        this.sidecar = await TelemetrySidecar.fromBuffer(await sidecarFile.arrayBuffer());
        this._updateInspector(this.player.getSnapshot());
        this._setStatus(`Attached telemetry sidecar: ${sidecarFile.name}`);
      } catch (err) {
        this._setStatus(`Sidecar error: ${err.message}`, true);
      }
      return;
    }

    if (!mcprFile) {
      this._setStatus('Please select or drop a .mcpr ReplayMod file', true);
      return;
    }

    try {
      this._setStatus(`Decoding ${mcprFile.name}...`);
      const info = await this.player.loadBuffer(await mcprFile.arrayBuffer());
      this.sidecar = sidecarFile
        ? await TelemetrySidecar.fromBuffer(await sidecarFile.arrayBuffer())
        : null;
      this._onReplayLoaded(mcprFile.name, info);
    } catch (err) {
      console.error('[ShowcaseApp] Failed to load local .mcpr:', err);
      this._setStatus(`Invalid .mcpr: ${err.message}`, true);
    }
  }

  _onReplayLoaded(label, info) {
    this.scrubber.max = String(Math.max(1, Math.round(info.durationMs)));
    this.scrubber.value = '0';
    this.hasInitializedCamera = false;

    // Position camera nicely on primary entity or world origin
    const ent = this.player.getPrimaryEntity();
    if (ent) {
      this.lastFollowPos.set(ent.pos.x, ent.pos.y + 1.4, ent.pos.z);
      this.viewer.camera.position.set(ent.pos.x + 8, ent.pos.y + 6.5, ent.pos.z + 9);
      this.controls.target.copy(this.lastFollowPos);
      this.controls.update();
      this.hasInitializedCamera = true;
    } else {
      this.viewer.camera.position.set(10, 74, 12);
      this.controls.target.set(0, 65, 0);
      this.controls.update();
    }

    this.player.playing = true;
    this._updatePlayButton();
    this._onPlayerState(this.player.getSnapshot());
    this._setStatus(`${label} • MC ${info.version} • ${info.chunkCount} chunks`);
  }

  _onPlayerState(snap) {
    if (!this.isScrubbing) {
      this.scrubber.value = String(Math.round(snap.currentTimeMs));
    }
    this.timeDisplay.textContent = `${formatTime(snap.currentTimeMs)} / ${formatTime(snap.durationMs)}`;
    this._updatePlayButton();
    if (this.inspectorOpen) {
      this._updateInspector(snap);
    }
  }

  _updateInspector(snap) {
    const hasSidecar = Boolean(this.sidecar);
    this.inspSidecarBadge.textContent = hasSidecar ? 'Telemetry Synced' : 'No Sidecar (.mcpr only)';
    this.inspSidecarBadge.classList.toggle('synced', hasSidecar);

    const frame = hasSidecar ? this.sidecar.getFrameAt(snap.currentTimeMs) : null;
    if (!frame) {
      this.inspGoal.textContent = '—';
      this.inspThought.textContent = 'Plain .mcpr replay active. Drop a paired .telemetry.json.gz sidecar to inspect System 2 / System 1 internals.';
      this.inspTool.textContent = '—';
      this.inspValue.textContent = '—';
      this.inspGate.textContent = '—';
      this.inspAim.textContent = '—';
      this.inspAction.textContent = '—';
    } else {
      const s2 = frame.sys2 || {};
      const s1 = frame.sys1 || {};
      this.inspGoal.textContent = s2.goal || '—';
      this.inspThought.textContent = s2.thought || '—';
      this.inspTool.textContent = s2.toolCall || 'none';
      this.inspValue.textContent = typeof s1.value === 'number' ? s1.value.toFixed(3) : '—';
      this.inspGate.textContent = typeof s1.toolGate === 'number' ? `${(s1.toolGate * 100).toFixed(0)}%` : '—';
      const dy = typeof s1.aimDeltaYaw === 'number' ? s1.aimDeltaYaw.toFixed(1) : '0.0';
      const dp = typeof s1.aimDeltaPitch === 'number' ? s1.aimDeltaPitch.toFixed(1) : '0.0';
      this.inspAim.textContent = `Δyaw ${dy}°  Δpitch ${dp}°`;
      this.inspAction.textContent = Array.isArray(s1.actions) && s1.actions.length > 0
        ? s1.actions.join(', ')
        : 'idle';
    }

    this.inspMeta.textContent = `Tick ${snap.tick} • ${snap.entityCount} entities • ${snap.chunkCount} chunks`;
    this.xray.update(snap.primaryEntity, snap.entities, frame);
  }

  _updateCamera(dt) {
    const ent = this.player.getPrimaryEntity();

    if (this.cameraMode === 'free') {
      // WASD + Space/Shift fly movement in Free-Cam
      const flySpeed = 12 * dt;
      const forward = new THREE.Vector3();
      this.viewer.camera.getWorldDirection(forward);
      forward.y = 0;
      if (forward.lengthSq() > 1e-6) forward.normalize();
      const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();
      const delta = new THREE.Vector3();

      if (this.keysDown.has('KeyW')) delta.addScaledVector(forward, flySpeed);
      if (this.keysDown.has('KeyS')) delta.addScaledVector(forward, -flySpeed);
      if (this.keysDown.has('KeyD')) delta.addScaledVector(right, flySpeed);
      if (this.keysDown.has('KeyA')) delta.addScaledVector(right, -flySpeed);
      if (this.keysDown.has('Space')) delta.y += flySpeed;
      if (this.keysDown.has('ShiftLeft') || this.keysDown.has('ShiftRight')) delta.y -= flySpeed;

      if (delta.lengthSq() > 0) {
        this.viewer.camera.position.add(delta);
        this.controls.target.add(delta);
      }
      this.controls.update();
      return;
    }

    if (this.cameraMode === 'follow' && ent) {
      const desiredTarget = new THREE.Vector3(ent.pos.x, ent.pos.y + 1.35, ent.pos.z);
      if (!this.hasInitializedCamera) {
        this.lastFollowPos.copy(desiredTarget);
        this.controls.target.copy(desiredTarget);
        this.hasInitializedCamera = true;
      } else {
        const moveDelta = desiredTarget.clone().sub(this.lastFollowPos);
        this.viewer.camera.position.add(moveDelta);
        this.controls.target.add(moveDelta);
        this.lastFollowPos.copy(desiredTarget);
      }
      this.controls.update();
      return;
    }

    if (this.cameraMode === 'pov' && ent) {
      const eyeY = ent.pos.y + 1.62;
      this.viewer.camera.position.set(ent.pos.x, eyeY, ent.pos.z);
      this.viewer.camera.rotation.set(ent.pitch || 0, ent.yaw || 0, 0, 'ZYX');
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrameTs) / 1000);
    this.lastFrameTs = now;

    this.player.tick(dt);
    this.viewer.update();
    this._updateCamera(dt);

    if (this.inspectorOpen) {
      const snap = this.player.getSnapshot();
      const frame = this.sidecar ? this.sidecar.getFrameAt(snap.currentTimeMs) : null;
      this.xray.update(snap.primaryEntity, snap.entities, frame);
    }

    this.renderer.render(this.viewer.scene, this.viewer.camera);
  }
}

window.__neurocraftApp = new ShowcaseApp();
