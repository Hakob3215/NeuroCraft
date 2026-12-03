/**
 * NeuroCraft Real Minecraft 1.20.4 360° Turntable Showcase Player
 *
 * Plays hardware-decoded 4x4 16-angle 360° Orbit MP4 + 720p 1st-person POV MP4
 * captured directly from the Mojang 1.20.4 Fabric client, synced to live Neural Inspector telemetry.
 */

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

class TurntableShowcaseApp {
  constructor() {
    this.canvas = document.getElementById('stage-canvas');
    this.ctx = this.canvas.getContext('2d');
    this.orbitVideo = document.getElementById('orbit-video');
    this.povVideo = document.getElementById('pov-video');

    this.episodeSelect = document.getElementById('episode-select');
    this.tierTabs = Array.from(document.querySelectorAll('.tier-tab'));
    this.badgeTier = document.getElementById('badge-tier');
    this.badgeSummary = document.getElementById('badge-summary');
    this.dragHint = document.getElementById('drag-hint');

    this.playPauseBtn = document.getElementById('play-pause-btn');
    this.speedSelect = document.getElementById('speed-select');
    this.scrubber = document.getElementById('timeline-scrubber');
    this.timeDisplay = document.getElementById('time-display');
    this.orbitLeftBtn = document.getElementById('orbit-left-btn');
    this.orbitRightBtn = document.getElementById('orbit-right-btn');
    this.angleReadout = document.getElementById('angle-readout');
    this.povToggleBtn = document.getElementById('pov-toggle-btn');

    this.inspectorToggle = document.getElementById('inspector-toggle');
    this.inspectorDrawer = document.getElementById('inspector-drawer');
    this.inspGoal = document.getElementById('insp-goal');
    this.inspTool = document.getElementById('insp-tool');
    this.inspThought = document.getElementById('insp-thought');
    this.inspValue = document.getElementById('insp-value');
    this.inspGate = document.getElementById('insp-gate');
    this.inspAim = document.getElementById('insp-aim');
    this.inspAction = document.getElementById('insp-action');
    this.inspMeta = document.getElementById('insp-meta');

    this.manifest = null;
    this.allEpisodes = [];
    this.filteredEpisodes = [];
    this.activeTier = 'all';
    this.activeEpisode = null;

    this.gridCols = 4;
    this.gridAngles = 16;
    this.tileW = 640;
    this.tileH = 360;

    this.angleIndex = 2; // Start at an attractive isometric diagonal (45°)
    this.povMode = false;
    this.playing = true;
    this.speed = 1.0;
    this.isScrubbing = false;
    this.inspectorOpen = false;
    this.telemetryFrames = [];

    this._bindEvents();
    this._renderLoop();
    this._loadManifest();
  }

  _activeVideo() {
    return this.povMode ? this.povVideo : this.orbitVideo;
  }

  _bindEvents() {
    // Tier tabs
    for (const tab of this.tierTabs) {
      tab.addEventListener('click', () => {
        this.activeTier = tab.dataset.tier || 'all';
        for (const t of this.tierTabs) {
          t.classList.toggle('active', t === tab);
        }
        this._populateEpisodeSelect(true);
      });
    }

    this.episodeSelect.addEventListener('change', () => {
      const idx = Number(this.episodeSelect.value);
      if (this.filteredEpisodes[idx]) {
        this._selectEpisode(this.filteredEpisodes[idx]);
      }
    });

    // Play / Pause & Speed
    this.playPauseBtn.addEventListener('click', () => this.togglePlay());
    this.speedSelect.addEventListener('change', () => {
      this.speed = parseFloat(this.speedSelect.value) || 1.0;
      this.orbitVideo.playbackRate = this.speed;
      this.povVideo.playbackRate = this.speed;
    });

    // Scrubber
    this.scrubber.addEventListener('pointerdown', () => { this.isScrubbing = true; });
    this.scrubber.addEventListener('input', () => {
      const t = parseFloat(this.scrubber.value) || 0;
      this.orbitVideo.currentTime = t;
      this.povVideo.currentTime = t;
      this._updateTelemetryHud(t);
    });
    this.scrubber.addEventListener('change', () => {
      this.isScrubbing = false;
    });

    // Orbit buttons
    this.orbitLeftBtn.addEventListener('click', () => this._stepAngle(-1));
    this.orbitRightBtn.addEventListener('click', () => this._stepAngle(1));

    // Agent POV toggle
    this.povToggleBtn.addEventListener('click', () => this.togglePov());

    // Neural Inspector toggle (collapsed by default)
    this.inspectorToggle.addEventListener('click', () => {
      this.inspectorOpen = !this.inspectorOpen;
      this.inspectorDrawer.classList.toggle('open', this.inspectorOpen);
      this.inspectorToggle.classList.toggle('active', this.inspectorOpen);
      this.inspectorToggle.setAttribute('aria-expanded', String(this.inspectorOpen));
      if (this.inspectorOpen) {
        this._updateTelemetryHud(this._activeVideo().currentTime || 0);
      }
    });

    // Smooth horizontal drag-to-orbit on canvas
    let dragging = false;
    let dragStartX = 0;
    let dragAccum = 0;
    const pxPerStep = 28;

    this.canvas.addEventListener('pointerdown', (e) => {
      if (this.povMode) return;
      dragging = true;
      dragStartX = e.clientX;
      dragAccum = 0;
      this.canvas.classList.add('dragging');
      this.dragHint.classList.add('hidden');
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!dragging || this.povMode) return;
      const dx = e.clientX - dragStartX;
      dragStartX = e.clientX;
      dragAccum += dx;
      while (Math.abs(dragAccum) >= pxPerStep) {
        if (dragAccum > 0) {
          this._stepAngle(1);
          dragAccum -= pxPerStep;
        } else {
          this._stepAngle(-1);
          dragAccum += pxPerStep;
        }
      }
    });

    const endDrag = () => {
      dragging = false;
      this.canvas.classList.remove('dragging');
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlay();
      } else if (e.code === 'ArrowLeft') {
        this._stepAngle(-1);
      } else if (e.code === 'ArrowRight') {
        this._stepAngle(1);
      } else if (e.code === 'KeyV') {
        this.togglePov();
      }
    });
  }

  _stepAngle(delta) {
    if (this.povMode) {
      this.togglePov(false);
    }
    this.angleIndex = ((this.angleIndex + delta) % this.gridAngles + this.gridAngles) % this.gridAngles;
    const deg = Math.round((this.angleIndex * 360) / this.gridAngles);
    this.angleReadout.textContent = `${deg}°`;
  }

  async togglePov(forcePov = null) {
    const nextPov = forcePov === null ? !this.povMode : Boolean(forcePov);
    if (nextPov === this.povMode) return;

    const fromVid = this._activeVideo();
    const toVid = nextPov ? this.povVideo : this.orbitVideo;
    const syncTime = fromVid.currentTime || 0;

    fromVid.pause();
    this.povMode = nextPov;
    this.povToggleBtn.classList.toggle('active', this.povMode);
    this.canvas.classList.toggle('pov-mode', this.povMode);
    this.angleReadout.textContent = this.povMode ? 'POV' : `${Math.round((this.angleIndex * 360) / this.gridAngles)}°`;

    toVid.currentTime = syncTime;
    toVid.playbackRate = this.speed;
    if (this.playing) {
      try {
        await toVid.play();
      } catch {
        // Ignore autoplay promise rejection
      }
    }
  }

  async togglePlay() {
    const vid = this._activeVideo();
    if (this.playing) {
      this.playing = false;
      this.orbitVideo.pause();
      this.povVideo.pause();
    } else {
      this.playing = true;
      vid.playbackRate = this.speed;
      try {
        await vid.play();
      } catch {
        // Ignore autoplay promise rejection
      }
    }
    this.playPauseBtn.textContent = this.playing ? '❚❚ Pause' : '▶ Play';
  }

  async _loadManifest() {
    try {
      const res = await fetch('./videos/manifest.json');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.manifest = await res.json();
      this.gridCols = this.manifest.grid?.cols || 4;
      this.gridAngles = this.manifest.grid?.angles || 16;
      this.tileW = this.manifest.grid?.tileW || 640;
      this.tileH = this.manifest.grid?.tileH || 360;
      this.allEpisodes = Array.isArray(this.manifest.episodes) ? this.manifest.episodes : [];

      this._updateTierCounts();
      this._populateEpisodeSelect(true);
    } catch (err) {
      console.error('[TurntableShowcase] Failed to load videos/manifest.json:', err);
      this.badgeSummary.textContent = 'No rendered showcase videos found.';
    }
  }

  _updateTierCounts() {
    const counts = {
      all: this.allEpisodes.length,
      pass: this.allEpisodes.filter((e) => e.tier === 'pass').length,
      partial: this.allEpisodes.filter((e) => e.tier === 'partial').length,
      fail: this.allEpisodes.filter((e) => e.tier === 'fail').length
    };
    for (const tab of this.tierTabs) {
      const key = tab.dataset.tier || 'all';
      const label = key === 'all' ? 'All' : key === 'pass' ? 'Passing' : key === 'partial' ? 'In-Between' : 'Fails';
      tab.textContent = `${label} (${counts[key] ?? 0})`;
    }
  }

  _populateEpisodeSelect(autoLoadFirst) {
    this.filteredEpisodes = this.activeTier === 'all'
      ? this.allEpisodes
      : this.allEpisodes.filter((e) => e.tier === this.activeTier);

    this.episodeSelect.innerHTML = '';
    this.filteredEpisodes.forEach((ep, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      const tag = ep.tier === 'pass' ? 'PASS' : ep.tier === 'partial' ? 'PARTIAL' : 'FAIL';
      opt.textContent = `[${tag}] ${ep.title} (${ep.durationSec.toFixed(1)}s)`;
      this.episodeSelect.appendChild(opt);
    });

    if (autoLoadFirst && this.filteredEpisodes.length > 0) {
      this._selectEpisode(this.filteredEpisodes[0]);
    }
  }

  async _selectEpisode(ep) {
    this.activeEpisode = ep;
    this.telemetryFrames = [];

    const tierLabel = ep.tier === 'pass' ? 'PASS' : ep.tier === 'partial' ? 'IN-BETWEEN' : 'FAIL';
    this.badgeTier.textContent = tierLabel;
    this.badgeTier.className = `badge-tier ${ep.tier}`;
    this.badgeSummary.textContent = `${ep.title} · ${ep.cameraMode === 'follow' ? 'Follow 360°' : 'Arena Isometric 360°'} · ${ep.summary || ''}`;

    this.orbitVideo.pause();
    this.povVideo.pause();
    this.orbitVideo.src = `./videos/${ep.orbitVideo}`;
    this.povVideo.src = `./videos/${ep.povVideo}`;
    this.orbitVideo.load();
    this.povVideo.load();

    this.scrubber.max = String(Math.max(0.5, ep.durationSec || 5));
    this.scrubber.value = '0';
    this.timeDisplay.textContent = `0:00 / ${formatTime(ep.durationSec || 0)}`;

    // Load optional telemetry JSON cleanly
    if (ep.telemetry) {
      try {
        const res = await fetch(`./videos/${ep.telemetry}`);
        if (res.ok) {
          const data = await res.json();
          this.telemetryFrames = Array.isArray(data.frames) ? data.frames : [];
        }
      } catch {
        // Telemetry is optional
      }
    }

    const active = this._activeVideo();
    active.playbackRate = this.speed;
    this.playing = true;
    this.playPauseBtn.textContent = '❚❚ Pause';
    try {
      await active.play();
    } catch {
      // Autoplay might wait for gesture in strict browsers; first frame still renders cleanly
    }
    this._updateTelemetryHud(0);
  }

  _findTelemetryFrame(timeSec) {
    const frames = this.telemetryFrames;
    if (frames.length === 0) return null;
    let lo = 0;
    let hi = frames.length - 1;
    let best = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if ((frames[mid].t || 0) <= timeSec) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return frames[best];
  }

  _updateTelemetryHud(timeSec) {
    const deg = this.povMode ? 'POV' : `${Math.round((this.angleIndex * 360) / this.gridAngles)}°`;
    const tick = Math.floor(timeSec * 20);
    this.inspMeta.textContent = `Tick ${tick} • Camera ${deg}`;

    if (!this.inspectorOpen) return;
    const fr = this._findTelemetryFrame(timeSec);
    if (!fr) {
      this.inspGoal.textContent = this.activeEpisode?.title || '—';
      this.inspTool.textContent = 'none';
      this.inspThought.textContent = 'Telemetry frame unavailable for this clip.';
      return;
    }
    const s2 = fr.sys2 || {};
    const s1 = fr.sys1 || {};
    this.inspGoal.textContent = s2.goal || '—';
    this.inspTool.textContent = s2.toolCall || 'none';
    this.inspThought.textContent = s2.thought || '—';
    this.inspValue.textContent = typeof s1.value === 'number' ? s1.value.toFixed(3) : '—';
    this.inspGate.textContent = typeof s1.toolGate === 'number' ? `${(s1.toolGate * 100).toFixed(0)}%` : '—';
    const dy = typeof s1.aimDeltaYaw === 'number' ? s1.aimDeltaYaw.toFixed(1) : '0.0';
    const dp = typeof s1.aimDeltaPitch === 'number' ? s1.aimDeltaPitch.toFixed(1) : '0.0';
    this.inspAim.textContent = `Δyaw ${dy}°  Δpitch ${dp}°`;
    this.inspAction.textContent = Array.isArray(s1.actions) && s1.actions.length > 0
      ? s1.actions.join(', ')
      : 'idle';
  }

  _renderLoop() {
    requestAnimationFrame(() => this._renderLoop());
    const vid = this._activeVideo();

    if (vid.readyState >= 2) {
      if (this.povMode) {
        if (this.canvas.width !== 1280 || this.canvas.height !== 720) {
          this.canvas.width = 1280;
          this.canvas.height = 720;
        }
        this.ctx.drawImage(vid, 0, 0, this.canvas.width, this.canvas.height);
      } else {
        if (this.canvas.width !== 1280 || this.canvas.height !== 720) {
          this.canvas.width = 1280;
          this.canvas.height = 720;
        }
        const col = this.angleIndex % this.gridCols;
        const row = Math.floor(this.angleIndex / this.gridCols);
        const sx = col * this.tileW;
        const sy = row * this.tileH;
        this.ctx.drawImage(
          vid,
          sx, sy, this.tileW, this.tileH,
          0, 0, this.canvas.width, this.canvas.height
        );
      }

      const dur = vid.duration && Number.isFinite(vid.duration) ? vid.duration : (this.activeEpisode?.durationSec || 0);
      const cur = vid.currentTime || 0;
      if (!this.isScrubbing && dur > 0) {
        this.scrubber.max = String(dur);
        this.scrubber.value = String(cur);
      }
      this.timeDisplay.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
      this._updateTelemetryHud(cur);
    }
  }
}

window.__neurocraftTurntable = new TurntableShowcaseApp();
