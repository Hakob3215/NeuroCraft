/**
 * NeuroCraft Real Minecraft 1.20.4 360° Turntable Showcase Player
 *
 * Plays hardware-decoded 2x2 4-angle native 720p HD Orbit MP4 (2560x1440) +
 * 720p 1st-person POV MP4 captured directly from the Mojang 1.20.4 Fabric client,
 * synced to live Neural Inspector telemetry.
 */

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

function formatCompassAngle(deg) {
  const norm = ((Math.round(deg) % 360) + 360) % 360;
  const dirs = [
    [45, 'NE'],
    [135, 'SE'],
    [225, 'SW'],
    [315, 'NW'],
    [0, 'N'],
    [90, 'E'],
    [180, 'S'],
    [270, 'W']
  ];
  const match = dirs.find(([a]) => a === norm);
  return match ? `${match[1]} ${norm}°` : `${norm}°`;
}

class TurntableShowcaseApp {
  constructor() {
    this.canvas = document.getElementById('stage-canvas');
    this.stageEl = this.canvas.closest('.stage');
    this.ctx = this.canvas.getContext('2d');
    this.orbitVideo = document.getElementById('orbit-video');
    this.povVideo = document.getElementById('pov-video');
    this.stageStatus = document.getElementById('stage-status');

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
    this.scaleToggleBtn = document.getElementById('scale-toggle-btn');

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

    this.gridCols = 2;
    this.gridRows = 2;
    this.gridAngles = 4;
    this.tileW = 1920;
    this.tileH = 1080;
    this.angleOffsetDeg = 45;

    this.angleIndex = 0;
    this.povMode = false;
    this.fitMode = false;
    this.playing = false;
    this.speed = 1.0;
    this.isScrubbing = false;
    this.inspectorOpen = false;
    this.telemetryFrames = [];
    this._loadSeq = 0;

    this._applyCanvasScale();
    this._syncAngleReadout();
    this._syncPlayButton();
    this._bindEvents();
    this._renderLoop();
    this._loadManifest();
  }

  _applyCanvasScale() {
    if (this.stageEl) {
      this.stageEl.classList.toggle('fit-mode', this.fitMode);
    }
    if (this.scaleToggleBtn) {
      this.scaleToggleBtn.classList.toggle('active', !this.fitMode);
      this.scaleToggleBtn.textContent = this.fitMode ? 'Fit' : '1:1 HD';
    }
    if (this.fitMode) {
      this.canvas.style.width = '';
      this.canvas.style.height = '';
      return;
    }
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const maxCssW = Math.max(320, window.innerWidth - 36);
    const maxCssH = Math.max(180, window.innerHeight - 152);
    const nativeW = this.tileW / dpr;
    const nativeH = this.tileH / dpr;
    const scale = Math.min(1, maxCssW / nativeW, maxCssH / nativeH);
    this.canvas.style.width = `${Math.round(nativeW * scale)}px`;
    this.canvas.style.height = `${Math.round(nativeH * scale)}px`;
  }

  toggleScaleMode() {
    this.fitMode = !this.fitMode;
    this._applyCanvasScale();
  }

  _activeVideo() {
    return this.povMode ? this.povVideo : this.orbitVideo;
  }

  _currentAngleLabel() {
    if (this.povMode) return 'POV';
    const deg = this.angleOffsetDeg + (this.angleIndex * 360) / this.gridAngles;
    return formatCompassAngle(deg);
  }

  _syncAngleReadout() {
    this.angleReadout.textContent = this._currentAngleLabel();
  }

  _syncPlayButton() {
    this.playPauseBtn.textContent = this.playing ? '❚❚ Pause' : '▶ Play';
  }

  _setStatus(text, isError = false) {
    if (!this.stageStatus) return;
    if (!text) {
      this.stageStatus.classList.add('hidden');
      this.stageStatus.classList.remove('error');
      return;
    }
    this.stageStatus.textContent = text;
    this.stageStatus.classList.remove('hidden');
    this.stageStatus.classList.toggle('error', isError);
  }

  _seekWhenReady(video, targetTime, loadSeq) {
    const applySeek = () => {
      if (loadSeq !== this._loadSeq) return;
      const dur = video.duration;
      const maxT = Number.isFinite(dur) && dur > 0.05 ? dur - 0.02 : targetTime;
      video.currentTime = Math.max(0, Math.min(targetTime, maxT));
    };
    if (video.readyState >= 1) {
      applySeek();
    } else {
      video.addEventListener('loadedmetadata', applySeek, { once: true });
    }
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

    // Keep UI play state synced with real HTML5 video state
    for (const vid of [this.orbitVideo, this.povVideo]) {
      vid.addEventListener('play', () => {
        if (vid === this._activeVideo()) {
          this.playing = true;
          this._syncPlayButton();
        }
      });
      vid.addEventListener('pause', () => {
        if (vid === this._activeVideo() && !this.isScrubbing) {
          this.playing = false;
          this._syncPlayButton();
        }
      });
      vid.addEventListener('error', () => {
        if (vid === this._activeVideo()) {
          this._setStatus('Unable to load video clip.', true);
        }
      });
    }

    // Scrubber with guaranteed release cleanup
    const endScrub = () => {
      this.isScrubbing = false;
    };
    this.scrubber.addEventListener('pointerdown', () => {
      this.isScrubbing = true;
    });
    this.scrubber.addEventListener('input', () => {
      const t = parseFloat(this.scrubber.value) || 0;
      const seq = this._loadSeq;
      this._seekWhenReady(this.orbitVideo, t, seq);
      this._seekWhenReady(this.povVideo, t, seq);
      this._updateTelemetryHud(t);
    });
    this.scrubber.addEventListener('change', endScrub);
    this.scrubber.addEventListener('pointerup', endScrub);
    this.scrubber.addEventListener('pointercancel', endScrub);
    window.addEventListener('pointerup', endScrub);

    // Orbit buttons
    this.orbitLeftBtn.addEventListener('click', () => this._stepAngle(-1));
    this.orbitRightBtn.addEventListener('click', () => this._stepAngle(1));

    // Agent POV & 1:1 Scale toggles
    this.povToggleBtn.addEventListener('click', () => this.togglePov());
    if (this.scaleToggleBtn) {
      this.scaleToggleBtn.addEventListener('click', () => this.toggleScaleMode());
    }
    window.addEventListener('resize', () => this._applyCanvasScale());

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
      const pxPerStep = this.gridAngles <= 8 ? 64 : 28;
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
      } else if (e.code === 'KeyF') {
        this.toggleScaleMode();
      }
    });
  }

  _stepAngle(delta) {
    if (this.povMode) {
      this.togglePov(false);
    }
    this.angleIndex = ((this.angleIndex + delta) % this.gridAngles + this.gridAngles) % this.gridAngles;
    this._syncAngleReadout();
    this._updateTelemetryHud(this._activeVideo().currentTime || 0);
  }

  async togglePov(forcePov = null) {
    const nextPov = forcePov === null ? !this.povMode : Boolean(forcePov);
    if (nextPov === this.povMode) return;

    const seq = this._loadSeq;
    const fromVid = this._activeVideo();
    const toVid = nextPov ? this.povVideo : this.orbitVideo;
    const syncTime = fromVid.currentTime || 0;
    const shouldPlay = this.playing;

    fromVid.pause();
    this.povMode = nextPov;
    this.povToggleBtn.classList.toggle('active', this.povMode);
    this.canvas.classList.toggle('pov-mode', this.povMode);
    this._syncAngleReadout();

    this._seekWhenReady(toVid, syncTime, seq);
    toVid.playbackRate = this.speed;
    if (shouldPlay) {
      try {
        await toVid.play();
        if (seq === this._loadSeq) {
          this.playing = true;
          this._syncPlayButton();
        }
      } catch {
        if (seq === this._loadSeq) {
          this.playing = false;
          this._syncPlayButton();
        }
      }
    }
  }

  async togglePlay() {
    const vid = this._activeVideo();
    if (this.playing && !vid.paused) {
      this.playing = false;
      this.orbitVideo.pause();
      this.povVideo.pause();
      this._syncPlayButton();
      return;
    }

    vid.playbackRate = this.speed;
    try {
      await vid.play();
      this.playing = true;
    } catch {
      this.playing = false;
    }
    this._syncPlayButton();
  }

  async _loadManifest() {
    try {
      const res = await fetch('./videos/manifest.json');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.manifest = await res.json();
      this.gridCols = this.manifest.grid?.cols || 2;
      this.gridRows = this.manifest.grid?.rows || 2;
      this.gridAngles = this.manifest.grid?.angles || 4;
      this.tileW = this.manifest.grid?.tileW || 1280;
      this.tileH = this.manifest.grid?.tileH || 720;
      this.angleOffsetDeg = typeof this.manifest.grid?.angleOffsetDeg === 'number'
        ? this.manifest.grid.angleOffsetDeg
        : 45;

      this.canvas.width = this.tileW;
      this.canvas.height = this.tileH;
      this._applyCanvasScale();
      this.angleIndex = 0;
      this._syncAngleReadout();

      this.allEpisodes = Array.isArray(this.manifest.episodes) ? this.manifest.episodes : [];
      this._updateTierCounts();
      this._populateEpisodeSelect(true);
    } catch (err) {
      console.error('[TurntableShowcase] Failed to load videos/manifest.json:', err);
      this.badgeSummary.textContent = 'No rendered showcase videos found.';
      this._setStatus('No showcase videos found in videos/manifest.json.', true);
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
    const seq = ++this._loadSeq;
    this.activeEpisode = ep;
    this.telemetryFrames = [];
    this.isScrubbing = false;

    const tierLabel = ep.tier === 'pass' ? 'PASS' : ep.tier === 'partial' ? 'IN-BETWEEN' : 'FAIL';
    this.badgeTier.textContent = tierLabel;
    this.badgeTier.className = `badge-tier ${ep.tier}`;
    this.badgeSummary.textContent = `${ep.title} · ${ep.cameraMode === 'follow' ? 'Follow 360°' : 'Arena Isometric 360°'} · ${ep.summary || ''}`;

    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this._setStatus(`Loading ${ep.title}...`);

    this.orbitVideo.pause();
    this.povVideo.pause();
    this.orbitVideo.src = `./videos/${ep.orbitVideo}`;
    this.povVideo.src = `./videos/${ep.povVideo}`;
    this.orbitVideo.load();
    this.povVideo.load();

    this.scrubber.max = String(Math.max(0.5, ep.durationSec || 5));
    this.scrubber.value = '0';
    this.timeDisplay.textContent = `0:00 / ${formatTime(ep.durationSec || 0)}`;
    this._updateTelemetryHud(0);

    // Load optional telemetry JSON cleanly with sequence guard
    if (ep.telemetry) {
      try {
        const res = await fetch(`./videos/${ep.telemetry}`);
        if (seq !== this._loadSeq) return;
        if (res.ok) {
          const data = await res.json();
          if (seq !== this._loadSeq) return;
          this.telemetryFrames = Array.isArray(data.frames) ? data.frames : [];
        }
      } catch {
        // Telemetry is optional
      }
    }

    if (seq !== this._loadSeq) return;
    const active = this._activeVideo();
    active.playbackRate = this.speed;
    try {
      await active.play();
      if (seq === this._loadSeq) {
        this.playing = true;
      }
    } catch {
      if (seq === this._loadSeq) {
        this.playing = false;
      }
    }
    if (seq === this._loadSeq) {
      this._syncPlayButton();
      this._updateTelemetryHud(active.currentTime || 0);
    }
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
    const camLabel = this._currentAngleLabel();
    const tick = Math.floor(timeSec * 20);
    this.inspMeta.textContent = `Tick ${tick} • Camera ${camLabel}`;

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
      this._setStatus('');
      if (this.canvas.width !== this.tileW || this.canvas.height !== this.tileH) {
        this.canvas.width = this.tileW;
        this.canvas.height = this.tileH;
      }

      if (this.povMode) {
        this.ctx.drawImage(vid, 0, 0, this.canvas.width, this.canvas.height);
      } else {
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
