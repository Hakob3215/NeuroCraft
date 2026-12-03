/**
 * NeuroCraft Real Minecraft 1.20.4 Multi-View Showcase Player
 *
 * Plays 3 hardware-decoded 1080p Full HD streams captured from the Mojang 1.20.4 client:
 *   - 3rd-Person Back (*_back.mp4)
 *   - Front Isometric (*_front.mp4)
 *   - 1st-Person Agent POV (*_pov.mp4)
 * synced to live Neural Inspector telemetry.
 */

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

const VIEW_LABELS = {
  back: '3rd-Person Back',
  front: 'Front Isometric',
  pov: '1st-Person POV'
};

class ShowcaseApp {
  constructor() {
    this.videos = {
      back: document.getElementById('back-video'),
      front: document.getElementById('front-video'),
      pov: document.getElementById('pov-video')
    };
    this.stageStatus = document.getElementById('stage-status');

    this.episodeSelect = document.getElementById('episode-select');
    this.tierTabs = Array.from(document.querySelectorAll('.tier-tab'));
    this.viewButtons = Array.from(document.querySelectorAll('.view-btn'));
    this.badgeTier = document.getElementById('badge-tier');
    this.badgeSummary = document.getElementById('badge-summary');

    this.playPauseBtn = document.getElementById('play-pause-btn');
    this.speedSelect = document.getElementById('speed-select');
    this.scrubber = document.getElementById('timeline-scrubber');
    this.timeDisplay = document.getElementById('time-display');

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

    this.activeView = 'back';
    this.viewSrcs = { back: '', front: '', pov: '' };
    this._loadedViews = new Set();
    this.playing = false;
    this.speed = 1.0;
    this.isScrubbing = false;
    this.inspectorOpen = false;
    this.telemetryFrames = [];
    this._loadSeq = 0;

    this._syncPlayButton();
    this._bindEvents();
    this._renderLoop();
    this._loadManifest();
  }

  _activeVideo() {
    return this.videos[this.activeView] || this.videos.back;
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

  _ensureViewLoaded(viewName, loadSeq) {
    const vid = this.videos[viewName];
    const src = this.viewSrcs?.[viewName];
    if (!vid || !src || loadSeq !== this._loadSeq) return false;
    if (this._loadedViews.has(viewName)) return true;
    this._loadedViews.add(viewName);
    vid.preload = 'auto';
    vid.src = src;
    vid.load();
    return true;
  }

  _seekWhenReady(video, targetTime, loadSeq, onReady) {
    const applySeek = () => {
      if (loadSeq !== this._loadSeq) return;
      const dur = video.duration;
      const maxT = Number.isFinite(dur) && dur > 0.05 ? dur - 0.02 : targetTime;
      video.currentTime = Math.max(0, Math.min(targetTime, maxT));
      if (typeof onReady === 'function') {
        if (video.readyState >= 3) {
          onReady();
        } else {
          video.addEventListener('canplay', () => {
            if (loadSeq === this._loadSeq) onReady();
          }, { once: true });
        }
      }
    };
    if (video.readyState >= 1) {
      applySeek();
    } else {
      video.addEventListener('loadedmetadata', applySeek, { once: true });
    }
  }

  _bindEvents() {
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

    this.playPauseBtn.addEventListener('click', () => this.togglePlay());
    this.speedSelect.addEventListener('change', () => {
      this.speed = parseFloat(this.speedSelect.value) || 1.0;
      for (const v of Object.values(this.videos)) {
        v.playbackRate = this.speed;
      }
    });

    for (const vid of Object.values(this.videos)) {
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
      vid.addEventListener('waiting', () => {
        if (vid === this._activeVideo() && this.playing) {
          this._setStatus('Buffering...');
        }
      });
      vid.addEventListener('stalled', () => {
        if (vid === this._activeVideo() && this.playing) {
          this._setStatus('Buffering...');
        }
      });
      vid.addEventListener('playing', () => {
        if (vid === this._activeVideo()) {
          this._setStatus('');
        }
      });
      vid.addEventListener('canplay', () => {
        if (vid === this._activeVideo() && !this.playing) {
          this._setStatus('');
        }
      });
      vid.addEventListener('error', () => {
        if (vid === this._activeVideo()) {
          this._setStatus('Unable to load video clip.', true);
        }
      });
    }

    const endScrub = () => {
      this.isScrubbing = false;
    };
    this.scrubber.addEventListener('pointerdown', () => {
      this.isScrubbing = true;
    });
    this.scrubber.addEventListener('input', () => {
      const t = parseFloat(this.scrubber.value) || 0;
      const seq = this._loadSeq;
      for (const vid of Object.values(this.videos)) {
        this._seekWhenReady(vid, t, seq);
      }
      this._updateTelemetryHud(t);
    });
    this.scrubber.addEventListener('change', endScrub);
    this.scrubber.addEventListener('pointerup', endScrub);
    this.scrubber.addEventListener('pointercancel', endScrub);
    window.addEventListener('pointerup', endScrub);

    for (const btn of this.viewButtons) {
      btn.addEventListener('click', () => {
        const view = btn.dataset.view;
        if (view) this.setView(view);
      });
    }

    this.inspectorToggle.addEventListener('click', () => {
      this.inspectorOpen = !this.inspectorOpen;
      this.inspectorDrawer.classList.toggle('open', this.inspectorOpen);
      this.inspectorToggle.classList.toggle('active', this.inspectorOpen);
      this.inspectorToggle.setAttribute('aria-expanded', String(this.inspectorOpen));
      if (this.inspectorOpen) {
        this._updateTelemetryHud(this._activeVideo().currentTime || 0);
      }
    });

    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlay();
      } else if (e.code === 'Digit1' || e.code === 'KeyB') {
        this.setView('back');
      } else if (e.code === 'Digit2' || e.code === 'KeyI') {
        this.setView('front');
      } else if (e.code === 'Digit3' || e.code === 'KeyV') {
        this.setView('pov');
      }
    });
  }

  async setView(viewName) {
    if (!this.videos[viewName] || viewName === this.activeView) return;

    const seq = this._loadSeq;
    const fromVid = this._activeVideo();
    const toVid = this.videos[viewName];
    const syncTime = fromVid.currentTime || 0;
    const shouldPlay = this.playing;

    fromVid.pause();
    fromVid.classList.remove('active');
    this.activeView = viewName;
    toVid.classList.add('active');

    for (const btn of this.viewButtons) {
      btn.classList.toggle('active', btn.dataset.view === viewName);
    }

    this._ensureViewLoaded(viewName, seq);
    if (toVid.readyState < 3) {
      this._setStatus('Switching view...');
    }
    toVid.playbackRate = this.speed;
    this._seekWhenReady(toVid, syncTime, seq, async () => {
      if (seq !== this._loadSeq || this.activeView !== viewName) return;
      if (shouldPlay) {
        try {
          await toVid.play();
          if (seq === this._loadSeq) {
            this.playing = true;
            this._syncPlayButton();
            this._setStatus('');
          }
        } catch {
          if (seq === this._loadSeq) {
            this.playing = false;
            this._syncPlayButton();
          }
        }
      } else {
        this._setStatus('');
      }
    });
    this._updateTelemetryHud(syncTime);
  }

  async togglePlay() {
    const vid = this._activeVideo();
    if (this.playing && !vid.paused) {
      this.playing = false;
      for (const v of Object.values(this.videos)) {
        v.pause();
      }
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
      this.allEpisodes = Array.isArray(this.manifest.episodes) ? this.manifest.episodes : [];
      this._updateTierCounts();
      this._populateEpisodeSelect(true);
    } catch (err) {
      console.error('[Showcase] Failed to load videos/manifest.json:', err);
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
    this.badgeSummary.textContent = `${ep.title} · ${ep.summary || ''}`;

    this._setStatus(`Loading ${ep.title}...`);

    this._loadedViews.clear();
    this.viewSrcs = {
      back: `./videos/${ep.backVideo}`,
      front: `./videos/${ep.frontVideo}`,
      pov: `./videos/${ep.povVideo}`
    };
    for (const [viewName, v] of Object.entries(this.videos)) {
      v.pause();
      if (viewName !== this.activeView) {
        v.preload = 'none';
        v.removeAttribute('src');
        v.load();
      }
    }
    this._ensureViewLoaded(this.activeView, seq);
    const activeVid = this._activeVideo();
    activeVid.addEventListener('canplaythrough', () => {
      if (seq !== this._loadSeq) return;
      for (const viewName of Object.keys(this.videos)) {
        if (viewName !== this.activeView) {
          this._ensureViewLoaded(viewName, seq);
        }
      }
    }, { once: true });

    this.scrubber.max = String(Math.max(0.5, ep.durationSec || 5));
    this.scrubber.value = '0';
    this.timeDisplay.textContent = `0:00 / ${formatTime(ep.durationSec || 0)}`;
    this._updateTelemetryHud(0);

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
    const viewLabel = VIEW_LABELS[this.activeView] || this.activeView;
    const tick = Math.floor(timeSec * 20);
    this.inspMeta.textContent = `Tick ${tick} • ${viewLabel}`;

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

window.__neurocraftShowcase = new ShowcaseApp();
