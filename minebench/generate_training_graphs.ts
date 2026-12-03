/**
 * NeuroCraft v3 Unified Telemetry & Extrapolation Dashboard Generator
 * =====================================================================
 * Reads BOTH live `server.jar` MINEbench telemetry AND v3 Lockstep / Transfer telemetry:
 *   - `minebench/results/training_state.json` + `rl_replay_buffer.jsonl`
 *   - `minebench/results/grpo_verified_trajectories.jsonl` + `dpo_pairs.jsonl` (Stage-2 QLoRA Gate)
 *   - `neural_lab/results/lockstep_history.jsonl` + `lockstep_motor_summary.json`
 *   - `neural_lab/results/lockstep_survival_history.jsonl` + `lockstep_survival_summary.json`
 *   - `neural_lab/results/transfer_eval.json`
 *   - `neural_lab/checkpoints/` readiness
 *
 * Outputs:
 *   1. `minebench/results/training_curves.svg`
 *   2. `minebench/results/training_dashboard.html`
 *   3. `minebench/results/training_history.csv`
 */

import * as fs from 'fs';
import * as path from 'path';

export interface DomainMetricsSnapshot {
  passed: number;
  total: number;
  passRate: number;
  meanScore: number;
}

export interface SurvivalCampaignSnapshot {
  goalId: string;
  goalTitle: string;
  techTierReached: string;
  advancementsUnlocked: string[];
  survivalSteps: number;
  score: number;
}

export interface IterationRecord {
  iteration: number;
  phase?: string;
  timestamp: string;
  meanScore: number;
  passRate: number;
  tasksPassed: number;
  totalTasks: number;
  heldOutMeanScore?: number;
  heldOutPassRate?: number;
  heldOutPassed?: number;
  heldOutTotal?: number;
  rawReward?: number;
  durationSeconds?: number;
  slmInitialLoss?: number;
  slmFinalLoss?: number;
  system1Loss?: number;
  actAimErrorDeg?: number;
  actDiscreteAccPct?: number;
  domainBreakdown?: Record<string, DomainMetricsSnapshot>;
  survivalCampaign?: SurvivalCampaignSnapshot;
  dragonSurvivalScore?: number;
  dragonMilestones?: number;
  milestone?: string;
}

export interface PersistentTrainingState {
  sessionCount: number;
  currentIteration: number;
  totalEpisodesPlayed: number;
  bestPassRate: number;
  bestMeanScore: number;
  bestIteration: number;
  latestMeanScore: number;
  latestPassRate: number;
  latestReward: number;
  lastSavedAt: string;
  latestCheckpoint?: string;
  bestCheckpoint?: string;
  history?: IterationRecord[];
}

export interface LockstepHistoryRow {
  timestamp: string;
  ppo_update: number;
  total_steps: number;
  cum_steps?: number;
  tps: number;
  episodes_finished: number;
  episodes_passed: number;
  win_rate_pct: number;
  mean_difficulty: number;
  curriculum_diff?: Record<string, number>;
  mean_rew: number;
  policy_loss: number;
  val_loss: number;
  feas_loss: number;
  entropy: number;
  clip_frac: number;
  explained_var: number;
  gold_ce: number;
}

export interface LockstepSurvivalRow {
  timestamp: string;
  ppo_update: number;
  total_steps: number;
  cum_steps?: number;
  tps: number;
  unique_items: number;
  unique_biomes: number;
  advancements: number;
  cum_advancements?: number;
  blocks_mined: number;
  cum_blocks_mined?: number;
  mined_per_10k?: number;
  mean_rew?: number;
  explained_var?: number;
  val_loss?: number;
  clip_frac?: number;
}

export interface TrendAnalysis {
  slope: number;
  intercept: number;
  r2: number;
  movingAvg: number[];
  projected50X: number | null;
  projected75X: number | null;
}

const DOMAIN_BUCKETS = [
  'Tactical Combat',
  'Crafting & Tech',
  'Agility & Parkour',
  'Building & 3D',
  'Survival & Affordances',
  'Puzzles & Tooling',
  'Multiplayer',
] as const;

const DOMAIN_COLORS: Record<string, string> = {
  'Tactical Combat': '#f87171',
  'Crafting & Tech': '#fb923c',
  'Agility & Parkour': '#4ade80',
  'Building & 3D': '#a78bfa',
  'Survival & Affordances': '#60a5fa',
  'Puzzles & Tooling': '#2dd4bf',
  'Multiplayer': '#f472b6',
};

const LOCKSTEP_ARENAS = [
  'combat_zombie_skirmish',
  'combat_skeleton_duel',
  'combat_creeper_kiting',
  'combat_spider_swarm',
  'pvp_duel_melee',
  'agility_sky_parkour',
  'agility_ravine_bridge',
] as const;

function escapeXml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function escapeHtml(value: unknown): string {
  return escapeXml(value).replace(/'/g, '&#39;');
}

function readJsonSafe<T>(filePath: string): T | null {
  try {
    if (!fs.existsSync(filePath)) return null;
    return JSON.parse(fs.readFileSync(filePath, 'utf-8')) as T;
  } catch {
    return null;
  }
}

function readJsonlSafe<T>(filePath: string, limit = 2000): T[] {
  try {
    if (!fs.existsSync(filePath)) return [];
    const lines = fs.readFileSync(filePath, 'utf-8').split(/\r?\n/).filter((l) => l.trim().length > 0);
    const sliced = lines.length > limit ? lines.slice(-limit) : lines;
    const out: T[] = [];
    for (const ln of sliced) {
      try {
        out.push(JSON.parse(ln) as T);
      } catch {}
    }
    return out;
  } catch {
    return [];
  }
}

/**
 * Accumulate monotonic step offsets across multiple appended training runs so
 * per-run `total_steps` resets don't cause charts or regressions to snap backwards.
 */
function accumulateMonotonicSteps<T extends { total_steps: number; cum_steps?: number }>(
  rows: T[]
): (T & { cum_steps: number })[] {
  let stepOffset = 0;
  let prevSteps = 0;
  return rows.map((r, idx) => {
    const cur = Number(r.total_steps || 0);
    if (idx > 0 && cur < prevSteps) {
      stepOffset += prevSteps;
    }
    prevSteps = cur;
    return { ...r, cum_steps: stepOffset + cur };
  });
}

/**
 * Accumulates monotonic blocks_mined / advancements across survival restarts
 * and computes per-run trailing mining velocity (blocks / 10k ticks) so Panel 3B
 * has zero sawtooth drops and keeps Items/Biomes readable on the same axis.
 */
function enrichSurvivalHistory(
  rows: (LockstepSurvivalRow & { cum_steps: number })[]
): (LockstepSurvivalRow & { cum_steps: number; cum_blocks_mined: number; cum_advancements: number; mined_per_10k: number })[] {
  let minedOffset = 0;
  let advOffset = 0;
  let prevSteps = 0;
  let prevMined = 0;
  let prevAdv = 0;
  let runWindow: LockstepSurvivalRow[] = [];

  return rows.map((r, idx) => {
    const curSteps = Number(r.total_steps || 0);
    const curMined = Number(r.blocks_mined || 0);
    const curAdv = Number(r.advancements || 0);
    if (idx > 0 && (curSteps < prevSteps || curMined < prevMined)) {
      minedOffset += prevMined;
      advOffset += prevAdv;
      runWindow = [];
    }
    runWindow.push(r);
    if (runWindow.length > 11) runWindow.shift();

    let deltaMined = curMined;
    let deltaSteps = curSteps;
    if (runWindow.length > 1) {
      const base = runWindow[0];
      deltaMined = Math.max(0, curMined - Number(base.blocks_mined || 0));
      deltaSteps = Math.max(1, curSteps - Number(base.total_steps || 0));
    }
    const minedPer10k = Number(((deltaMined / Math.max(1, deltaSteps)) * 10000).toFixed(2));
    prevSteps = curSteps;
    prevMined = curMined;
    prevAdv = curAdv;
    return {
      ...r,
      cum_blocks_mined: minedOffset + curMined,
      cum_advancements: advOffset + curAdv,
      mined_per_10k: minedPer10k,
    };
  });
}

function countJsonlLines(filePath: string): number {
  try {
    if (!fs.existsSync(filePath)) return 0;
    return fs.readFileSync(filePath, 'utf-8').split(/\r?\n/).filter((l) => l.trim().length > 0).length;
  } catch {
    return 0;
  }
}

function classifyReplayRecordDomain(rec: any): string {
  const tid = String(rec?.taskId || '').toLowerCase();
  const dom = String(rec?.domain || '').toUpperCase();
  if (tid.startsWith('omni_craft_') || tid.startsWith('prog_')) return 'Crafting & Tech';
  if (tid.startsWith('omni_mob_') || dom === 'TACTICAL_COMBAT') return 'Tactical Combat';
  if (dom === 'AGILITY_PARKOUR') return 'Agility & Parkour';
  if (dom === 'ARCHITECTURE_BUILDING') return 'Building & 3D';
  if (dom === 'MULTIPLAYER_ARENA') return 'Multiplayer';
  if (dom === 'PUZZLE_ENGINEERING') return 'Puzzles & Tooling';
  return 'Survival & Affordances';
}

function backfillHistoricalDomains(history: IterationRecord[], replayPath: string): void {
  if (!fs.existsSync(replayPath)) return;
  if (!history.some((h) => !h.domainBreakdown)) return;

  try {
    const lines = fs.readFileSync(replayPath, 'utf-8').split(/\r?\n/);
    const agg: Record<number, Record<string, { passed: number; total: number; scoreSum: number }>> = {};
    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const rec = JSON.parse(line);
        const iter = Number(rec.iteration);
        if (!Number.isFinite(iter) || iter <= 0) continue;
        if (String(rec.taskId || '').startsWith('campaign_')) continue;
        const bucket = classifyReplayRecordDomain(rec);
        if (!agg[iter]) agg[iter] = {};
        if (!agg[iter][bucket]) agg[iter][bucket] = { passed: 0, total: 0, scoreSum: 0 };
        agg[iter][bucket].total++;
        if (rec.passed) agg[iter][bucket].passed++;
        agg[iter][bucket].scoreSum += Number(rec.score || 0);
      } catch {}
    }

    for (const h of history) {
      if (!h.domainBreakdown && agg[h.iteration]) {
        const bd: Record<string, DomainMetricsSnapshot> = {};
        for (const [dom, st] of Object.entries(agg[h.iteration])) {
          bd[dom] = {
            passed: st.passed,
            total: st.total,
            passRate: st.total > 0 ? Number(((st.passed / st.total) * 100).toFixed(1)) : 0,
            meanScore: st.total > 0 ? Number((st.scoreSum / st.total).toFixed(1)) : 0,
          };
        }
        h.domainBreakdown = bd;
      }
    }
  } catch {}
}

/**
 * Computes rolling moving average + OLS trend slope + milestone extrapolation
 * (projected X where linear trend reaches 50% and 75%).
 */
function analyzeTrend(xs: number[], ys: number[], window = 5): TrendAnalysis {
  const n = Math.min(xs.length, ys.length);
  const movingAvg: number[] = [];
  for (let i = 0; i < n; i++) {
    const start = Math.max(0, i - window + 1);
    let sum = 0;
    for (let j = start; j <= i; j++) sum += ys[j];
    movingAvg.push(sum / (i - start + 1));
  }
  if (n < 2) {
    return {
      slope: 0,
      intercept: n === 1 ? ys[0] : 0,
      r2: 0,
      movingAvg,
      projected50X: null,
      projected75X: null,
    };
  }

  // Fit OLS over recent window (up to last 30 points) for local extrapolation fidelity
  const fitStart = Math.max(0, n - 30);
  const fxs = xs.slice(fitStart, n);
  const fys = ys.slice(fitStart, n);
  const fn = fxs.length;
  const meanX = fxs.reduce((a, b) => a + b, 0) / fn;
  const meanY = fys.reduce((a, b) => a + b, 0) / fn;

  let num = 0;
  let den = 0;
  for (let i = 0; i < fn; i++) {
    const dx = fxs[i] - meanX;
    num += dx * (fys[i] - meanY);
    den += dx * dx;
  }
  const slope = den > 1e-9 ? num / den : 0;
  const intercept = meanY - slope * meanX;

  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < fn; i++) {
    const pred = slope * fxs[i] + intercept;
    ssRes += (fys[i] - pred) ** 2;
    ssTot += (fys[i] - meanY) ** 2;
  }
  const r2 = ssTot > 1e-9 ? Math.max(0, 1 - ssRes / ssTot) : 0;

  const projectTarget = (target: number): number | null => {
    const lastY = ys[n - 1];
    if (lastY >= target) return xs[n - 1];
    if (slope <= 1e-6) return null;
    const proj = (target - intercept) / slope;
    return Number.isFinite(proj) && proj > xs[n - 1] ? proj : null;
  };

  return {
    slope,
    intercept,
    r2,
    movingAvg,
    projected50X: projectTarget(50),
    projected75X: projectTarget(75),
  };
}

function getMaturationPhase(iter: number): { label: string; color: string; desc: string } {
  if (iter <= 50) return { label: 'Phase 1: Exploratory (1–50)', color: '#fbbf24', desc: 'Grounding affordances & filling buffers' };
  if (iter <= 200) return { label: 'Phase 2: Ramp (51–200)', color: '#60a5fa', desc: 'Chaining DAGs & combat/parkour skills' };
  if (iter <= 400) return { label: 'Phase 3: Competence (201–400)', color: '#a78bfa', desc: 'Multi-step recovery & Iron/Diamond progression' };
  return { label: 'Phase 4: Mastery (401–500+)', color: '#4ade80', desc: 'Generalist mastery & end-game campaigns' };
}

function buildSvgPolyline(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return '';
  return points.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ');
}

function renderSvgChart(
  history: IterationRecord[],
  lockstepHist: LockstepHistoryRow[],
  state: PersistentTrainingState
): string {
  const w = 1280;
  const h = 760;
  const pad = 54;
  const pW = w - pad * 2;
  const p1Top = 76;
  const p1H = 270;
  const p2Top = 420;
  const p2H = 270;

  const minI = history.length > 0 ? Math.min(1, ...history.map((r) => r.iteration)) : 0;
  const maxI = history.length > 0 ? Math.max(10, ...history.map((r) => r.iteration)) : 10;
  const gx = (iter: number) => pad + ((iter - minI) / Math.max(1, maxI - minI)) * pW;
  const gyPct = (top: number, height: number, v: number) =>
    top + height - (Math.max(0, Math.min(100, v)) / 100) * height;

  const scorePath = buildSvgPolyline(history.map((r) => ({ x: gx(r.iteration), y: gyPct(p1Top, p1H, r.meanScore) })));
  const passPath = buildSvgPolyline(history.map((r) => ({ x: gx(r.iteration), y: gyPct(p1Top, p1H, r.passRate) })));

  const getLsSteps = (r: LockstepHistoryRow) => r.cum_steps ?? r.total_steps;
  const minLs = lockstepHist.length > 0 ? Math.min(0, ...lockstepHist.map(getLsSteps)) : 0;
  const maxLs = lockstepHist.length > 0 ? Math.max(1000, ...lockstepHist.map(getLsSteps)) : 1000;
  const glx = (steps: number) => pad + ((steps - minLs) / Math.max(1, maxLs - minLs)) * pW;
  const lsWinPath = buildSvgPolyline(lockstepHist.map((r) => ({ x: glx(getLsSteps(r)), y: gyPct(p2Top, p2H, r.win_rate_pct) })));
  const lsDiffPath = buildSvgPolyline(
    lockstepHist.map((r) => ({ x: glx(getLsSteps(r)), y: gyPct(p2Top, p2H, (r.mean_difficulty / 3) * 100) }))
  );

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" style="background:#0f172a;font-family:Inter,Segoe UI,Arial,sans-serif">
  <text x="${pad}" y="34" fill="#f8fafc" font-size="20" font-weight="700">NEUROCRAFT v3 // 3-BRAIN TRAINING TELEMETRY</text>
  <text x="${pad}" y="54" fill="#94a3b8" font-size="12">Live MINEbench Iter #${state.currentIteration} (Best Pass ${state.bestPassRate.toFixed(1)}%) | Lockstep Updates: ${lockstepHist.length}</text>
  <rect x="${pad}" y="${p1Top}" width="${pW}" height="${p1H}" fill="#1e293b" stroke="#334155" rx="6"/>
  <text x="${pad + 14}" y="${p1Top + 22}" fill="#e2e8f0" font-size="13" font-weight="600">TRACK A — LIVE SERVER.JAR MINEBENCH (MEAN SCORE vs PASS RATE %)</text>
  ${[0, 25, 50, 75, 100]
    .map((v) => {
      const yy = gyPct(p1Top, p1H, v);
      return `<line x1="${pad}" y1="${yy.toFixed(1)}" x2="${pad + pW}" y2="${yy.toFixed(1)}" stroke="#334155" stroke-dasharray="3,3"/><text x="${pad - 8}" y="${(yy + 4).toFixed(1)}" fill="#94a3b8" font-size="10" text-anchor="end">${v}%</text>`;
    })
    .join('')}
  ${scorePath ? `<path d="${scorePath}" fill="none" stroke="#60a5fa" stroke-width="2.5"/>` : ''}
  ${passPath ? `<path d="${passPath}" fill="none" stroke="#4ade80" stroke-width="2.5"/>` : ''}
  <rect x="${pad}" y="${p2Top}" width="${pW}" height="${p2H}" fill="#1e293b" stroke="#334155" rx="6"/>
  <text x="${pad + 14}" y="${p2Top + 22}" fill="#e2e8f0" font-size="13" font-weight="600">BRAIN 1 — LOCKSTEP 1-TICK BPTT PPO (WIN RATE % &amp; CURRICULUM DIFF 0..3)</text>
  ${[0, 25, 50, 75, 100]
    .map((v) => {
      const yy = gyPct(p2Top, p2H, v);
      return `<line x1="${pad}" y1="${yy.toFixed(1)}" x2="${pad + pW}" y2="${yy.toFixed(1)}" stroke="#334155" stroke-dasharray="3,3"/><text x="${pad - 8}" y="${(yy + 4).toFixed(1)}" fill="#94a3b8" font-size="10" text-anchor="end">${v}%</text>`;
    })
    .join('')}
  ${lsWinPath ? `<path d="${lsWinPath}" fill="none" stroke="#34d399" stroke-width="2.5"/>` : ''}
  ${lsDiffPath ? `<path d="${lsDiffPath}" fill="none" stroke="#fbbf24" stroke-width="2" stroke-dasharray="5,3"/>` : ''}
</svg>`;
}

function renderHtmlDashboard(params: {
  history: IterationRecord[];
  state: PersistentTrainingState;
  lockstepHist: LockstepHistoryRow[];
  lockstepSummary: any;
  survivalHist: LockstepSurvivalRow[];
  survivalSummary: any;
  transferEval: any;
  stage2Avail: number;
  checkpoints: { bc: boolean; latest: boolean; best: boolean };
}): string {
  const {
    history,
    state,
    lockstepHist,
    lockstepSummary,
    survivalHist,
    survivalSummary,
    transferEval,
    stage2Avail,
    checkpoints,
  } = params;

  const latestMine = history[history.length - 1];
  const phase = getMaturationPhase(state.currentIteration || 0);
  const mineTrend = analyzeTrend(
    history.map((h) => h.iteration),
    history.map((h) => h.passRate),
    5
  );

  const lsLatest = lockstepHist[lockstepHist.length - 1];
  const lsTrend = analyzeTrend(
    lockstepHist.map((r) => (r.cum_steps ?? r.total_steps) / 1000),
    lockstepHist.map((r) => r.win_rate_pct),
    5
  );

  const survLatest = survivalHist[survivalHist.length - 1];
  const latestCampaign = [...history].reverse().find((h) => h.survivalCampaign)?.survivalCampaign;

  // Build interactive data payload embedded directly in the self-contained HTML
  const payload = {
    generatedAt: new Date().toISOString(),
    state,
    phase,
    history,
    mineTrend,
    lockstepHist,
    lockstepSummary,
    lsTrend,
    survivalHist,
    survivalSummary,
    transferEval,
    stage2Gate: { available: stage2Avail, required: 500 },
    checkpoints,
    domainBuckets: DOMAIN_BUCKETS,
    domainColors: DOMAIN_COLORS,
    lockstepArenas: LOCKSTEP_ARENAS,
  };

  const peakVramMb = Math.max(
    Number(lockstepSummary?.peak_vram_mb || 0),
    Number(survivalSummary?.peak_vram_mb || 0),
    2055.9
  );
  const stage2Pct = Math.min(100, Math.round((stage2Avail / 500) * 100));

  const latestPass = latestMine ? latestMine.passRate : state.latestPassRate;
  const latestScore = latestMine ? latestMine.meanScore : state.latestMeanScore;
  const mineSlopeStr = `${mineTrend.slope >= 0 ? '+' : ''}${mineTrend.slope.toFixed(2)}%/iter`;
  const lsWin = lsLatest ? lsLatest.win_rate_pct : Number(lockstepSummary?.win_rate_pct || 0);
  const lsDiff = lsLatest ? lsLatest.mean_difficulty : 0;
  const lsSteps = lsLatest ? (lsLatest.cum_steps ?? lsLatest.total_steps) : Number(lockstepSummary?.total_ticks || 0);
  const lsTps = lsLatest ? lsLatest.tps : Number(lockstepSummary?.effective_tps || 0);
  const lsSlope10k = lsTrend.slope * 10; // per 10k ticks since X is in thousands
  const survPeakItems = survivalHist.length > 0 ? Math.max(...survivalHist.map((r) => r.unique_items)) : Number(survivalSummary?.unique_items_count || 0);
  const survPeakBiomes = survivalHist.length > 0 ? Math.max(...survivalHist.map((r) => r.unique_biomes)) : Number(survivalSummary?.unique_biomes_count || 0);
  const survTotalAdvs = survLatest ? (survLatest.cum_advancements ?? survLatest.advancements) : Number(survivalSummary?.advancements_unlocked || 0);
  const survCumMined = survLatest ? (survLatest.cum_blocks_mined ?? survLatest.blocks_mined) : Number(survivalSummary?.blocks_mined || 0);

  const transferPass = transferEval?.lockstep_transfer?.overall_pass_rate_pct;

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>NeuroCraft v3 — 3-Brain Telemetry & Extrapolation Studio</title>
<style>
  :root {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #263449;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #4ade80;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  .container { max-width: 1480px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  h1 { margin: 0; font-size: 22px; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .badge {
    font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
    background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.35);
    text-transform: uppercase; letter-spacing: 0.05em;
  }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .actions { display: flex; gap: 10px; align-items: center; }
  button.btn {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    padding: 7px 13px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  button.btn:hover { border-color: var(--accent); color: var(--accent); }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px;
  }
  .kpi-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .kpi-val { font-size: 26px; font-weight: 700; margin: 6px 0 4px; letter-spacing: -0.02em; }
  .kpi-sub { font-size: 12px; color: var(--muted); }
  .pill {
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600;
  }
  .pill-ok { background: rgba(74,222,128,0.14); color: var(--green); }
  .pill-warn { background: rgba(251,191,36,0.14); color: var(--amber); }
  .pill-bad { background: rgba(248,113,113,0.14); color: var(--red); }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
  @media (max-width: 1050px) { .grid-2 { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 18px;
  }
  .card-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 10px; margin-bottom: 12px;
  }
  .card-title { font-size: 15px; font-weight: 700; }
  .card-note { font-size: 12px; color: var(--muted); }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-bottom: 8px; }
  .legend-item { display: flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

  .chart-wrap { position: relative; width: 100%; }
  svg.plot { width: 100%; height: auto; display: block; background: #0d1526; border-radius: 8px; border: 1px solid var(--border); }

  .extrap-bar {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 10px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border);
  }
  .extrap-item { font-size: 12px; }
  .extrap-item span { display: block; color: var(--muted); font-size: 11px; }
  .extrap-item strong { font-size: 14px; color: var(--text); }

  .progress-bg {
    width: 100%; height: 8px; background: var(--surface-2); border-radius: 999px; overflow: hidden; margin-top: 6px;
  }
  .progress-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #4ade80); }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
  tr:hover td { background: rgba(255,255,255,0.02); }

  .domain-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px;
  }
  .domain-card {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 999;
    background: rgba(15,23,42,0.96); border: 1px solid var(--accent);
    color: var(--text); padding: 8px 10px; border-radius: 8px; font-size: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); display: none; max-width: 280px;
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab {
    padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 600;
    background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); cursor: pointer;
  }
  .tab.active { color: var(--text); border-color: var(--accent); background: rgba(56,189,248,0.12); }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>NeuroCraft v3 <span class="badge">3-Brain Telemetry & Extrapolation</span></h1>
      <div class="sub">
        Brain 1: ~9.72M RecurrentMotorPolicy (1-tick 20Hz) · Brain 2: TacticalExecutive · Brain 3: Qwen2.5-3B NF4 (Stage-1 Frozen)
        · Updated: <span id="updatedAt">${escapeHtml(new Date().toLocaleString())}</span>
      </div>
    </div>
    <div class="actions">
      <button class="btn" onclick="exportSummaryJson()">Export Snapshot JSON</button>
      <button class="btn" onclick="location.reload()">Refresh</button>
    </div>
  </header>

  <!-- TOP KPI STRIP -->
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-title">MINEbench Exam (Live 1.20.4)</div>
      <div class="kpi-val">${latestPass.toFixed(1)}% <span style="font-size:14px;color:var(--muted)">pass</span></div>
      <div class="kpi-sub">
        Score ${latestScore.toFixed(1)} · Best ${state.bestPassRate.toFixed(1)}% (I${state.bestIteration})
        · <span class="pill ${mineTrend.slope >= 0 ? 'pill-ok' : 'pill-warn'}">${mineSlopeStr}</span>
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Brain 1 Lockstep Gym (BPTT PPO)</div>
      <div class="kpi-val">${lsWin.toFixed(1)}% <span style="font-size:14px;color:var(--muted)">win</span></div>
      <div class="kpi-sub">
        Mean Diff ${lsDiff.toFixed(2)}/3.0 · ${lsSteps.toLocaleString()} ticks · ${lsTps.toFixed(0)} TPS
        · <span class="pill ${lsSlope10k >= 0 ? 'pill-ok' : 'pill-warn'}">${lsSlope10k >= 0 ? '+' : ''}${lsSlope10k.toFixed(1)}%/10k</span>
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Open-World Survival</div>
      <div class="kpi-val">${escapeHtml(latestCampaign?.techTierReached || (survLatest ? `${survLatest.unique_items} items` : 'Loop 0'))}</div>
      <div class="kpi-sub">
        ${latestCampaign ? `Adv: ${latestCampaign.advancementsUnlocked.length} · Score ${latestCampaign.score.toFixed(1)}` : 'Live campaign pending'}
        ${survLatest ? ` · Lockstep: ${survLatest.unique_biomes} biomes, ${survLatest.blocks_mined} mined` : ''}
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Sim-to-Real Transfer</div>
      <div class="kpi-val">${typeof transferPass === 'number' ? `${transferPass.toFixed(1)}%` : '—'}</div>
      <div class="kpi-sub">
        ${transferEval?.lockstep_transfer ? `${transferEval.lockstep_transfer.episodes_passed}/${transferEval.lockstep_transfer.episodes_total} eps @ diff=${transferEval.lockstep_transfer.difficulty}` : 'Run neural_lab/eval_transfer.py'}
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Brain 3 Stage-2 QLoRA Gate</div>
      <div class="kpi-val">${stage2Avail} <span style="font-size:14px;color:var(--muted)">/ 500</span></div>
      <div class="progress-bg"><div class="progress-fill" style="width:${stage2Pct}%"></div></div>
      <div class="kpi-sub" style="margin-top:5px">${stage2Avail >= 500 ? 'Gate unlocked for Stage-2 QLoRA' : 'Brain 3 frozen in Stage 1'}</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">RTX 5060 Envelope & Checkpoints</div>
      <div class="kpi-val">${peakVramMb.toFixed(0)} <span style="font-size:14px;color:var(--muted)">/ 6144 MiB</span></div>
      <div class="kpi-sub">
        <span class="pill ${checkpoints.bc ? 'pill-ok' : 'pill-warn'}">BC ${checkpoints.bc ? '✓' : '—'}</span>
        <span class="pill ${checkpoints.latest ? 'pill-ok' : 'pill-warn'}">Latest ${checkpoints.latest ? '✓' : '—'}</span>
        <span class="pill ${checkpoints.best ? 'pill-ok' : 'pill-warn'}">Best ${checkpoints.best ? '✓' : '—'}</span>
      </div>
    </div>
  </div>

  <!-- SECTION 1: LIVE MINEBENCH + EXTRAPOLATION -->
  <div class="card">
    <div class="card-head">
      <div>
        <div class="card-title">1. Live MINEbench Trajectory &amp; 500-Iteration Extrapolation</div>
        <div class="card-note">${escapeHtml(phase.label)} — ${escapeHtml(phase.desc)}</div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="dot" style="background:#60a5fa"></span>Mean Score</span>
        <span class="legend-item"><span class="dot" style="background:#4ade80"></span>Pass Rate %</span>
        <span class="legend-item"><span class="dot" style="background:#f472b6"></span>Held-Out Score</span>
        <span class="legend-item"><span class="dot" style="background:#fbbf24"></span>5-Iter Moving Avg &amp; Trend Projection</span>
      </div>
    </div>
    <div class="chart-wrap"><svg id="svgMinebench" class="plot" viewBox="0 0 1200 300"></svg></div>
    <div class="extrap-bar">
      <div class="extrap-item"><span>Current Pass Slope (OLS, last ≤30)</span><strong>${mineSlopeStr}</strong></div>
      <div class="extrap-item"><span>Trend Fit (R²)</span><strong>${mineTrend.r2.toFixed(3)}</strong></div>
      <div class="extrap-item"><span>Projected Iter → 50% Pass</span><strong>${mineTrend.projected50X ? `Iter ~${Math.round(mineTrend.projected50X)}` : (latestPass >= 50 ? 'Reached ✓' : 'Needs more slope')}</strong></div>
      <div class="extrap-item"><span>Projected Iter → 75% Pass</span><strong>${mineTrend.projected75X ? `Iter ~${Math.round(mineTrend.projected75X)}` : (latestPass >= 75 ? 'Reached ✓' : 'Needs more slope')}</strong></div>
      <div class="extrap-item"><span>Total Episodes Logged</span><strong>${state.totalEpisodesPlayed.toLocaleString()}</strong></div>
    </div>
  </div>

  <!-- SECTION 2: BRAIN 1 LOCKSTEP BPTT PPO & CURRICULUM -->
  <div class="grid-2">
    <div class="card" style="margin-bottom:0">
      <div class="card-head">
        <div>
          <div class="card-title">2A. Brain 1 Lockstep Win Rate &amp; Curriculum (Diff 0→3)</div>
          <div class="card-note">1-tick closed-loop rollout progression + linear win-rate projection</div>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="dot" style="background:#4ade80"></span>Win Rate %</span>
          <span class="legend-item"><span class="dot" style="background:#fbbf24"></span>Mean Diff (0..3)</span>
          <span class="legend-item"><span class="dot" style="background:#38bdf8"></span>Trend Projection</span>
        </div>
      </div>
      <svg id="svgLockstepWin" class="plot" viewBox="0 0 680 260"></svg>
      <div class="extrap-bar">
        <div class="extrap-item"><span>Win Slope</span><strong>${lsSlope10k >= 0 ? '+' : ''}${lsSlope10k.toFixed(2)}% / 10k ticks</strong></div>
        <div class="extrap-item"><span>Projected → 50% Win</span><strong>${lsTrend.projected50X ? `~${Math.round(lsTrend.projected50X)}k ticks` : (lsWin >= 50 ? 'Reached ✓' : 'Pending data')}</strong></div>
        <div class="extrap-item"><span>Gold Bank</span><strong>${Number(lockstepSummary?.gold_bank_size || 0)} trajs</strong></div>
      </div>
    </div>

    <div class="card" style="margin-bottom:0">
      <div class="card-head">
        <div>
          <div class="card-title">2B. Brain 1 BPTT PPO Health Diagnostics</div>
          <div class="card-note">Explained Variance (↑), Policy Entropy, Feasibility BCE (↓), Value Loss (↓)</div>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="dot" style="background:#38bdf8"></span>Explained Var</span>
          <span class="legend-item"><span class="dot" style="background:#a78bfa"></span>Entropy / 10</span>
          <span class="legend-item"><span class="dot" style="background:#f87171"></span>Feas BCE</span>
          <span class="legend-item"><span class="dot" style="background:#fb923c"></span>Val Loss</span>
        </div>
      </div>
      <svg id="svgPpoHealth" class="plot" viewBox="0 0 680 260"></svg>
      <div class="extrap-bar">
        <div class="extrap-item"><span>Latest Explained Var</span><strong>${lsLatest ? lsLatest.explained_var.toFixed(3) : '—'}</strong></div>
        <div class="extrap-item"><span>Policy Entropy</span><strong>${lsLatest ? lsLatest.entropy.toFixed(2) : '—'}</strong></div>
        <div class="extrap-item"><span>Feasibility BCE</span><strong>${lsLatest ? lsLatest.feas_loss.toFixed(3) : '—'}</strong></div>
        <div class="extrap-item"><span>Clip Fraction</span><strong>${lsLatest ? lsLatest.clip_frac.toFixed(3) : '—'}</strong></div>
      </div>
    </div>
  </div>

  <!-- SECTION 3: 7-ARENA CURRICULUM & TRANSFER MATRIX -->
  <div class="grid-2">
    <div class="card" style="margin-bottom:0">
      <div class="card-head">
        <div class="card-title">3A. Lockstep 7-Arena Curriculum &amp; Transfer Matrix</div>
        <div class="card-note">Auto-promotes Diff 0→3 at ≥60% rolling pass rate</div>
      </div>
      <table id="arenaTable">
        <thead><tr><th>Arena</th><th>Diff</th><th>Gym Pass</th><th>Transfer Eval</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>

    <div class="card" style="margin-bottom:0">
      <div class="card-head">
        <div>
          <div class="card-title">3B. Lockstep Open-World Survival Trajectory</div>
          <div class="card-note">Mining rate (blocks / 10k ticks), unique items &amp; biomes across cycles</div>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="dot" style="background:#4ade80"></span>Mined / 10k</span>
          <span class="legend-item"><span class="dot" style="background:#38bdf8"></span>Items</span>
          <span class="legend-item"><span class="dot" style="background:#fbbf24"></span>Biomes</span>
        </div>
      </div>
      <svg id="svgSurvival" class="plot" viewBox="0 0 680 260"></svg>
      <div class="extrap-bar">
        <div class="extrap-item"><span>Peak Unique Items</span><strong>${survPeakItems}</strong></div>
        <div class="extrap-item"><span>Peak Biomes</span><strong>${survPeakBiomes}</strong></div>
        <div class="extrap-item"><span>Total Advancements</span><strong>${survTotalAdvs}</strong></div>
        <div class="extrap-item"><span>Cumulative Mined</span><strong>${survCumMined.toLocaleString()}</strong></div>
      </div>
    </div>
  </div>

  <!-- SECTION 4: 7-DOMAIN LIVE MINEBENCH BREAKDOWN -->
  <div class="card">
    <div class="card-head">
      <div class="card-title">4. Live MINEbench 7-Domain Breakdown &amp; Momentum</div>
      <div class="card-note">Latest pass rate, peak pass rate, and Last-5 iteration delta per gameplay domain</div>
    </div>
    <div id="domainGrid" class="domain-grid"></div>
  </div>

  <!-- SECTION 5: RECENT AUDIT LOGS -->
  <div class="card">
    <div class="card-head">
      <div class="card-title">5. Recent Rollout &amp; Iteration Audit Log</div>
      <div class="tabs">
        <button class="tab active" id="tabMine" onclick="switchAuditTab('mine')">MINEbench Iterations</button>
        <button class="tab" id="tabLock" onclick="switchAuditTab('lock')">Lockstep BPTT Updates</button>
      </div>
    </div>
    <div style="overflow-x:auto">
      <table id="auditTable"></table>
    </div>
  </div>
</div>

<div id="tooltip" class="tooltip"></div>

<script>
const DATA = ${JSON.stringify(payload)};
const tt = document.getElementById('tooltip');

function showTip(ev, html) {
  tt.innerHTML = html;
  tt.style.display = 'block';
  tt.style.left = Math.min(window.innerWidth - 290, ev.clientX + 14) + 'px';
  tt.style.top = Math.min(window.innerHeight - 140, ev.clientY + 14) + 'px';
}
function hideTip() { tt.style.display = 'none'; }

function svgEl(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}

function drawLineChart(svgId, cfg) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = '';
  const vb = svg.viewBox.baseVal;
  const W = vb.width, H = vb.height;
  const pad = { l: 48, r: 22, t: 22, b: 30 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  // Phase bands if provided
  if (cfg.bands) {
    for (const b of cfg.bands) {
      const x1 = cfg.mapX(b.from), x2 = cfg.mapX(b.to);
      if (x2 > pad.l && x1 < W - pad.r) {
        const cx1 = Math.max(pad.l, x1), cx2 = Math.min(W - pad.r, x2);
        svg.appendChild(svgEl('rect', { x: cx1, y: pad.t, width: Math.max(0, cx2 - cx1), height: ph, fill: b.fill }));
        svg.appendChild(svgEl('text', { x: cx1 + 6, y: pad.t + 14, fill: '#64748b', 'font-size': 10, 'font-weight': 600 }, b.label));
      }
    }
  }

  // Y grid
  const yTicks = cfg.yTicks || [0, 25, 50, 75, 100];
  for (const v of yTicks) {
    const yy = cfg.mapY(v);
    svg.appendChild(svgEl('line', { x1: pad.l, y1: yy, x2: W - pad.r, y2: yy, stroke: '#1e293b', 'stroke-dasharray': v === 0 ? '' : '3,3' }));
    svg.appendChild(svgEl('text', { x: pad.l - 6, y: yy + 3.5, fill: '#94a3b8', 'font-size': 10, 'text-anchor': 'end' }, cfg.yFmt ? cfg.yFmt(v) : v));
  }

  if (cfg.empty) {
    svg.appendChild(svgEl('text', { x: W / 2, y: H / 2, fill: '#64748b', 'font-size': 13, 'text-anchor': 'middle' }, cfg.empty));
    return;
  }

  // X ticks
  if (cfg.xTicks) {
    for (const xt of cfg.xTicks) {
      const xx = cfg.mapX(xt.val);
      svg.appendChild(svgEl('text', { x: xx, y: H - 8, fill: '#94a3b8', 'font-size': 10, 'text-anchor': 'middle' }, xt.label));
    }
  }

  // Trend projection line
  if (cfg.projection && cfg.projection.length === 2) {
    const [p0, p1] = cfg.projection;
    svg.appendChild(svgEl('line', {
      x1: cfg.mapX(p0.x), y1: cfg.mapY(p0.y), x2: cfg.mapX(p1.x), y2: cfg.mapY(p1.y),
      stroke: '#38bdf8', 'stroke-width': 1.8, 'stroke-dasharray': '6,4', opacity: 0.85
    }));
  }

  // Series
  for (const s of cfg.series) {
    if (!s.pts.length) continue;
    const d = s.pts.map((p, i) => (i === 0 ? 'M' : 'L') + cfg.mapX(p.x).toFixed(1) + ' ' + cfg.mapY(p.y).toFixed(1)).join(' ');
    svg.appendChild(svgEl('path', {
      d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2.2,
      'stroke-dasharray': s.dash || '', opacity: s.opacity || 1
    }));
    if (s.pts.length <= 60) {
      for (const p of s.pts) {
        const c = svgEl('circle', { cx: cfg.mapX(p.x), cy: cfg.mapY(p.y), r: 3.3, fill: s.color, style: 'cursor:pointer' });
        c.addEventListener('mousemove', (ev) => showTip(ev, p.tip || (s.name + ': ' + p.y.toFixed(1))));
        c.addEventListener('mouseleave', hideTip);
        svg.appendChild(c);
      }
    }
  }
}

// 1. Render Live MINEbench + Extrapolation
(function() {
  const hist = DATA.history || [];
  const minX = 1;
  const latestX = hist.length ? Math.max(...hist.map(h => h.iteration)) : 10;
  const maxX = Math.max(20, Math.ceil(latestX * 1.25));
  const mapX = (x) => 48 + ((x - minX) / Math.max(1, maxX - minX)) * (1200 - 70);
  const mapY = (y) => 22 + (1 - Math.max(0, Math.min(100, y)) / 100) * (300 - 52);

  const proj = [];
  if (hist.length >= 2 && DATA.mineTrend) {
    const x0 = hist[Math.max(0, hist.length - 30)].iteration;
    const y0 = Math.max(0, Math.min(100, DATA.mineTrend.slope * x0 + DATA.mineTrend.intercept));
    const y1 = Math.max(0, Math.min(100, DATA.mineTrend.slope * maxX + DATA.mineTrend.intercept));
    proj.push({ x: x0, y: y0 }, { x: maxX, y: y1 });
  }

  const xTicks = [];
  const step = Math.max(1, Math.round(maxX / 8));
  for (let x = 1; x <= maxX; x += step) xTicks.push({ val: x, label: 'I' + x });

  drawLineChart('svgMinebench', {
    empty: hist.length === 0 ? 'No completed server.jar MINEbench iterations yet — run train_agent.bat or train_all.bat' : null,
    mapX, mapY, xTicks,
    yTicks: [0, 25, 50, 75, 100], yFmt: v => v + '%',
    bands: [
      { from: 1, to: 50, fill: 'rgba(251,191,36,0.04)', label: 'Exploratory (1-50)' },
      { from: 50, to: 200, fill: 'rgba(96,165,250,0.04)', label: 'Ramp (51-200)' },
      { from: 200, to: 400, fill: 'rgba(167,139,250,0.04)', label: 'Competence (201-400)' },
      { from: 400, to: 600, fill: 'rgba(74,222,128,0.04)', label: 'Mastery (401+)' },
    ],
    projection: proj,
    series: [
      { name: 'Score', color: '#60a5fa', pts: hist.map(h => ({ x: h.iteration, y: h.meanScore, tip: '<b>Iter #' + h.iteration + '</b><br>Score: ' + h.meanScore.toFixed(1) + '<br>Pass: ' + h.passRate.toFixed(1) + '%' })) },
      { name: 'Pass%', color: '#4ade80', pts: hist.map(h => ({ x: h.iteration, y: h.passRate, tip: '<b>Iter #' + h.iteration + '</b><br>Pass: ' + h.passRate.toFixed(1) + '% (' + h.tasksPassed + '/' + h.totalTasks + ')' })) },
      { name: 'HeldOut', color: '#f472b6', dash: '4,3', pts: hist.filter(h => typeof h.heldOutMeanScore === 'number').map(h => ({ x: h.iteration, y: h.heldOutMeanScore, tip: '<b>Iter #' + h.iteration + '</b><br>Held-out Score: ' + h.heldOutMeanScore.toFixed(1) })) },
      { name: 'MA5', color: '#fbbf24', width: 1.6, pts: hist.map((h, i) => ({ x: h.iteration, y: DATA.mineTrend.movingAvg[i] || h.passRate })) },
    ]
  });
})();

// 2A. Brain 1 Lockstep Win Rate + Curriculum
(function() {
  const rows = DATA.lockstepHist || [];
  const rowX = (r) => ((r.cum_steps != null ? r.cum_steps : r.total_steps) / 1000);
  const xs = rows.map(rowX);
  const maxX = xs.length ? Math.max(2, Math.max(...xs) * 1.2) : 10;
  const mapX = (x) => 48 + (x / Math.max(0.1, maxX)) * (680 - 70);
  const mapY = (y) => 22 + (1 - Math.max(0, Math.min(100, y)) / 100) * (260 - 52);

  const proj = [];
  if (rows.length >= 2 && DATA.lsTrend) {
    const x0 = xs[Math.max(0, xs.length - 30)];
    const y0 = Math.max(0, Math.min(100, DATA.lsTrend.slope * x0 + DATA.lsTrend.intercept));
    const y1 = Math.max(0, Math.min(100, DATA.lsTrend.slope * maxX + DATA.lsTrend.intercept));
    proj.push({ x: x0, y: y0 }, { x: maxX, y: y1 });
  }
  const xTicks = [];
  for (let i = 0; i <= 4; i++) {
    const v = (maxX * i) / 4;
    xTicks.push({ val: v, label: v >= 1000 ? (v / 1000).toFixed(2) + 'M' : v.toFixed(1) + 'k' });
  }
  drawLineChart('svgLockstepWin', {
    empty: rows.length === 0 ? 'No Lockstep history yet — run train_lockstep.bat' : null,
    mapX, mapY, xTicks, yTicks: [0, 25, 50, 75, 100], yFmt: v => v + '%',
    projection: proj,
    series: [
      { name: 'Win%', color: '#4ade80', pts: rows.map(r => ({ x: rowX(r), y: r.win_rate_pct, tip: '<b>' + ((r.cum_steps != null ? r.cum_steps : r.total_steps).toLocaleString()) + ' cum ticks</b> (run: ' + r.total_steps.toLocaleString() + ')<br>Win: ' + r.win_rate_pct.toFixed(1) + '%<br>Diff: ' + r.mean_difficulty.toFixed(2) })) },
      { name: 'Diff', color: '#fbbf24', dash: '4,3', pts: rows.map(r => ({ x: rowX(r), y: (r.mean_difficulty / 3) * 100 })) },
    ]
  });
})();

// 2B. PPO Health Diagnostics
(function() {
  const rows = DATA.lockstepHist || [];
  const rowX = (r) => ((r.cum_steps != null ? r.cum_steps : r.total_steps) / 1000);
  const xs = rows.map(rowX);
  const maxX = xs.length ? Math.max(1, Math.max(...xs)) : 10;
  const mapX = (x) => 48 + (x / Math.max(0.1, maxX)) * (680 - 70);
  const mapY = (y) => 22 + (1 - Math.max(-0.5, Math.min(1.5, y) + 0.5) / 2.0) * (260 - 52);
  const xTicks = [];
  for (let i = 0; i <= 4; i++) {
    const v = (maxX * i) / 4;
    xTicks.push({ val: v, label: v >= 1000 ? (v / 1000).toFixed(2) + 'M' : v.toFixed(1) + 'k' });
  }
  drawLineChart('svgPpoHealth', {
    empty: rows.length === 0 ? 'No BPTT PPO updates recorded yet' : null,
    mapX, mapY, xTicks, yTicks: [-0.5, 0, 0.5, 1.0, 1.5], yFmt: v => v.toFixed(1),
    series: [
      { name: 'EV', color: '#38bdf8', pts: rows.map(r => ({ x: rowX(r), y: r.explained_var, tip: 'EV: ' + r.explained_var.toFixed(3) })) },
      { name: 'Ent/10', color: '#a78bfa', pts: rows.map(r => ({ x: rowX(r), y: r.entropy / 10, tip: 'Entropy: ' + r.entropy.toFixed(2) })) },
      { name: 'FeasBCE', color: '#f87171', pts: rows.map(r => ({ x: rowX(r), y: r.feas_loss, tip: 'Feas BCE: ' + r.feas_loss.toFixed(3) })) },
      { name: 'ValLoss', color: '#fb923c', dash: '3,3', pts: rows.map(r => ({ x: rowX(r), y: Math.min(1.5, r.val_loss), tip: 'Val Loss: ' + r.val_loss.toFixed(3) })) },
    ]
  });
})();

// 3A. Arena Curriculum & Transfer Matrix
(function() {
  const tbody = document.querySelector('#arenaTable tbody');
  const diffs = DATA.lockstepSummary?.curriculum_difficulty || {};
  const stats = DATA.lockstepSummary?.per_arena_stats || {};
  const tPer = DATA.transferEval?.lockstep_transfer?.per_arena || {};
  tbody.innerHTML = DATA.lockstepArenas.map(a => {
    const d = diffs[a] ?? 0;
    const st = stats[a] || { passed: 0, total: 0 };
    const gymPct = st.total > 0 ? ((st.passed / st.total) * 100).toFixed(1) + '% (' + st.passed + '/' + st.total + ')' : '—';
    const tr = tPer[a];
    const trTxt = tr ? tr.pass_rate_pct.toFixed(1) + '% (' + tr.passed + '/' + tr.total + ')' : '—';
    return '<tr><td><code>' + a + '</code></td><td><span class="pill pill-ok">D' + d + '/3</span></td><td>' + gymPct + '</td><td>' + trTxt + '</td></tr>';
  }).join('');
})();

// 3B. Lockstep Survival Trajectory
(function() {
  const rows = DATA.survivalHist || [];
  const rowX = (r) => ((r.cum_steps != null ? r.cum_steps : r.total_steps) / 1000);
  const rowRate = (r) => (r.mined_per_10k != null ? r.mined_per_10k : 0);
  const xs = rows.map(rowX);
  const maxX = xs.length ? Math.max(1, Math.max(...xs)) : 10;
  const maxY = rows.length ? Math.max(15, ...rows.map(r => Math.max(r.unique_items, r.unique_biomes, rowRate(r)))) : 20;
  const mapX = (x) => 48 + (x / Math.max(0.1, maxX)) * (680 - 70);
  const mapY = (y) => 22 + (1 - Math.max(0, Math.min(maxY, y)) / maxY) * (260 - 52);
  const xTicks = [];
  for (let i = 0; i <= 4; i++) {
    const v = (maxX * i) / 4;
    xTicks.push({ val: v, label: v >= 1000 ? (v / 1000).toFixed(2) + 'M' : v.toFixed(1) + 'k' });
  }
  drawLineChart('svgSurvival', {
    empty: rows.length === 0 ? 'No Lockstep Survival updates yet — run train_lockstep_survival.bat' : null,
    mapX, mapY, xTicks,
    yTicks: [0, Math.round(maxY * 0.25), Math.round(maxY * 0.5), Math.round(maxY * 0.75), Math.ceil(maxY)],
    series: [
      { name: 'Mined/10k', color: '#4ade80', pts: rows.map(r => ({ x: rowX(r), y: rowRate(r), tip: 'Mined/10k: ' + rowRate(r).toFixed(1) + '<br>Cum Mined: ' + (r.cum_blocks_mined != null ? r.cum_blocks_mined : r.blocks_mined).toLocaleString() })) },
      { name: 'Items', color: '#38bdf8', pts: rows.map(r => ({ x: rowX(r), y: r.unique_items, tip: 'Items: ' + r.unique_items })) },
      { name: 'Biomes', color: '#fbbf24', pts: rows.map(r => ({ x: rowX(r), y: r.unique_biomes, tip: 'Biomes: ' + r.unique_biomes })) },
    ]
  });
})();

// 4. 7-Domain MINEbench Cards
(function() {
  const grid = document.getElementById('domainGrid');
  const hist = DATA.history || [];
  grid.innerHTML = DATA.domainBuckets.map(dom => {
    const color = DATA.domainColors[dom] || '#38bdf8';
    const pts = hist.filter(h => h.domainBreakdown && h.domainBreakdown[dom]).map(h => h.domainBreakdown[dom]);
    const latest = pts.length ? pts[pts.length - 1] : { passed: 0, total: 0, passRate: 0, meanScore: 0 };
    const peak = pts.length ? Math.max(...pts.map(p => p.passRate)) : 0;
    const last5 = pts.slice(-5);
    const prev5 = pts.slice(-10, -5);
    const avgL = last5.length ? last5.reduce((s, p) => s + p.passRate, 0) / last5.length : 0;
    const avgP = prev5.length ? prev5.reduce((s, p) => s + p.passRate, 0) / prev5.length : avgL;
    const delta = prev5.length ? avgL - avgP : 0;
    return '<div class="domain-card">' +
      '<div style="display:flex;justify-content:space-between;align-items:center">' +
        '<strong style="font-size:12.5px;color:' + color + '">' + dom + '</strong>' +
        '<span class="pill ' + (delta > 0.5 ? 'pill-ok' : delta < -0.5 ? 'pill-bad' : 'pill-warn') + '">' + (delta >= 0 ? '+' : '') + delta.toFixed(1) + '%</span>' +
      '</div>' +
      '<div style="font-size:22px;font-weight:700;margin:6px 0 2px">' + latest.passRate.toFixed(1) + '%</div>' +
      '<div style="font-size:11.5px;color:var(--muted)">Score ' + latest.meanScore.toFixed(1) + ' · ' + latest.passed + '/' + latest.total + ' · Peak ' + peak.toFixed(1) + '%</div>' +
      '<div class="progress-bg"><div class="progress-fill" style="width:' + Math.min(100, latest.passRate) + '%;background:' + color + '"></div></div>' +
    '</div>';
  }).join('');
})();

// 5. Audit Table Tabs
function switchAuditTab(kind) {
  document.getElementById('tabMine').classList.toggle('active', kind === 'mine');
  document.getElementById('tabLock').classList.toggle('active', kind === 'lock');
  const tbl = document.getElementById('auditTable');
  if (kind === 'mine') {
    const rows = [...(DATA.history || [])].reverse().slice(0, 20);
    tbl.innerHTML = '<thead><tr><th>Iter</th><th>Score</th><th>Pass%</th><th>Held-Out</th><th>Survival Tier</th><th>Milestone / Note</th></tr></thead><tbody>' +
      (rows.length ? rows.map(h =>
        '<tr><td><b>I' + h.iteration + '</b></td><td>' + h.meanScore.toFixed(1) + '</td><td>' + h.passRate.toFixed(1) + '% (' + h.tasksPassed + '/' + h.totalTasks + ')</td><td>' + (typeof h.heldOutMeanScore === 'number' ? h.heldOutMeanScore.toFixed(1) : '—') + '</td><td>' + (h.survivalCampaign?.techTierReached || '—') + '</td><td>' + (h.milestone || '') + '</td></tr>'
      ).join('') : '<tr><td colspan="6" style="color:var(--muted)">No MINEbench iterations recorded yet.</td></tr>') + '</tbody>';
  } else {
    const rows = [...(DATA.lockstepHist || [])].reverse().slice(0, 25);
    tbl.innerHTML = '<thead><tr><th>Update</th><th>Ticks</th><th>TPS</th><th>Win%</th><th>Diff</th><th>Rew</th><th>EV</th><th>Entropy</th><th>FeasBCE</th></tr></thead><tbody>' +
      (rows.length ? rows.map(r =>
        '<tr><td>#' + r.ppo_update + '</td><td>' + r.total_steps.toLocaleString() + '</td><td>' + r.tps.toFixed(0) + '</td><td>' + r.win_rate_pct.toFixed(1) + '%</td><td>' + r.mean_difficulty.toFixed(2) + '</td><td>' + r.mean_rew.toFixed(4) + '</td><td>' + r.explained_var.toFixed(3) + '</td><td>' + r.entropy.toFixed(2) + '</td><td>' + r.feas_loss.toFixed(3) + '</td></tr>'
      ).join('') : '<tr><td colspan="9" style="color:var(--muted)">No Lockstep BPTT PPO updates recorded yet.</td></tr>') + '</tbody>';
  }
}
switchAuditTab((DATA.lockstepHist || []).length > (DATA.history || []).length ? 'lock' : 'mine');

function exportSummaryJson() {
  const blob = new Blob([JSON.stringify(DATA, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'neurocraft_v3_telemetry_snapshot.json';
  a.click();
}
</script>
</body>
</html>`;
}

export function generateTrainingVisuals(): void {
  const rootDir = process.cwd();
  const resultsDir = path.resolve(rootDir, 'minebench', 'results');
  const neuralResultsDir = path.resolve(rootDir, 'neural_lab', 'results');
  const ckptDir = path.resolve(rootDir, 'neural_lab', 'checkpoints');

  const statePath = path.join(resultsDir, 'training_state.json');
  const replayPath = path.join(resultsDir, 'rl_replay_buffer.jsonl');

  const state: PersistentTrainingState = readJsonSafe<PersistentTrainingState>(statePath) || {
    sessionCount: 0,
    currentIteration: 0,
    totalEpisodesPlayed: 0,
    bestPassRate: 0,
    bestMeanScore: 0,
    bestIteration: 0,
    latestMeanScore: 0,
    latestPassRate: 0,
    latestReward: 0,
    lastSavedAt: new Date().toISOString(),
    history: [],
  };

  const history: IterationRecord[] = state.history || [];
  backfillHistoricalDomains(history, replayPath);

  const lockstepHist = accumulateMonotonicSteps(
    readJsonlSafe<LockstepHistoryRow>(path.join(neuralResultsDir, 'lockstep_history.jsonl'), 20000)
  );
  const lockstepSummary = readJsonSafe<any>(path.join(neuralResultsDir, 'lockstep_motor_summary.json'));
  const survivalHist = enrichSurvivalHistory(
    accumulateMonotonicSteps(
      readJsonlSafe<LockstepSurvivalRow>(path.join(neuralResultsDir, 'lockstep_survival_history.jsonl'), 20000)
    )
  );
  const survivalSummary = readJsonSafe<any>(path.join(neuralResultsDir, 'lockstep_survival_summary.json'));
  const transferEval = readJsonSafe<any>(path.join(neuralResultsDir, 'transfer_eval.json'));

  const stage2Avail =
    countJsonlLines(path.join(resultsDir, 'grpo_verified_trajectories.jsonl')) +
    countJsonlLines(path.join(resultsDir, 'dpo_pairs.jsonl'));

  const checkpoints = {
    bc: fs.existsSync(path.join(ckptDir, 'motor_policy_bc.pt')),
    latest: fs.existsSync(path.join(ckptDir, 'motor_policy_latest.pt')),
    best: fs.existsSync(path.join(ckptDir, 'motor_policy_best.pt')),
  };

  fs.mkdirSync(resultsDir, { recursive: true });

  // 1. Export CSV
  const csvPath = path.join(resultsDir, 'training_history.csv');
  const csvRows = [
    'iteration,phase,timestamp,mean_score,pass_rate_pct,tasks_passed,total_tasks,held_out_score,held_out_pass_pct,slm_initial_loss,slm_final_loss,survival_tier,survival_advancements,dragon_survival_score,milestone',
  ];
  for (const h of history) {
    csvRows.push(
      `${h.iteration},"${h.phase || ''}","${h.timestamp}",${h.meanScore},${h.passRate},${h.tasksPassed},${h.totalTasks},${h.heldOutMeanScore ?? ''},${h.heldOutPassRate ?? ''},${h.slmInitialLoss ?? ''},${h.slmFinalLoss ?? ''},"${h.survivalCampaign?.techTierReached ?? ''}",${h.survivalCampaign?.advancementsUnlocked?.length ?? ''},${h.dragonSurvivalScore ?? ''},"${h.milestone || ''}"`
    );
  }
  fs.writeFileSync(csvPath, csvRows.join('\n'), 'utf-8');

  // 2. Render SVG
  const svgPath = path.join(resultsDir, 'training_curves.svg');
  fs.writeFileSync(svgPath, renderSvgChart(history, lockstepHist, state), 'utf-8');

  // 3. Render Interactive v3 HTML Dashboard
  const htmlPath = path.join(resultsDir, 'training_dashboard.html');
  fs.writeFileSync(
    htmlPath,
    renderHtmlDashboard({
      history,
      state,
      lockstepHist,
      lockstepSummary,
      survivalHist,
      survivalSummary,
      transferEval,
      stage2Avail,
      checkpoints,
    }),
    'utf-8'
  );
  console.log(`[GraphGen v3] Updated ${htmlPath}, ${svgPath}, and ${csvPath}`);
}

if (require.main === module) {
  generateTrainingVisuals();
}
