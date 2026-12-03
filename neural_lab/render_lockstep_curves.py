"""
Renders the NeuroCraft Lockstep Bulk Motor RL telemetry curve (lockstep_curves.png)
from neural_lab/results/lockstep_history.jsonl.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "neural_lab" / "results"
HISTORY_PATH = RESULTS_DIR / "lockstep_history.jsonl"
OUT_PNG = RESULTS_DIR / "lockstep_curves.png"

BG_CONCRETE = "#d5d3cb"
BG_SLAB = "#fbfaf6"
INK = "#141414"
MUTED = "#555555"
GRID = "#d8d5cc"


def load_font(size: int):
    for p in ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_polyline(draw: ImageDraw.ImageDraw, pts: List[Tuple[float, float]], fill: str, width: int):
    if len(pts) == 1:
        x, y = pts[0]
        draw.ellipse([x - width * 2, y - width * 2, x + width * 2, y + width * 2], fill=fill)
        return
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=fill, width=width)


def render_lockstep_curves(history_path: Path = HISTORY_PATH, out_path: Path = OUT_PNG) -> bool:
    if not history_path.exists():
        return False
    rows: List[Dict] = []
    with open(history_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        return False

    S = 2
    W, H = 1200 * S, 860 * S
    img = Image.new("RGB", (W, H), BG_CONCRETE)
    draw = ImageDraw.Draw(img)
    f_title = load_font(14 * S)
    f_axis = load_font(11 * S)
    pad = 18 * S

    xs = [int(r.get("cumulative_chunks", i + 1)) for i, r in enumerate(rows)]
    min_x = min(xs)
    max_x = max(xs)
    span_x = max(1, max_x - min_x)

    bands = [
        (18 * S, 250 * S, "BAND-1 // LOCKSTEP MOTOR PASS RATE % & MEAN CHUNK REWARD"),
        (292 * S, 250 * S, "BAND-2 // 211.4M ACT AIM ACCURACY (GOLD vs ON-POLICY) & YAW STD (DEG)"),
        (566 * S, 260 * S, "BAND-3 // LOCKSTEP SIMULATION THROUGHPUT (ROLLOUT TPS & END-TO-END CHUNKS/S)"),
    ]

    for top, bh, title in bands:
        draw.rectangle([pad + 5 * S, top + 5 * S, W - pad + 5 * S, top + bh + 5 * S], fill=INK)
        draw.rectangle([pad, top, W - pad, top + bh], fill=BG_SLAB, outline=INK, width=2 * S)
        draw.rectangle([pad, top, W - pad, top + 30 * S], fill=INK)
        draw.text((pad + 12 * S, top + 7 * S), title, fill=BG_SLAB, font=f_title)

    def plot_box(top: int, bh: int):
        pl = pad + 62 * S
        pr = W - pad - 64 * S
        pt = top + 54 * S
        pb = top + bh - 28 * S
        draw.rectangle([pl, pt, pr, pb], fill="#f4f2ec", outline=INK, width=1 * S)
        return pl, pt, pr, pb

    # Band 1: Auto-zoomed Pass Rate % (left axis) + Mean Chunk Reward (right axis)
    pl, pt, pr, pb = plot_box(bands[0][0], bands[0][1])
    passes = [float(r.get("pass_rate_pct", 0.0)) for r in rows]
    det_evals = [float(r["eval_pass_rate_pct"]) for r in rows if r.get("eval_pass_rate_pct") is not None]
    rews = [float(r.get("mean_chunk_reward", 0.0)) for r in rows]
    raw_max_pass = max(passes + det_evals) if (passes or det_evals) else 0.0
    if raw_max_pass <= 4.0:
        max_pass = 5.0
    elif raw_max_pass <= 8.0:
        max_pass = 10.0
    elif raw_max_pass <= 20.0:
        max_pass = 25.0
    elif raw_max_pass <= 40.0:
        max_pass = 50.0
    else:
        max_pass = 100.0
    min_rew = min(rews) if rews else -0.2
    max_rew = max(rews) if rews else 0.1
    pad_rew = max(0.02, (max_rew - min_rew) * 0.15)
    rew_lo = min_rew - pad_rew
    rew_hi = max_rew + pad_rew
    rew_span = max(1e-4, rew_hi - rew_lo)

    det_str = f"   |   AMBER: DET EVAL ({det_evals[-1]:.1f}%)" if det_evals else ""
    draw.text(
        (pl, bands[0][0] + 35 * S),
        f"GREEN: PASS % (0-{max_pass:.0f}%){det_str}   |   BLUE: REW ({rew_lo:+.2f}..{rew_hi:+.2f})   |   LATEST: {rews[-1]:+.4f}",
        fill=MUTED,
        font=f_axis,
    )
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = pb - frac * (pb - pt)
        draw.line([(pl, yy), (pr, yy)], fill=GRID, width=1 * S)
        draw.text((pl - 48 * S, yy - 6 * S), f"{max_pass * frac:4.1f}%", fill="#15803d", font=f_axis)
        rv = rew_lo + frac * rew_span
        draw.text((pr + 6 * S, yy - 6 * S), f"{rv:+.3f}", fill="#2563eb", font=f_axis)
    if rew_lo < 0.0 < rew_hi:
        y_zero = pb - ((0.0 - rew_lo) / rew_span) * (pb - pt)
        draw.line([(pl, y_zero), (pr, y_zero)], fill="#93c5fd", width=1 * S)
    map_x = lambda x: pl + ((x - min_x) / span_x) * (pr - pl)
    pts_pass = [(map_x(x), pb - (max(0.0, min(max_pass, float(r.get("pass_rate_pct", 0.0)))) / max_pass) * (pb - pt)) for x, r in zip(xs, rows)]
    pts_det = [(map_x(x), pb - (max(0.0, min(max_pass, float(r["eval_pass_rate_pct"]))) / max_pass) * (pb - pt)) for x, r in zip(xs, rows) if r.get("eval_pass_rate_pct") is not None]
    pts_rew = [(map_x(x), pb - (max(0.0, min(1.0, (float(r.get("mean_chunk_reward", 0.0)) - rew_lo) / rew_span))) * (pb - pt)) for x, r in zip(xs, rows)]
    draw_polyline(draw, pts_rew, "#2563eb", 3 * S)
    draw_polyline(draw, pts_pass, "#15803d", 3 * S)
    if pts_det:
        draw_polyline(draw, pts_det, "#d97706", 3 * S)

    # Band 2: Aim Error & Yaw Std (0..16 deg)
    pl, pt, pr, pb = plot_box(bands[1][0], bands[1][1])
    draw.text((pl, bands[1][0] + 35 * S), "RED: GOLD AIM ERR (DEG)   |   ORANGE: ON-POLICY AIM ERR   |   PURPLE: YAW STD (DEG)", fill=MUTED, font=f_axis)
    for v in [0, 4, 8, 12, 16]:
        yy = pb - (v / 16.0) * (pb - pt)
        draw.line([(pl, yy), (pr, yy)], fill=GRID, width=1 * S)
        draw.text((pl - 42 * S, yy - 6 * S), f"{v:2d}d", fill=MUTED, font=f_axis)
    pts_g = [(map_x(x), pb - (max(0.0, min(16.0, float(r.get("gold_aim_error_deg", 0.0)))) / 16.0) * (pb - pt)) for x, r in zip(xs, rows)]
    pts_o = [(map_x(x), pb - (max(0.0, min(16.0, float(r.get("onpolicy_aim_error_deg", 0.0)))) / 16.0) * (pb - pt)) for x, r in zip(xs, rows)]
    pts_s = [(map_x(x), pb - (max(0.0, min(16.0, float(r.get("aim_yaw_std_deg", 0.0)))) / 16.0) * (pb - pt)) for x, r in zip(xs, rows)]
    draw_polyline(draw, pts_o, "#ea580c", 2 * S)
    draw_polyline(draw, pts_s, "#7c3aed", 2 * S)
    draw_polyline(draw, pts_g, "#b91c1c", 3 * S)

    # Band 3: Throughput TPS (0..3000) & E2E chunks/s * 20
    pl, pt, pr, pb = plot_box(bands[2][0], bands[2][1])
    max_tps = max(2500.0, max(float(r.get("rollout_tps", 0.0)) for r in rows) * 1.15)
    draw.text((pl, bands[2][0] + 35 * S), f"TEAL: ROLLOUT TPS (MAX {max_tps:.0f})   |   DARK: E2E CHUNKS/S x 20   |   X: {min_x}..{max_x} CHUNKS", fill=MUTED, font=f_axis)
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = pb - frac * (pb - pt)
        draw.line([(pl, yy), (pr, yy)], fill=GRID, width=1 * S)
        draw.text((pl - 52 * S, yy - 6 * S), f"{int(max_tps * frac):4d}", fill=MUTED, font=f_axis)
    pts_tps = [(map_x(x), pb - (max(0.0, min(max_tps, float(r.get("rollout_tps", 0.0)))) / max_tps) * (pb - pt)) for x, r in zip(xs, rows)]
    pts_e2e = [(map_x(x), pb - (max(0.0, min(max_tps, float(r.get("e2e_cps", 0.0)) * 20.0)) / max_tps) * (pb - pt)) for x, r in zip(xs, rows)]
    draw_polyline(draw, pts_tps, "#0f766e", 3 * S)
    draw_polyline(draw, pts_e2e, INK, 2 * S)

    img = img.resize((1200, 860), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    print(f"[Lockstep] Saved curve plot to {out_path} ({len(rows)} points)")
    return True


if __name__ == "__main__":
    render_lockstep_curves()
