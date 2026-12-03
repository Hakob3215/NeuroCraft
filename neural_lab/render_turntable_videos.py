"""
Curates real NeuroCraft episodes across Passing (Wins), In-Between (Partial Progress),
and Failing (Exploratory) tiers and renders 3 native 1080p Full HD streams
(3rd-Person Back, Front Isometric, 1st-Person POV) via the Mojang 1.20.4 Fabric client.
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg

ROOT_DIR = Path(__file__).resolve().parent.parent
FABRIC_MOD_DIR = ROOT_DIR / "lockstep_sim" / "fabric_mod"
GRADLE_BAT = ROOT_DIR / ".runtime" / "gradle" / "gradle-8.10.2" / "bin" / "gradle.bat"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "web_demo" / "videos"
JOB_PATH = ROOT_DIR / "scratch" / "turntable_job.json"

FOLLOW_ARENAS = {"open_world_survival", "agility_sky_parkour", "agility_ravine_bridge"}


def _load_episodes(input_dirs: List[Path]) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    seen_sigs = set()
    for d in input_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json.gz")):
            if p.name == "manifest.json":
                continue
            try:
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    data = json.load(f)
                ticks = int(data.get("duration_ticks", 0) or 0)
                if ticks < 8:
                    continue
                sig = (
                    data.get("arena_type"),
                    ticks,
                    round(float(data.get("total_reward", 0.0) or 0.0), 3),
                    round(float(data.get("total_damage", 0.0) or 0.0), 2),
                    len(data.get("world_blocks", [])),
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)

                arena = str(data.get("arena_type", "combat_zombie_skirmish"))
                passed = bool(data.get("passed", False))
                dmg = float(data.get("total_damage", 0.0) or 0.0)
                placed = int(data.get("total_blocks_placed", 0) or 0)
                mined = int(data.get("total_blocks_mined", 0) or 0)
                rew = float(data.get("total_reward", 0.0) or 0.0)
                title = str(data.get("title") or arena)
                summary = str(data.get("summary") or "")
                mode = str(data.get("mode") or "gym")

                progress_score = dmg * 2.0 + (placed + mined) * 5.0 + min(20.0, ticks / 15.0) + max(0.0, rew) * 10.0
                biomes = [str(b) for b in (data.get("biomes_visited") or [])]
                if arena == "open_world_survival" and any("ocean" in b or "deep" in b for b in biomes):
                    progress_score -= 100.0
                if arena == "open_world_survival" and any("forest" in b or "meadow" in b or "plains" in b for b in biomes):
                    progress_score += 40.0

                episodes.append({
                    "path": str(p.resolve()),
                    "src_tag": d.name,
                    "raw_id": p.name[:-8],
                    "arena_type": arena,
                    "mode": mode,
                    "title": title,
                    "summary": summary,
                    "passed": passed,
                    "total_reward": round(rew, 4),
                    "total_damage": round(dmg, 1),
                    "blocks_placed": placed,
                    "blocks_mined": mined,
                    "duration_ticks": ticks,
                    "duration_sec": round(ticks / 20.0, 2),
                    "progress_score": round(progress_score, 3),
                    "cameraMode": "follow" if arena in FOLLOW_ARENAS else "isometric",
                })
            except Exception as exc:
                print(f"[turntable] Skipping unreadable replay {p}: {exc}")
    return episodes


def _curate_tiers(
    pool: List[Dict[str, Any]],
    n_pass: int = 4,
    n_partial: int = 3,
    n_fail: int = 2,
) -> List[Dict[str, Any]]:
    passing = [e for e in pool if e["passed"]]
    non_pass = [e for e in pool if not e["passed"]]

    # Prefer diverse arenas among wins, ranked by reward & action richness
    passing.sort(key=lambda e: (e["total_reward"], e["total_damage"], e["duration_ticks"]), reverse=True)
    selected_pass: List[Dict[str, Any]] = []
    used_arenas_pass = set()
    for e in passing:
        if len(selected_pass) >= n_pass:
            break
        if e["arena_type"] not in used_arenas_pass:
            selected_pass.append(e)
            used_arenas_pass.add(e["arena_type"])
    for e in passing:
        if len(selected_pass) >= n_pass:
            break
        if e not in selected_pass:
            selected_pass.append(e)

    # Sort non-passing by progress_score: top go to In-Between, lowest/shortest/negative go to Fails
    non_pass.sort(key=lambda e: e["progress_score"], reverse=True)
    selected_partial: List[Dict[str, Any]] = []
    used_arenas_part = set()
    for e in non_pass:
        if len(selected_partial) >= n_partial:
            break
        if e["arena_type"] not in used_arenas_part:
            selected_partial.append(e)
            used_arenas_part.add(e["arena_type"])
    for e in non_pass:
        if len(selected_partial) >= n_partial:
            break
        if e not in selected_partial:
            selected_partial.append(e)

    remaining_fails = [e for e in non_pass if e not in selected_partial]
    non_surv_fails = [e for e in remaining_fails if e["arena_type"] != "open_world_survival"]
    fail_pool = non_surv_fails if len(non_surv_fails) >= n_fail else remaining_fails
    fail_pool.sort(key=lambda e: (e["arena_type"] == "open_world_survival", e["progress_score"], e["duration_ticks"]))
    selected_fail: List[Dict[str, Any]] = []
    used_arenas_fail = set()
    for e in fail_pool:
        if len(selected_fail) >= n_fail:
            break
        if e["arena_type"] not in used_arenas_fail:
            selected_fail.append(e)
            used_arenas_fail.add(e["arena_type"])
    for e in fail_pool:
        if len(selected_fail) >= n_fail:
            break
        if e not in selected_fail:
            selected_fail.append(e)

    curated: List[Dict[str, Any]] = []
    for idx, (tier, bucket) in enumerate([("pass", selected_pass), ("partial", selected_partial), ("fail", selected_fail)]):
        for j, ep in enumerate(bucket):
            item = dict(ep)
            item["tier"] = tier
            item["id"] = f"{tier}_{j+1:02d}_{ep['arena_type']}"
            item["category"] = (
                "survival" if ep["arena_type"] == "open_world_survival"
                else ("parkour" if ep["arena_type"].startswith("agility_") else "combat")
            )
            curated.append(item)
    return curated


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate and render 4-angle 2x2 HD Orbit + 720p POV MP4s via Minecraft 1.20.4 client")
    parser.add_argument("--input-dirs", nargs="+", required=True, help="Directories with recorded *.json.gz episodes")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Destination web_demo/videos directory")
    parser.add_argument("--pass-count", type=int, default=4)
    parser.add_argument("--partial-count", type=int, default=3)
    parser.add_argument("--fail-count", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Optional max episodes to render (e.g., 1 for smoke test)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    input_dirs = [Path(d).resolve() for d in args.input_dirs]

    pool = _load_episodes(input_dirs)
    print(f"[turntable] Loaded {len(pool)} unique episodes ({sum(1 for e in pool if e['passed'])} passing, {sum(1 for e in pool if not e['passed'])} non-passing)")
    if not pool:
        print("[turntable] ERROR: No episodes found in input dirs.")
        return 1

    curated = _curate_tiers(pool, args.pass_count, args.partial_count, args.fail_count)
    if args.limit > 0:
        curated = curated[: args.limit]

    print(
        f"[turntable] Curated {len(curated)} episodes -> "
        f"pass={sum(1 for e in curated if e['tier']=='pass')}, "
        f"partial={sum(1 for e in curated if e['tier']=='partial')}, "
        f"fail={sum(1 for e in curated if e['tier']=='fail')}"
    )

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    JOB_PATH.parent.mkdir(parents=True, exist_ok=True)
    job_spec = {
        "ffmpegPath": ffmpeg_exe,
        "outputDir": str(out_dir),
        "episodes": [
            {
                "id": e["id"],
                "inputJsonGz": e["path"],
                "cameraMode": e["cameraMode"],
                "title": e["title"],
                "category": e["category"],
                "tier": e["tier"],
                "summary": e["summary"],
            }
            for e in curated
        ],
    }
    JOB_PATH.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")

    # Clear old rendered assets when doing full (non-smoke) export
    if args.limit == 0:
        for old in out_dir.iterdir():
            if old.suffix in {".mp4", ".json"}:
                old.unlink()

    env = os.environ.copy()
    env["NEUROCRAFT_TURNTABLE_JOB"] = str(JOB_PATH.resolve())
    cmd = [
        str(GRADLE_BAT),
        "runClient",
        "--no-daemon",
        "--console=plain",
        f"-Dneurocraft.turntable.job={JOB_PATH.resolve()}",
    ]
    print(f"[turntable] Launching Mojang 1.20.4 Fabric Client to render {len(curated)} episodes...")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(FABRIC_MOD_DIR), env=env, check=False)
    elapsed = time.perf_counter() - t0
    print(f"[turntable] Minecraft client exited with code {res.returncode} in {elapsed:.1f}s")
    if res.returncode != 0:
        return res.returncode

    manifest_items: List[Dict[str, Any]] = []
    for e in curated:
        back_p = out_dir / f"{e['id']}_back.mp4"
        front_p = out_dir / f"{e['id']}_front.mp4"
        pov_p = out_dir / f"{e['id']}_pov.mp4"
        tel_p = out_dir / f"{e['id']}.telemetry.json"
        if (
            not back_p.exists() or back_p.stat().st_size < 1024
            or not front_p.exists() or front_p.stat().st_size < 1024
            or not pov_p.exists() or pov_p.stat().st_size < 1024
        ):
            print(f"[turntable] WARNING: Missing/empty output for {e['id']}; skipping from manifest.")
            continue
        rendered_duration_sec = e["duration_sec"]
        summary_text = e["summary"]
        if tel_p.exists():
            try:
                tel_meta = json.loads(tel_p.read_text(encoding="utf-8")).get("meta", {})
                if isinstance(tel_meta.get("durationSec"), (int, float)) and tel_meta["durationSec"] > 0:
                    rendered_duration_sec = round(float(tel_meta["durationSec"]), 2)
                    if abs(rendered_duration_sec - e["duration_sec"]) >= 0.5:
                        summary_text = summary_text.replace(
                            f"({int(round(e['duration_sec']))}s)",
                            f"({int(round(rendered_duration_sec))}s)",
                        )
            except Exception:
                pass
        manifest_items.append({
            "id": e["id"],
            "title": e["title"],
            "tier": e["tier"],
            "category": e["category"],
            "cameraMode": e["cameraMode"],
            "passed": e["passed"],
            "durationSec": rendered_duration_sec,
            "totalReward": e["total_reward"],
            "totalDamage": e["total_damage"],
            "blocksPlaced": e["blocks_placed"],
            "blocksMined": e["blocks_mined"],
            "summary": summary_text,
            "backVideo": back_p.name,
            "frontVideo": front_p.name,
            "povVideo": pov_p.name,
            "telemetry": tel_p.name if tel_p.exists() else None,
        })

    manifest = {
        "version": "1.20.4",
        "resolution": {"width": 1920, "height": 1080},
        "views": ["back", "front", "pov"],
        "counts": {
            "total": len(manifest_items),
            "pass": sum(1 for m in manifest_items if m["tier"] == "pass"),
            "partial": sum(1 for m in manifest_items if m["tier"] == "partial"),
            "fail": sum(1 for m in manifest_items if m["tier"] == "fail"),
        },
        "episodes": manifest_items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in out_dir.glob("*.mp4")) / (1024 * 1024)
    print(f"[turntable] Wrote manifest.json with {len(manifest_items)} episodes ({total_mb:.2f} MB total MP4s).")
    return 0 if manifest_items else 1


if __name__ == "__main__":
    sys.exit(main())
