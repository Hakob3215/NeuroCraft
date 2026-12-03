"""
NeuroCraft Cyclical Co-Evolution Orchestrator (`train_all.py`)
==============================================================
Alternates continuously across all 3 NeuroCraft training tracks in weighted cycles
until a duration (`--hours` / `--minutes`) or wall-clock deadline (`--until HH:MM`):

  1. Lockstep 7-Arena Motor Gym (`train_lockstep_motor.py`)     [continuous weight]
  2. Lockstep Open-World Survival (`train_lockstep_survival.py`) [continuous weight]
  3. Original server.jar Agent (`train_loop.js` + neural_daemon) [discrete full iterations]

After every System 2 QLoRA update (`agent` phase), invalidates cached SLM latents
so the next Lockstep cycle automatically re-extracts fresh 1,536-dim intent vectors.

Usage:
  train_all.bat --agent-iters 1 --lockstep 2 --survival 3 --cycle-minutes 60 --hours 6
  train_all.bat --agent-iters 1 --lockstep 2 --survival 3 --cycle-minutes 60 --until 08:00
"""

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_BIN = ROOT_DIR / "neural_lab" / ".venv" / "Scripts" / "python.exe"
NODE_BIN = ROOT_DIR / ".runtime" / "node" / "node.exe"
TSC_JS = ROOT_DIR / "node_modules" / "typescript" / "bin" / "tsc"
TRAIN_LOOP_JS = ROOT_DIR / "minebench" / "dist" / "minebench" / "train_loop.js"
NEURAL_DAEMON_PY = ROOT_DIR / "neural_lab" / "neural_daemon.py"
RESULTS_DIR = ROOT_DIR / "neural_lab" / "results"
SUMMARY_PATH = RESULTS_DIR / "train_all_summary.json"
TURNTABLE_RECORD_STATE_PATH = RESULTS_DIR / "last_turntable_record.json"
TURNTABLE_STAGING_DIR = ROOT_DIR / "scratch" / "turntable_periodic"
RENDER_TURNTABLE_PY = ROOT_DIR / "neural_lab" / "render_turntable_videos.py"
LATENT_CACHES = [
    RESULTS_DIR / "cached_motor_latents.pt",
    RESULTS_DIR / "cached_survival_latents.pt",
]


def parse_until_deadline(until_str: str, now_dt: Optional[dt.datetime] = None) -> dt.datetime:
    """Parses 'HH:MM', 'H:MMam/pm', or 'Ham/pm' into the next matching local datetime."""
    now = now_dt or dt.datetime.now()
    s = until_str.strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(am|pm)?", s)
    if not m:
        raise ValueError(f"Invalid --until format '{until_str}'. Expected e.g. '08:00', '17:30', or '8:00am'.")
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = m.group(3)
    if ampm is not None:
        if hour < 1 or hour > 12:
            raise ValueError(f"Invalid 12h hour in '{until_str}'.")
        if ampm == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif hour > 23 or minute > 59:
        raise ValueError(f"Invalid 24h time '{until_str}'.")

    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += dt.timedelta(days=1)
    return target


def _agent_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update({
        "DISABLE_FAST_INTENT": "true",
        "STRICT_LLM_BENCHMARK": "true",
        "NEURAL_FORCE_LOCAL_SLM": "true",
        "LLM_PROVIDER": "local_gpu",
        "PYTHONUNBUFFERED": "1",
    })
    env.setdefault("SLM_TEMPERATURE", "0.7")
    env.setdefault("SLM_TOP_P", "0.9")
    env.setdefault("SLM_DO_SAMPLE", "true")
    env.setdefault("NEURAL_MOTOR_CONTROL", "true")
    env.setdefault("NEURAL_MOTOR_EXPLORE", "true")
    return env


def _daemon_healthy() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _stop_proc(proc: Optional[subprocess.Popen], label: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"[train_all] Stopping {label} (pid={proc.pid})...")
    try:
        proc.terminate()
        proc.wait(timeout=12.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def _compile_ts_suite() -> None:
    for cfg in ("tsconfig.json", "minebench/tsconfig.json"):
        res = subprocess.run([str(NODE_BIN), str(TSC_JS), "-p", cfg], cwd=str(ROOT_DIR), check=False)
        if res.returncode != 0:
            raise RuntimeError(f"TypeScript compilation failed for {cfg} (exit {res.returncode})")


def _invalidate_latent_caches() -> None:
    for p in LATENT_CACHES:
        if p.exists():
            try:
                p.unlink()
                print(f"[train_all] Invalidated latent cache: {p.name} (will refresh from updated SLM)")
            except Exception as e:
                print(f"[train_all] Notice removing {p.name}: {e}")


def _hours_since_last_turntable() -> float:
    if not TURNTABLE_RECORD_STATE_PATH.exists():
        return 1e9
    try:
        with open(TURNTABLE_RECORD_STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        last_ts = float(data.get("last_recorded_epoch", 0.0))
        return max(0.0, (time.time() - last_ts) / 3600.0)
    except Exception:
        return 1e9


def _run_periodic_turntable_capture() -> bool:
    """Periodically harvests real episodes and renders 4-angle 2x2 HD Orbit + POV MP4s via the 1.20.4 client."""
    print("[train_all] Periodic 360 turntable capture starting...")
    try:
        exp_dir = TURNTABLE_STAGING_DIR / "exp"
        det_dir = TURNTABLE_STAGING_DIR / "det"
        surv_dir = TURNTABLE_STAGING_DIR / "surv"
        for d in (exp_dir, det_dir, surv_dir):
            d.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            [str(PYTHON_BIN), "neural_lab/train_lockstep_motor.py", "--bench-only", "--arenas", "16", "--total-chunks", "4096", "--record-replays", str(exp_dir)],
            cwd=str(ROOT_DIR), check=False,
        )
        subprocess.run(
            [str(PYTHON_BIN), "neural_lab/train_lockstep_motor.py", "--deterministic", "--bench-only", "--arenas", "8", "--total-chunks", "1024", "--record-replays", str(det_dir)],
            cwd=str(ROOT_DIR), check=False,
        )
        subprocess.run(
            [str(PYTHON_BIN), "neural_lab/train_lockstep_survival.py", "--bench-only", "--bots", "4", "--total-chunks", "512", "--record-replays", str(surv_dir)],
            cwd=str(ROOT_DIR), check=False,
        )
        res = subprocess.run(
            [
                str(PYTHON_BIN), str(RENDER_TURNTABLE_PY),
                "--input-dirs", str(exp_dir), str(det_dir), str(surv_dir),
                "--pass-count", "4", "--partial-count", "3", "--fail-count", "2", "--limit", "9",
            ],
            cwd=str(ROOT_DIR), check=False,
        )
        if res.returncode != 0:
            print(f"[train_all] Turntable capture exited with code {res.returncode}.")
            return False

        with open(TURNTABLE_RECORD_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump({"last_recorded_epoch": time.time(), "timestamp": dt.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
        print("[train_all] Updated web_demo/videos showcase cleanly.")
        return True
    except Exception as exc:
        print(f"[train_all] Turntable periodic capture notice: {exc}")
        return False


def compute_cycle_plan(
    rem_min: float,
    cycle_minutes: float,
    agent_iters: int,
    agent_min_minutes: float,
    w_lockstep: float,
    w_survival: float,
) -> Dict[str, Any]:
    """Computes exact Lockstep Gym, Lockstep Survival, and server.jar slices for the next cycle."""
    can_agent = agent_iters > 0 and rem_min >= (agent_min_minutes * agent_iters)
    reserved_agent = (agent_min_minutes * agent_iters) if can_agent else 0.0
    cycle_budget = min(cycle_minutes, rem_min)
    continuous_budget = max(0.0, cycle_budget - reserved_agent)

    # If remaining budget can fit an agent phase plus continuous phases, or agent_iters==0, split continuous_budget
    total_w = max(0.0, w_lockstep) + max(0.0, w_survival)
    lock_min = (continuous_budget * (w_lockstep / total_w)) if (total_w > 0 and w_lockstep > 0) else 0.0
    surv_min = (continuous_budget * (w_survival / total_w)) if (total_w > 0 and w_survival > 0) else 0.0
    return {
        "can_agent": can_agent,
        "agent_iters": agent_iters if can_agent else 0,
        "lockstep_minutes": round(lock_min, 2),
        "survival_minutes": round(surv_min, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroCraft Cyclical Multi-Track Co-Evolution Orchestrator")
    parser.add_argument("--agent-iters", type=int, default=1, help="Complete server.jar iterations per cycle (0 to disable)")
    parser.add_argument("--lockstep", type=float, default=2.0, help="Relative time weight for Lockstep 7-Arena Gym (0 to disable)")
    parser.add_argument("--survival", type=float, default=3.0, help="Relative time weight for Lockstep Open-World Survival (0 to disable)")
    parser.add_argument("--cycle-minutes", type=float, default=60.0, help="Target minutes per full cycle")
    parser.add_argument("--hours", type=float, default=None, help="Total runtime budget in hours")
    parser.add_argument("--minutes", type=float, default=None, help="Total runtime budget in minutes")
    parser.add_argument("--until", type=str, default=None, help="Wall-clock finish time (e.g. '08:00', '17:30', '8:00am')")
    parser.add_argument("--agent-min-minutes", type=float, default=22.0, help="Reserved/minimum minutes per server.jar iteration")
    parser.add_argument("--lockstep-arenas", type=int, default=16, help="Parallel arenas for train_lockstep_motor.py")
    parser.add_argument("--survival-bots", type=int, default=8, help="Parallel bots for train_lockstep_survival.py")
    parser.add_argument("--live-slm", action="store_true", help="Enable live 4-bit SLM sub-goal/GUI calls during survival lockstep")
    parser.add_argument("--record-turntable-every-hours", type=float, default=4.0, help="Capture real 1.20.4 360 turntable showcase MP4s every N hours (0 to disable)")
    parser.add_argument("--dry-run", action="store_true", help="Print projected cycle schedule and exit without running")
    args = parser.parse_args()

    now_dt = dt.datetime.now()
    if args.until is not None:
        end_dt = parse_until_deadline(args.until, now_dt)
    elif args.minutes is not None:
        end_dt = now_dt + dt.timedelta(minutes=args.minutes)
    else:
        hours = args.hours if args.hours is not None else 1.0
        end_dt = now_dt + dt.timedelta(hours=hours)

    total_budget_min = max(0.0, (end_dt - now_dt).total_seconds() / 60.0)
    print("===========================================================================")
    print("  NEUROCRAFT: CYCLICAL MULTI-TRACK TRAINING ORCHESTRATOR")
    print(f"  Start      : {now_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Deadline   : {end_dt.strftime('%Y-%m-%d %H:%M:%S')} ({total_budget_min:.1f} min total)")
    print(f"  Cycle Plan : Lockstep={args.lockstep} : Survival={args.survival} | Agent={args.agent_iters} iter(s)/cycle | Cycle={args.cycle_minutes:.0f}m")
    if args.record_turntable_every_hours > 0:
        print(f"  Turntable  : Every {args.record_turntable_every_hours:.1f}h (elapsed={_hours_since_last_turntable():.1f}h)")
    print("===========================================================================")

    if args.dry_run:
        sim_rem = total_budget_min
        cyc = 1
        while sim_rem > 0.4:
            plan = compute_cycle_plan(sim_rem, args.cycle_minutes, args.agent_iters, args.agent_min_minutes, args.lockstep, args.survival)
            used = plan["lockstep_minutes"] + plan["survival_minutes"] + (plan["agent_iters"] * args.agent_min_minutes)
            if used <= 0.1:
                break
            print(f"  [DryRun Cycle {cyc}] rem={sim_rem:.1f}m -> Lockstep={plan['lockstep_minutes']:.2f}m, Survival={plan['survival_minutes']:.2f}m, Agent={plan['agent_iters']} iter(s)")
            sim_rem -= used
            cyc += 1
        return 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.agent_iters > 0:
        print("[train_all] Compiling TypeScript suite before starting cycles...")
        _compile_ts_suite()

    active_proc: Optional[subprocess.Popen] = None
    daemon_proc: Optional[subprocess.Popen] = None
    interrupted = False

    def _handle_signal(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("\n[train_all] Interrupt received — tearing down active child cleanly...")
        _stop_proc(active_proc, "active trainer")
        _stop_proc(daemon_proc, "neural_daemon")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    history_log: List[Dict[str, Any]] = []
    cycle_idx = 0

    try:
        while not interrupted:
            rem_min = (end_dt - dt.datetime.now()).total_seconds() / 60.0
            if rem_min <= 0.4:
                print(f"[train_all] Reached deadline ({end_dt.strftime('%H:%M:%S')}). Finishing cleanly.")
                break

            cycle_idx += 1
            plan = compute_cycle_plan(
                rem_min, args.cycle_minutes, args.agent_iters, args.agent_min_minutes, args.lockstep, args.survival
            )
            print(f"\n[Cycle {cycle_idx}] Remaining={rem_min:.1f}m | Plan={plan}")

            def _run_phase(phase_name: str, cmd: List[str], env: Optional[Dict[str, str]] = None) -> int:
                nonlocal active_proc
                t0 = time.perf_counter()
                print(f"[Cycle {cycle_idx} | {phase_name}] Launching: {' '.join(cmd)}")
                active_proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), env=env)
                rc = active_proc.wait()
                elapsed_s = time.perf_counter() - t0
                active_proc = None
                history_log.append({
                    "cycle": cycle_idx,
                    "phase": phase_name,
                    "returncode": rc,
                    "elapsed_seconds": round(elapsed_s, 1),
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                })
                print(f"[Cycle {cycle_idx} | {phase_name}] Finished in {elapsed_s / 60.0:.2f}m (rc={rc})")
                return rc

            # Phase 1: Lockstep 7-Arena Gym
            now_rem = (end_dt - dt.datetime.now()).total_seconds() / 60.0
            lock_m = min(plan["lockstep_minutes"], max(0.0, now_rem))
            if not interrupted and lock_m >= 0.4:
                _run_phase(
                    "lockstep_gym",
                    [
                        str(PYTHON_BIN),
                        "neural_lab/train_lockstep_motor.py",
                        "--arenas", str(args.lockstep_arenas),
                        "--minutes", f"{lock_m:.2f}",
                    ],
                )

            # Phase 2: Lockstep Open-World Survival
            now_rem = (end_dt - dt.datetime.now()).total_seconds() / 60.0
            surv_m = min(plan["survival_minutes"], max(0.0, now_rem))
            if not interrupted and surv_m >= 0.4:
                surv_cmd = [
                    str(PYTHON_BIN),
                    "neural_lab/train_lockstep_survival.py",
                    "--bots", str(args.survival_bots),
                    "--minutes", f"{surv_m:.2f}",
                ]
                if args.live_slm:
                    surv_cmd.append("--live-slm")
                _run_phase("lockstep_survival", surv_cmd)

            # Phase 3: Discrete Full-Iteration server.jar Agent (only if enough time remains!)
            now_rem = (end_dt - dt.datetime.now()).total_seconds() / 60.0
            if not interrupted and args.agent_iters > 0 and now_rem >= (args.agent_min_minutes * args.agent_iters):
                agent_env = _agent_env()
                if not _daemon_healthy():
                    print("[train_all] Starting RTX 5060 Neural Daemon for agent phase...")
                    daemon_proc = subprocess.Popen(
                        [str(PYTHON_BIN), str(NEURAL_DAEMON_PY)],
                        cwd=str(ROOT_DIR),
                        env=agent_env,
                    )
                    for _ in range(90):
                        if interrupted or _daemon_healthy():
                            break
                        time.sleep(1.0)
                    if not _daemon_healthy():
                        raise RuntimeError("Neural Daemon did not become healthy within 90s.")

                _run_phase(
                    "server_agent",
                    [str(NODE_BIN), str(TRAIN_LOOP_JS), "--iterations", str(args.agent_iters)],
                    env=agent_env,
                )
                # Free VRAM cleanly before returning to Lockstep phases
                if daemon_proc is not None:
                    _stop_proc(daemon_proc, "neural_daemon")
                    daemon_proc = None
                    time.sleep(2.0)
                _invalidate_latent_caches()
            elif not interrupted and args.agent_iters > 0 and plan["lockstep_minutes"] == 0 and plan["survival_minutes"] == 0:
                print("[train_all] Remaining time below --agent-min-minutes and continuous weights are 0; stopping cleanly.")
                break

            now_rem = (end_dt - dt.datetime.now()).total_seconds() / 60.0
            if (
                not interrupted
                and args.record_turntable_every_hours > 0
                and now_rem >= 5.0
                and _hours_since_last_turntable() >= args.record_turntable_every_hours
            ):
                _run_periodic_turntable_capture()
    finally:
        _stop_proc(active_proc, "active trainer")
        _stop_proc(daemon_proc, "neural_daemon")
        summary = {
            "status": "interrupted" if interrupted else "completed",
            "started_at": now_dt.isoformat(timespec="seconds"),
            "deadline": end_dt.isoformat(timespec="seconds"),
            "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
            "cycles_completed": cycle_idx,
            "phases": history_log,
        }
        with open(SUMMARY_PATH, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
        print(f"[train_all] Saved orchestrator summary to {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
