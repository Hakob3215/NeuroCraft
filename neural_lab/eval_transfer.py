"""
NeuroCraft v3 Motor Transfer Evaluator
======================================
Evaluates a trained Brain 1 (`RecurrentMotorPolicy`) checkpoint across:
  1. Multi-seed Lockstep Gym deterministic rollouts (combat, PvP duel, parkour, ravine bridge)
  2. Optional live MINEbench headless server.jar eval (`--run-minebench`) on combat/agility/multiplayer

Saves a structured transfer scorecard to `neural_lab/results/transfer_eval.json`.
"""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.motor_policy import RecurrentMotorPolicy
from neural_lab.train_lockstep_motor import (
    CHECKPOINT_DIR,
    DEFAULT_ARENA_POOL,
    RESULTS_DIR,
    FabricLockstepEnv,
    obs_list_to_tensors,
    refresh_training_dashboard,
)

TRANSFER_REPORT_PATH = RESULTS_DIR / "transfer_eval.json"


def _resolve_checkpoint(ckpt_arg: Optional[str]) -> Optional[Path]:
    if ckpt_arg:
        p = Path(ckpt_arg)
        return p if p.exists() else None
    for cand in (
        CHECKPOINT_DIR / "motor_policy_best.pt",
        CHECKPOINT_DIR / "motor_policy_latest.pt",
        CHECKPOINT_DIR / "motor_policy_bc.pt",
    ):
        if cand.exists():
            return cand
    return None


def evaluate_lockstep_transfer(
    checkpoint_path: Optional[Path],
    arenas_subset: Optional[List[str]] = None,
    seeds: int = 2,
    episodes_per_arena: int = 2,
    difficulty: int = 2,
    port: int = 25620,
    max_ticks_per_ep: int = 280,
) -> Dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = RecurrentMotorPolicy().to(device=device, dtype=torch.float32)
    if checkpoint_path is not None:
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
        model.load_state_dict(sd, strict=True)
        print(f"[TransferEval] Loaded {checkpoint_path}")
    else:
        print("[TransferEval] No checkpoint found — evaluating fresh RecurrentMotorPolicy weights")
    model.eval()

    pool = arenas_subset or [a for a, _, _ in DEFAULT_ARENA_POOL]
    per_arena: Dict[str, Dict[str, Any]] = {
        a: {"passed": 0, "total": 0, "mean_reward": 0.0, "reward_sum": 0.0} for a in pool
    }

    env = FabricLockstepEnv(port=port, heap_gb=2)
    t0 = time.perf_counter()
    env.start()
    try:
        for s_idx in range(seeds):
            torch.manual_seed(1000 + s_idx)
            random.seed(1000 + s_idx)
            for ep_round in range(episodes_per_arena):
                batch_types = list(pool)
                diffs = [max(0, min(3, int(difficulty))) for _ in batch_types]
                obs = env.init_arenas(batch_types, difficulties=diffs)
                hidden = model.init_hidden(len(batch_types), device=device)
                done_flags = [False] * len(batch_types)
                ep_rewards = [0.0] * len(batch_types)
                ep_passed = [False] * len(batch_types)

                for _ in range(max_ticks_per_ep):
                    if all(done_flags):
                        break
                    tens = obs_list_to_tensors(obs, device=device)
                    step_out, next_hidden = model.step(**tens, hidden=hidden, deterministic=True)
                    acts = [
                        model.step_dict_to_action_tuple(model.decode_action_dict(step_out, i))
                        for i in range(len(batch_types))
                    ]
                    obs = env.step_ticks(acts, ticks=1, record=False)
                    hidden = next_hidden
                    for i, o in enumerate(obs):
                        if not done_flags[i]:
                            ep_rewards[i] += float(o.get("reward", 0.0))
                            if o.get("done", False):
                                done_flags[i] = True
                                ep_passed[i] = bool(o.get("passed", False))
                                hidden[:, i, :] = 0.0

                for i, atype in enumerate(batch_types):
                    per_arena[atype]["total"] += 1
                    if ep_passed[i]:
                        per_arena[atype]["passed"] += 1
                    per_arena[atype]["reward_sum"] += ep_rewards[i]
    finally:
        env.close()

    total_eps = sum(v["total"] for v in per_arena.values())
    total_pass = sum(v["passed"] for v in per_arena.values())
    for a, st in per_arena.items():
        st["pass_rate_pct"] = round((st["passed"] / max(1, st["total"])) * 100.0, 2)
        st["mean_reward"] = round(st["reward_sum"] / max(1, st["total"]), 3)
        del st["reward_sum"]

    return {
        "checkpoint": str(checkpoint_path) if checkpoint_path else "untrained",
        "difficulty": difficulty,
        "seeds": seeds,
        "episodes_total": total_eps,
        "episodes_passed": total_pass,
        "overall_pass_rate_pct": round((total_pass / max(1, total_eps)) * 100.0, 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "per_arena": per_arena,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroCraft v3 Motor Transfer Evaluator")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated arena names (default: all 7 Lockstep tasks)")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--difficulty", type=int, default=2)
    parser.add_argument("--port", type=int, default=25620)
    parser.add_argument("--lockstep-eval", action="store_true", default=True)
    parser.add_argument("--run-minebench", action="store_true", help="Also run 1 live MINEbench combat/agility iteration via train_loop.js")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = _resolve_checkpoint(args.checkpoint)
    subset = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None

    report: Dict[str, Any] = {
        "version": "v3",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lockstep_transfer": evaluate_lockstep_transfer(
            checkpoint_path=ckpt,
            arenas_subset=subset,
            seeds=args.seeds,
            episodes_per_arena=args.episodes,
            difficulty=args.difficulty,
            port=args.port,
        ),
    }

    if args.run_minebench:
        node_exe = ROOT_DIR / ".runtime" / "node" / "node.exe"
        train_loop_js = ROOT_DIR / "minebench" / "dist" / "minebench" / "train_loop.js"
        res = subprocess.run(
            [str(node_exe), str(train_loop_js), "--iterations", "1", "--eval-only"],
            cwd=str(ROOT_DIR),
            check=False,
        )
        report["minebench_eval_returncode"] = res.returncode

    with open(TRANSFER_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    refresh_training_dashboard()
    print(f"[TransferEval] Saved report to {TRANSFER_REPORT_PATH}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
