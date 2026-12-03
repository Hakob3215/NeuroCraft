"""
NeuroCraft v3 Strictly Offline Cold-Start Behavioral Cloning (BC) Pretrainer
==============================================================================
Standalone offline dataset generator & BC trainer for `RecurrentMotorPolicy`.
Zero imports from or calls to this module exist in the runtime agent/daemon!

Usage:
  1. Record offline Lockstep demonstrations:
     neural_lab\\.venv\\Scripts\\python.exe neural_lab\\pretrain_motor_bc.py --record-demos --episodes 40
  2. Train initial motor_policy_bc.pt checkpoint via BPTT cross-entropy + feasibility BCE:
     neural_lab\\.venv\\Scripts\\python.exe neural_lab\\pretrain_motor_bc.py --train-bc --epochs 8
"""

import argparse
import math
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.mc_vocab import (
    MOVE_AXIS_VALS,
    PITCH_BINS_DEG,
    SKILL_TO_IDX,
    YAW_BINS_DEG,
    nearest_bin_idx,
)
from neural_lab.motor_policy import RecurrentMotorPolicy
from neural_lab.train_lockstep_motor import (
    CHECKPOINT_DIR,
    FabricLockstepEnv,
    RESULTS_DIR,
    obs_list_to_tensors,
)

DEFAULT_DEMO_PATH = RESULTS_DIR / "bc_demos_v3.pt"
DEFAULT_BC_CKPT = CHECKPOINT_DIR / "motor_policy_bc.pt"

DEMO_ARENAS: List[str] = [
    "combat_zombie_skirmish",
    "combat_skeleton_duel",
    "combat_creeper_kiting",
    "agility_sky_parkour",
    "agility_ravine_bridge",
]


def _wrap180(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def _teacher_policy_step(
    obs: Dict[str, Any],
    tick_idx: int,
    attack_cd: int,
) -> Tuple[List[float], Dict[str, int], int]:
    """
    Offline Lockstep geometric teacher producing discrete 1-tick actions matching
    RecurrentMotorPolicy action bins (`yaw_idx, pitch_idx, mx_idx, mz_idx, buttons[7], hotbar_idx`).
    """
    arena_type = str(obs.get("arena_type", "combat_zombie_skirmish"))
    prop = obs.get("proprio20") or [0.0] * 20
    # StateEncoder: prop[3] = mfYaw / PI, prop[4] = mfPitch / (PI/2), prop[8] = onGround, prop[12] = attackReady
    cur_yrot = 180.0 - float(prop[3]) * 180.0
    cur_xrot = -float(prop[4]) * 90.0

    goal = obs.get("goal_spec") or {}
    rel = goal.get("target_rel_pos") or [0.0, 0.0, 0.0, 0.0, 0.0]
    ents = obs.get("entities") or []

    # Action defaults: stay still, keep hotbar slot (-1 -> hotbar_idx=0)
    move_x = 0.0
    move_z = 0.0
    jump = False
    sprint = False
    sneak = False
    attack = False
    use_item = False
    dig_block = False
    drop_item = False
    hotbar_slot = -1

    dx, dy, dz, dist_norm, valid = (
        float(rel[0]) * 16.0,
        float(rel[1]) * 8.0,
        float(rel[2]) * 16.0,
        float(rel[3]) * 32.0,
        float(rel[4]),
    )
    desired_yrot = cur_yrot
    desired_xrot = 0.0

    if "ravine_bridge" in arena_type:
        # Sneak-bridge forward across ravine toward emerald goal
        desired_yrot = math.degrees(math.atan2(-dx, dz)) if valid > 0.5 else 0.0
        desired_xrot = 72.0  # Look down at edge of current block face
        hotbar_slot = 0
        sneak = True
        move_z = 1.0
        use_item = (tick_idx % 2 == 0)
        if tick_idx % 8 == 0:
            desired_xrot = 55.0
    elif "sky_parkour" in arena_type:
        desired_yrot = math.degrees(math.atan2(-dx, dz)) if valid > 0.5 else 0.0
        desired_xrot = 10.0
        move_z = 1.0
        sprint = True
        on_ground = float(prop[8]) > 0.5
        jump = on_ground and (tick_idx % 7 in (2, 3))
    else:
        # Combat / PvP: orient toward nearest entity (ents[0]) and time 1.9+ attacks
        if len(ents) > 0 and float(ents[0][3]) > 0.0:
            ex, ey, ez, edist = (
                float(ents[0][0]) * 32.0,
                float(ents[0][1]) * 16.0,
                float(ents[0][2]) * 32.0,
                float(ents[0][3]) * 32.0,
            )
            desired_yrot = math.degrees(math.atan2(-ex, ez))
            horiz = max(0.2, math.hypot(ex, ez))
            target_half_h = 0.45 if "spider" in arena_type else 0.95
            ey_aim = (ey + target_half_h) - 1.62
            desired_xrot = -math.degrees(math.atan2(ey_aim, horiz))
            hotbar_slot = 0

            yaw_err = abs(_wrap180(cur_yrot - desired_yrot))
            pitch_err = abs(cur_xrot - desired_xrot)

            if "creeper" in arena_type and edist < 3.6 and attack_cd > 2:
                move_z = -1.0
                sprint = True
                use_item = True
            elif edist > 2.6:
                move_z = 1.0
                sprint = True
                jump = (tick_idx % 18 == 0)
                if "skeleton" in arena_type and tick_idx % 6 in (1, 2):
                    use_item = True
            else:
                move_x = 1.0 if (tick_idx // 12) % 2 == 0 else -1.0
                if attack_cd <= 0 and yaw_err <= 12.0 and pitch_err <= 12.0:
                    attack = True
                    attack_cd = 12
                elif "skeleton" in arena_type or "pvp" in arena_type:
                    use_item = True
        else:
            move_z = 0.5

    dyaw_raw = max(-45.0, min(45.0, _wrap180(cur_yrot - desired_yrot)))
    dpitch_raw = max(-30.0, min(30.0, cur_xrot - desired_xrot))

    yaw_idx = nearest_bin_idx(dyaw_raw, YAW_BINS_DEG)
    pitch_idx = nearest_bin_idx(dpitch_raw, PITCH_BINS_DEG)
    mx_idx = int(min(range(len(MOVE_AXIS_VALS)), key=lambda idx: abs(MOVE_AXIS_VALS[idx] - move_x)))
    mz_idx = int(min(range(len(MOVE_AXIS_VALS)), key=lambda idx: abs(MOVE_AXIS_VALS[idx] - move_z)))
    hb_idx = (hotbar_slot + 1) if hotbar_slot >= 0 else 0

    dyaw = float(YAW_BINS_DEG[yaw_idx])
    dpitch = float(PITCH_BINS_DEG[pitch_idx])
    act_tuple = [
        dyaw,
        dpitch,
        float(MOVE_AXIS_VALS[mx_idx]),
        float(MOVE_AXIS_VALS[mz_idx]),
        1.0 if jump else 0.0,
        1.0 if sprint else 0.0,
        1.0 if sneak else 0.0,
        1.0 if attack else 0.0,
        1.0 if use_item else 0.0,
        1.0 if dig_block else 0.0,
        1.0 if drop_item else 0.0,
        float(hotbar_slot),
    ]
    targets = {
        "yaw_idx": yaw_idx,
        "pitch_idx": pitch_idx,
        "move_x_idx": mx_idx,
        "move_z_idx": mz_idx,
        "buttons": [
            1 if jump else 0,
            1 if sprint else 0,
            1 if sneak else 0,
            1 if attack else 0,
            1 if use_item else 0,
            1 if dig_block else 0,
            1 if drop_item else 0,
        ],
        "hotbar_idx": hb_idx,
    }
    return act_tuple, targets, max(0, attack_cd - 1)


def record_offline_demos(
    episodes: int = 40,
    output_path: Path = DEFAULT_DEMO_PATH,
    num_arenas: int = 4,
    difficulty: int = 0,
    port: int = 25615,
    max_ticks_per_ep: int = 180,
) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env = FabricLockstepEnv(port=port, heap_gb=2)

    def _sig(signum, frame):
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    recorded_trajs: List[Dict[str, torch.Tensor]] = []
    passed_count = 0
    total_finished = 0
    t0 = time.perf_counter()

    env.start()
    try:
        arena_types = [DEMO_ARENAS[i % len(DEMO_ARENAS)] for i in range(num_arenas)]
        diffs = [max(0, min(3, int(difficulty))) for _ in range(num_arenas)]
        obs = env.init_arenas(arena_types, difficulties=diffs)

        ep_buf: List[List[Dict[str, torch.Tensor]]] = [[] for _ in range(num_arenas)]
        attack_cds = [0 for _ in range(num_arenas)]
        tick_counts = [0 for _ in range(num_arenas)]
        cursor = num_arenas

        while total_finished < episodes:
            tens = obs_list_to_tensors(obs, device="cpu")
            actions_1tick: List[List[float]] = []
            targets_batch: List[Dict[str, Any]] = []
            for i in range(num_arenas):
                act_tuple, tgt, attack_cds[i] = _teacher_policy_step(obs[i], tick_counts[i], attack_cds[i])
                actions_1tick.append(act_tuple)
                targets_batch.append(tgt)
                tick_counts[i] += 1

            next_obs = env.step_ticks(actions_1tick, ticks=1, record=False)
            reset_ids: List[int] = []
            reset_types: List[str] = []
            reset_diffs: List[int] = []

            for i, o in enumerate(next_obs):
                tgt = targets_batch[i]
                ep_buf[i].append(
                    {
                        "voxels": tens["voxels"][i].to(torch.int16),
                        "entities": tens["entities"][i].to(torch.float32),
                        "proprio": tens["proprio"][i].to(torch.float32),
                        "skill_idx": tens["skill_idx"][i].to(torch.long),
                        "target_rel_pos": tens["target_rel_pos"][i].to(torch.float32),
                        "target_block_id": tens["target_block_id"][i].to(torch.long),
                        "target_id": tens["target_id"][i].to(torch.long),
                        "yaw_idx": torch.tensor(tgt["yaw_idx"], dtype=torch.long),
                        "pitch_idx": torch.tensor(tgt["pitch_idx"], dtype=torch.long),
                        "move_x_idx": torch.tensor(tgt["move_x_idx"], dtype=torch.long),
                        "move_z_idx": torch.tensor(tgt["move_z_idx"], dtype=torch.long),
                        "buttons": torch.tensor(tgt["buttons"], dtype=torch.float32),
                        "hotbar_idx": torch.tensor(tgt["hotbar_idx"], dtype=torch.long),
                    }
                )

                done = bool(o.get("done", False)) or (tick_counts[i] >= max_ticks_per_ep)
                if done:
                    passed = bool(o.get("passed", False))
                    total_finished += 1
                    if passed:
                        passed_count += 1
                    # Keep winning episodes or substantial progress sequences for BC grounding
                    if (passed or len(ep_buf[i]) >= 16) and len(ep_buf[i]) >= 4:
                        stacked = {
                            k: torch.stack([step[k] for step in ep_buf[i]], dim=0)
                            for k in ep_buf[i][0].keys()
                        }
                        stacked["passed"] = torch.tensor(1.0 if passed else 0.0, dtype=torch.float32)
                        recorded_trajs.append(stacked)

                    ep_buf[i].clear()
                    attack_cds[i] = 0
                    tick_counts[i] = 0
                    next_type = DEMO_ARENAS[cursor % len(DEMO_ARENAS)]
                    cursor += 1
                    arena_types[i] = next_type
                    reset_ids.append(i)
                    reset_types.append(next_type)
                    reset_diffs.append(difficulty if cursor % 2 == 0 else min(2, difficulty + 1))

            obs = next_obs
            if reset_ids:
                obs = env.reset_arenas(reset_ids, reset_types, difficulties=reset_diffs)
    finally:
        env.close()

    torch.save(recorded_trajs, output_path)
    summary = {
        "status": "ok",
        "episodes_finished": total_finished,
        "episodes_passed": passed_count,
        "trajectories_saved": len(recorded_trajs),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "output_path": str(output_path),
    }
    print(f"[Offline BC Recorder] {summary}")
    return summary


def train_bc_from_dataset(
    dataset_path: Path = DEFAULT_DEMO_PATH,
    output_path: Path = DEFAULT_BC_CKPT,
    epochs: int = 8,
    seq_len: int = 16,
    batch_size: int = 8,
    lr: float = 4e-4,
) -> Dict[str, Any]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Offline BC dataset not found: {dataset_path}")
    trajs: List[Dict[str, torch.Tensor]] = torch.load(dataset_path, map_location="cpu", weights_only=False)
    if not trajs:
        raise RuntimeError(f"Dataset {dataset_path} contains 0 trajectories")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = RecurrentMotorPolicy().to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Slice variable-length episodes into fixed-len BPTT chunks
    chunks: List[Dict[str, torch.Tensor]] = []
    for tr in trajs:
        L = int(tr["proprio"].shape[0])
        feas_val = float(tr.get("passed", torch.tensor(1.0)).item())
        for s0 in range(0, L, seq_len):
            s1 = min(L, s0 + seq_len)
            if s1 - s0 < 2:
                continue
            chunk = {k: v[s0:s1] for k, v in tr.items() if k != "passed"}
            chunk["feas_target"] = torch.full((s1 - s0,), feas_val, dtype=torch.float32)
            chunks.append(chunk)

    t0 = time.perf_counter()
    final_loss = 0.0
    model.train()
    for ep in range(1, epochs + 1):
        random.shuffle(chunks)
        ep_losses: List[float] = []
        for b0 in range(0, len(chunks), batch_size):
            batch_list = chunks[b0 : b0 + batch_size]
            if not batch_list:
                continue
            max_l = max(int(c["proprio"].shape[0]) for c in batch_list)
            B = len(batch_list)

            # Pad shorter tail slices cleanly
            def pad_seq(key: str, dtype: torch.dtype) -> torch.Tensor:
                ref = batch_list[0][key]
                out = torch.zeros((B, max_l, *ref.shape[1:]), dtype=dtype)
                for bi, c in enumerate(batch_list):
                    clen = int(c[key].shape[0])
                    out[bi, :clen] = c[key].to(dtype)
                return out.to(device)

            mask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
            feas_t = torch.zeros((B, max_l), dtype=torch.float32, device=device)
            for bi, c in enumerate(batch_list):
                clen = int(c["proprio"].shape[0])
                mask[bi, :clen] = True
                feas_t[bi, :clen] = c["feas_target"].to(device)

            heads, _ = model.forward_sequence(
                voxels=pad_seq("voxels", torch.long),
                entities=pad_seq("entities", torch.float32),
                proprio=pad_seq("proprio", torch.float32),
                skill_idx=pad_seq("skill_idx", torch.long),
                target_rel_pos=pad_seq("target_rel_pos", torch.float32),
                target_block_id=pad_seq("target_block_id", torch.long),
                target_id=pad_seq("target_id", torch.long),
                hidden=None,
                dones=None,
            )

            flat_mask = mask.reshape(-1)
            loss = (
                F.cross_entropy(heads["yaw_logits"].reshape(-1, len(YAW_BINS_DEG))[flat_mask], pad_seq("yaw_idx", torch.long).reshape(-1)[flat_mask])
                + F.cross_entropy(heads["pitch_logits"].reshape(-1, len(PITCH_BINS_DEG))[flat_mask], pad_seq("pitch_idx", torch.long).reshape(-1)[flat_mask])
                + F.cross_entropy(heads["move_x_logits"].reshape(-1, 3)[flat_mask], pad_seq("move_x_idx", torch.long).reshape(-1)[flat_mask])
                + F.cross_entropy(heads["move_z_logits"].reshape(-1, 3)[flat_mask], pad_seq("move_z_idx", torch.long).reshape(-1)[flat_mask])
                + F.binary_cross_entropy_with_logits(heads["buttons_logits"].reshape(-1, 7)[flat_mask], pad_seq("buttons", torch.float32).reshape(-1, 7)[flat_mask])
                + 0.5 * F.cross_entropy(heads["hotbar_logits"].reshape(-1, 10)[flat_mask], pad_seq("hotbar_idx", torch.long).reshape(-1)[flat_mask])
                + 0.25 * F.binary_cross_entropy_with_logits(heads["feasibility_logit"].reshape(-1)[flat_mask], feas_t.reshape(-1)[flat_mask])
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        final_loss = sum(ep_losses) / max(1, len(ep_losses))
        print(f"  [Offline BC Epoch {ep}/{epochs}] loss={final_loss:.4f} (chunks={len(chunks)})")

    torch.save(
        {"model_state_dict": model.state_dict(), "bc_loss": final_loss, "trajectories": len(trajs)},
        output_path,
    )
    summary = {
        "status": "ok",
        "epochs": epochs,
        "trajectories": len(trajs),
        "chunks": len(chunks),
        "final_loss": round(final_loss, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "output_path": str(output_path),
    }
    print(f"[Offline BC Trainer] Saved {output_path} | {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroCraft v3 Offline Cold-Start BC Pretrainer")
    parser.add_argument("--record-demos", action="store_true")
    parser.add_argument("--train-bc", action="store_true")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--difficulty", type=int, default=0)
    parser.add_argument("--port", type=int, default=25615)
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DEMO_PATH))
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.record_demos:
        out_ds = Path(args.output) if (args.output and not args.train_bc) else Path(args.dataset)
        record_offline_demos(
            episodes=args.episodes,
            output_path=out_ds,
            difficulty=args.difficulty,
            port=args.port,
        )
    if args.train_bc:
        out_ckpt = Path(args.output) if args.output else DEFAULT_BC_CKPT
        train_bc_from_dataset(
            dataset_path=Path(args.dataset),
            output_path=out_ckpt,
            epochs=args.epochs,
        )
    if not args.record_demos and not args.train_bc:
        parser.print_help()
