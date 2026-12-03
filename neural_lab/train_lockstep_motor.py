"""
NeuroCraft v3 1-Tick Closed-Loop Recurrent BPTT PPO Trainer (Headless Fabric 1.20.4)
======================================================================================
Trains the unified ~9.72M `RecurrentMotorPolicy` directly inside `lockstep_sim/` at 1-tick
(50 ms) closed-loop resolution with truncated BPTT (`seq_len=16`), per-arena progressive
curriculum (difficulty 0 -> 1 -> 2 -> 3), feasibility BCE supervision, and Curriculum Gold
Bank behavioral anchoring.

Quick start:
  neural_lab\\.venv\\Scripts\\python.exe neural_lab\\train_lockstep_motor.py --arenas 16 --total-steps 4096
  neural_lab\\.venv\\Scripts\\python.exe neural_lab\\train_lockstep_motor.py --arenas 8 --minutes 5 --init-difficulty 0
"""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.mc_vocab import (
    SKILL_TO_IDX,
    decode_voxels_u16_b64,
    encode_voxels_u16_b64,
    map_block_name_to_id,
    resolve_target_ids,
)
from neural_lab.motor_policy import RecurrentMotorPolicy

LOCKSTEP_SERVER_DIR = ROOT_DIR / "lockstep_sim" / "server"
CHECKPOINT_DIR = ROOT_DIR / "neural_lab" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "neural_lab" / "results"
MINEBENCH_RESULTS_DIR = ROOT_DIR / "minebench" / "results"
MOTOR_GOLD_PATH = RESULTS_DIR / "motor_gold_v3.pt"
LOCKSTEP_HISTORY_PATH = RESULTS_DIR / "lockstep_history.jsonl"
LOCKSTEP_METRICS_PATH = RESULTS_DIR / "lockstep_motor_summary.json"

DEFAULT_ARENA_POOL: List[Tuple[str, str, str]] = [
    ("combat_zombie_skirmish", "engage_combat", "Defeat the hostile zombie using sword melee and shield blocking."),
    ("combat_skeleton_duel", "engage_combat", "Close distance on the skeleton archer while blocking arrows and eliminate it."),
    ("combat_creeper_kiting", "engage_combat", "Kite and eliminate the creeper without letting it explode."),
    ("combat_spider_swarm", "engage_combat", "Fight off and defeat the spiders in the arena."),
    ("pvp_duel_melee", "engage_combat", "Win the 1v1 armored melee duel with strafing, critical hits, and shield timing."),
    ("agility_sky_parkour", "navigate_parkour_or_bridge", "Sprint-jump across the elevated stone brick platforms to reach the emerald goal block."),
    ("agility_ravine_bridge", "navigate_parkour_or_bridge", "Sneak-bridge across the ravine using cobblestone blocks to reach the emerald goal platform."),
]

ARENA_PROMPTS: Dict[str, str] = {a: p for a, _, p in DEFAULT_ARENA_POOL}
ARENA_TOOLS: Dict[str, str] = {a: t for a, t, _ in DEFAULT_ARENA_POOL}


class FabricLockstepEnv:
    """Manages lifecycle and synchronous TCP JSON-lines RPC with the Fabric 1.20.4 Lockstep server."""

    def __init__(
        self,
        port: int = 25600,
        heap_gb: int = 2,
        startup_timeout_s: float = 120.0,
        server_dir: Optional[Path] = None,
    ):
        self.port = port
        self.heap_gb = heap_gb
        self.startup_timeout_s = startup_timeout_s
        self.server_dir = Path(server_dir).resolve() if server_dir is not None else LOCKSTEP_SERVER_DIR.resolve()
        self.proc: Optional[subprocess.Popen] = None
        self.sock: Optional[socket.socket] = None
        self._rfile: Any = None
        self._wfile: Any = None
        self._stdout_file: Any = None

    def _find_java_exe(self) -> str:
        runtime_java = ROOT_DIR / ".runtime" / "jdk" / "bin" / "java.exe"
        if runtime_java.exists():
            return str(runtime_java)
        return "java"

    def _kill_existing_lockstep_jvms(self) -> None:
        if os.name != "nt":
            return
        try:
            ps_cmd = (
                "Get-CimInstance Win32_Process -Filter \"Name = 'java.exe'\" | "
                f"Where-Object {{ $_.CommandLine -like '*neurocraft.port={self.port}*' -or $_.CommandLine -like '*neurocraft.lockstep*' }} | "
                "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, timeout=8)
        except Exception:
            pass

    def _sync_mod_jar(self) -> None:
        built_jar = ROOT_DIR / "lockstep_sim" / "fabric_mod" / "build" / "libs" / "neurocraft-lockstep-1.0.0.jar"
        dest_jar = self.server_dir / "mods" / "neurocraft-lockstep-1.0.0.jar"
        if not built_jar.exists():
            return
        try:
            dest_jar.parent.mkdir(parents=True, exist_ok=True)
            needs_copy = (
                not dest_jar.exists()
                or built_jar.stat().st_size != dest_jar.stat().st_size
                or built_jar.stat().st_mtime > dest_jar.stat().st_mtime + 0.5
            )
            if needs_copy:
                shutil.copy2(built_jar, dest_jar)
        except Exception as exc:
            print(f"[Lockstep v3] Notice: failed to sync mod JAR to {dest_jar}: {exc}")

    def start(self) -> None:
        if not self.server_dir.exists():
            raise FileNotFoundError(f"Lockstep server dir missing: {self.server_dir}")
        self._kill_existing_lockstep_jvms()
        self._sync_mod_jar()

        log_dir = self.server_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._stdout_file = open(log_dir / f"lockstep_stdout_{self.port}.log", "w", encoding="utf-8")

        cmd = [
            self._find_java_exe(),
            f"-Xms1G",
            f"-Xmx{self.heap_gb}G",
            "-Dneurocraft.lockstep=true",
            f"-Dneurocraft.port={self.port}",
            "-jar",
            "fabric-server-launch.jar",
            "nogui",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_dir),
            stdout=self._stdout_file,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )

        deadline = time.perf_counter() + self.startup_timeout_s
        last_err: Optional[Exception] = None
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Lockstep JVM exited early with code {self.proc.returncode}")
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=1.5)
                s.settimeout(30.0)
                self.sock = s
                self._rfile = s.makefile("r", encoding="utf-8")
                self._wfile = s.makefile("w", encoding="utf-8")
                return
            except Exception as err:
                last_err = err
                time.sleep(0.5)
        self.close()
        raise TimeoutError(f"Lockstep RPC port {self.port} did not open within {self.startup_timeout_s}s: {last_err}")

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._wfile is None or self._rfile is None:
            raise RuntimeError("Lockstep RPC socket not connected")
        self._wfile.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._wfile.flush()
        line = self._rfile.readline()
        if not line:
            raise EOFError("Lockstep server closed RPC stream unexpectedly")
        return json.loads(line)

    def init_arenas(
        self,
        arena_types: List[str],
        difficulties: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "INIT", "arenas": arena_types}
        if difficulties is not None:
            payload["arena_difficulties"] = [int(d) for d in difficulties]
        return self._rpc(payload)["obs"]

    def reset_arenas(
        self,
        arena_ids: List[int],
        arena_types: List[str],
        difficulties: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "cmd": "RESET",
            "arena_ids": arena_ids,
            "arena_types": arena_types,
        }
        if difficulties is not None:
            payload["arena_difficulties"] = [int(d) for d in difficulties]
        return self._rpc(payload)["obs"]

    def step_ticks(
        self,
        actions: List[Any],
        ticks: int = 1,
        record: bool = False,
    ) -> List[Dict[str, Any]]:
        # Accepts either [N, 12] (for ticks=1) or [N, T, 12]
        if ticks == 1 and len(actions) > 0 and isinstance(actions[0], list) and (
            len(actions[0]) == 0 or not isinstance(actions[0][0], list)
        ):
            packed = [[row] for row in actions]
        else:
            packed = actions
        payload: Dict[str, Any] = {"cmd": "STEP", "ticks": int(ticks), "actions": packed}
        if record:
            payload["record"] = True
        return self._rpc(payload)["obs"]

    def step_chunks(
        self,
        actions: List[Any],
        ticks: int = 1,
        record: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.step_ticks(actions, ticks=ticks, record=record)

    def init_survival(self, num_bots: int, macro_goals: List[str], stall_chunks: int = 4000) -> List[Dict[str, Any]]:
        return self._rpc(
            {
                "cmd": "INIT_SURVIVAL",
                "num_bots": num_bots,
                "macro_goals": macro_goals,
                "stall_chunks": stall_chunks,
            }
        )["obs"]

    def reset_survival(self, bot_ids: List[int], macro_goals: List[str]) -> List[Dict[str, Any]]:
        return self._rpc({"cmd": "RESET_SURVIVAL", "bot_ids": bot_ids, "macro_goals": macro_goals})["obs"]

    def step_survival(self, actions: List[Any], ticks: int = 1, record: bool = False) -> List[Dict[str, Any]]:
        if ticks == 1 and len(actions) > 0 and isinstance(actions[0], list) and (
            len(actions[0]) == 0 or not isinstance(actions[0][0], list)
        ):
            packed = [[row] for row in actions]
        else:
            packed = actions
        payload: Dict[str, Any] = {"cmd": "STEP_SURVIVAL", "ticks": int(ticks), "actions": packed}
        if record:
            payload["record"] = True
        return self._rpc(payload)["obs"]

    def tool_survival(self, bot_id: int, tool_name: str, target_item: str = "") -> str:
        resp = self._rpc(
            {
                "cmd": "TOOL_SURVIVAL",
                "bot_id": int(bot_id),
                "tool_name": str(tool_name),
                "target_item": str(target_item or ""),
            }
        )
        return str(resp.get("result", ""))

    def snapshot_world(self, slot_id: int = 0, radius: int = 20, y_min: int = -6, y_max: int = 16) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "SNAPSHOT",
                "slot_id": int(slot_id),
                "radius": int(radius),
                "y_min": int(y_min),
                "y_max": int(y_max),
            }
        )

    def close(self) -> None:
        try:
            if self._wfile is not None and self._rfile is not None:
                self._wfile.write(json.dumps({"cmd": "SHUTDOWN"}) + "\n")
                self._wfile.flush()
                try:
                    self._rfile.readline()
                except Exception:
                    pass
        except Exception:
            pass
        for fh in (self._rfile, self._wfile, self.sock, self._stdout_file):
            try:
                if fh is not None:
                    fh.close()
            except Exception:
                pass
        self._rfile = None
        self._wfile = None
        self.sock = None
        self._stdout_file = None

        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=3)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            self.proc = None


def obs_list_to_tensors(
    obs: List[Dict[str, Any]],
    device: str | torch.device = "cpu",
    override_goals: Optional[List[Optional[Dict[str, Any]]]] = None,
) -> Dict[str, torch.Tensor]:
    """Converts a batch of v3 Lockstep observations into RecurrentMotorPolicy input tensors."""
    n = len(obs)
    vox_arr = np.zeros((n, 15, 15, 15), dtype=np.int64)
    ent_arr = np.zeros((n, 16, 12), dtype=np.float32)
    prop_arr = np.zeros((n, 20), dtype=np.float32)
    sk_arr = np.zeros((n,), dtype=np.int64)
    rel_arr = np.zeros((n, 5), dtype=np.float32)
    tbid_arr = np.zeros((n,), dtype=np.int64)
    tid_arr = np.zeros((n,), dtype=np.int64)

    for i, o in enumerate(obs):
        if "voxels_b64" in o and o["voxels_b64"]:
            vox_arr[i] = decode_voxels_u16_b64(o["voxels_b64"])
        elif "voxels" in o:
            flat = np.asarray(o["voxels"], dtype=np.int64).reshape(-1)
            if flat.size == 15 * 15 * 15:
                vox_arr[i] = flat.reshape(15, 15, 15)

        ents = o.get("entities") or []
        for j, row in enumerate(ents[:16]):
            k = min(12, len(row))
            ent_arr[i, j, :k] = row[:k]

        prop = o.get("proprio20") or o.get("proprio24") or [0.0] * 20
        prop_arr[i, : min(20, len(prop))] = prop[:20]

        g = (override_goals[i] if override_goals and i < len(override_goals) and override_goals[i] else None) or o.get("goal_spec") or {}
        if "skill_idx" in g and g["skill_idx"] is not None:
            sk_arr[i] = int(g["skill_idx"])
        else:
            sk_arr[i] = SKILL_TO_IDX.get(str(g.get("skill_type", "explore")).lower(), 6)

        rel = g.get("target_rel_pos") or [0.0, 0.0, 0.0, 0.0, 0.0]
        rel_arr[i, : min(5, len(rel))] = rel[:5]

        tname = str(g.get("target_name", "") or "")
        r_tid, r_tbid = resolve_target_ids(tname) if tname else (0, 0)
        tid_arr[i] = int(g["target_id"]) if g.get("target_id") is not None else r_tid
        if g.get("target_block_id") is not None:
            tbid_arr[i] = int(g["target_block_id"])
        else:
            b_id = map_block_name_to_id(tname) if tname else 0
            tbid_arr[i] = b_id if b_id > 0 else r_tbid

    return {
        "voxels": torch.from_numpy(vox_arr).to(device=device, dtype=torch.long),
        "entities": torch.from_numpy(ent_arr).to(device=device, dtype=torch.float32),
        "proprio": torch.from_numpy(prop_arr).to(device=device, dtype=torch.float32),
        "skill_idx": torch.from_numpy(sk_arr).to(device=device, dtype=torch.long),
        "target_rel_pos": torch.from_numpy(rel_arr).to(device=device, dtype=torch.float32),
        "target_block_id": torch.from_numpy(tbid_arr).to(device=device, dtype=torch.long),
        "target_id": torch.from_numpy(tid_arr).to(device=device, dtype=torch.long),
    }


def _pack_replay_obs(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures `ReplayRecorder` gets dense integer `voxels` list without bloating normal training."""
    out = dict(obs)
    if "voxels" not in out and out.get("voxels_b64"):
        out["voxels"] = decode_voxels_u16_b64(out["voxels_b64"]).reshape(-1).tolist()
    return out


class Replay8TickPacker:
    """Accumulates up to 8 1-tick motor steps into a single replay chunk without dropping frames or metrics."""

    def __init__(self, recorder: Any, num_slots: int):
        self.recorder = recorder
        self.action_buf: List[List[List[float]]] = [[] for _ in range(num_slots)]
        self.val_buf: List[List[float]] = [[] for _ in range(num_slots)]
        self.rew_buf: List[float] = [0.0 for _ in range(num_slots)]
        self.frame_buf: List[List[Dict[str, Any]]] = [[] for _ in range(num_slots)]
        self.dmg_buf: List[float] = [0.0 for _ in range(num_slots)]
        self.placed_buf: List[int] = [0 for _ in range(num_slots)]
        self.mined_buf: List[int] = [0 for _ in range(num_slots)]
        self.passed_buf: List[bool] = [False for _ in range(num_slots)]

    def push_tick(
        self,
        obs_after: List[Dict[str, Any]],
        actions_1tick: List[List[float]],
        values: List[float],
        prompts: List[str],
        tools: List[str],
        env: FabricLockstepEnv,
    ) -> None:
        if self.recorder is None:
            return
        for i, o in enumerate(obs_after):
            self.action_buf[i].append(list(actions_1tick[i]))
            self.val_buf[i].append(float(values[i]))
            self.rew_buf[i] += float(o.get("reward", 0.0))
            self.frame_buf[i].extend(o.get("tick_frames") or [])
            self.dmg_buf[i] += float(o.get("damage_dealt", 0.0))
            self.placed_buf[i] += int(o.get("blocks_placed", 0))
            self.mined_buf[i] += int(o.get("blocks_mined", 0))
            self.passed_buf[i] = self.passed_buf[i] or bool(o.get("passed", False))
            if len(self.action_buf[i]) >= 8 or o.get("done", False):
                chunk = list(self.action_buf[i])
                ro = _pack_replay_obs(o)
                ro["tick_frames"] = list(self.frame_buf[i])
                ro["reward"] = self.rew_buf[i]
                ro["damage_dealt"] = self.dmg_buf[i]
                ro["blocks_placed"] = self.placed_buf[i]
                ro["blocks_mined"] = self.mined_buf[i]
                ro["passed"] = self.passed_buf[i]
                mean_v = sum(self.val_buf[i]) / max(1, len(self.val_buf[i]))
                self.recorder.record_step(
                    slot_id=i,
                    obs_after=ro,
                    actions_chunk=chunk[:8],
                    value_v=mean_v,
                    tool_gate_prob=0.0,
                    top_tool=tools[i],
                )
                self.clear_slot(i)
                if not o.get("done", False) and self.recorder.needs_world_snapshot(i, o.get("bot_pos", [0, 0, 0])):
                    snap = env.snapshot_world(i, radius=18, y_min=-6, y_max=14)
                    self.recorder.merge_world_snapshot(i, snap)
                if o.get("done", False):
                    self.recorder.finish_episode(i)

    def clear_slot(self, slot_id: int) -> None:
        self.action_buf[slot_id].clear()
        self.val_buf[slot_id].clear()
        self.rew_buf[slot_id] = 0.0
        self.frame_buf[slot_id].clear()
        self.dmg_buf[slot_id] = 0.0
        self.placed_buf[slot_id] = 0
        self.mined_buf[slot_id] = 0
        self.passed_buf[slot_id] = False


def load_gold_sequences(path: Path = MOTOR_GOLD_PATH, max_seqs: int = 256) -> List[Dict[str, torch.Tensor]]:
    if not path.exists():
        return []
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(data, list):
            return data[-max_seqs:]
    except Exception:
        pass
    return []


def save_gold_sequences(seqs: List[Dict[str, torch.Tensor]], path: Path = MOTOR_GOLD_PATH, cap: int = 256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep best-scoring + diverse trajectories capped cleanly
    trimmed = sorted(seqs, key=lambda x: float(x.get("score", 0.0)), reverse=True)[:cap]
    torch.save(trimmed, path)


def run_bptt_ppo_update(
    model: RecurrentMotorPolicy,
    optimizer: torch.optim.Optimizer,
    rollout: Dict[str, torch.Tensor],
    last_obs: List[Dict[str, Any]],
    last_hidden: torch.Tensor,
    device: str | torch.device,
    seq_len: int = 16,
    ppo_epochs: int = 3,
    minibatch_envs: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.0025,
    vf_coef: float = 0.5,
    feas_coef: float = 0.25,
    gold_seqs: Optional[List[Dict[str, torch.Tensor]]] = None,
    gold_coef: float = 0.15,
    kl_anchor_model: Optional[RecurrentMotorPolicy] = None,
    kl_anchor_coef: float = 0.0,
    override_goals: Optional[List[Optional[Dict[str, Any]]]] = None,
) -> Dict[str, float]:
    """Runs truncated-BPTT PPO + Feasibility BCE + Gold-Bank behavioral regularization."""
    T, B = rollout["rew"].shape

    # Bootstrap V(s_T)
    model.eval()
    with torch.no_grad():
        fin_t = obs_list_to_tensors(last_obs, device=device, override_goals=override_goals)
        fin_step, _ = model.step(**fin_t, hidden=last_hidden.to(device), deterministic=True)
        next_val = fin_step["value"].cpu()

    rew = rollout["rew"]       # [T, B]
    done = rollout["done"]     # [T, B]
    old_val = rollout["old_val"]
    old_logp = rollout["old_logp"]

    adv = torch.zeros_like(rew)
    last_gae = torch.zeros((B,), dtype=torch.float32)
    for t in reversed(range(T)):
        nv = next_val if t == T - 1 else old_val[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nonterminal - old_val[t]
        last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
        adv[t] = last_gae
    ret = adv + old_val

    adv_flat = adv.reshape(-1)
    adv_std = max(0.08, float(adv_flat.std().item()))
    norm_adv = ((adv - adv_flat.mean()) / adv_std).clamp(-6.0, 6.0)

    # Sequence window slices along time
    windows: List[Tuple[int, int]] = []
    t_start = 0
    while t_start < T:
        t_end = min(T, t_start + seq_len)
        windows.append((t_start, t_end))
        t_start = t_end

    model.train()
    if kl_anchor_model is not None:
        kl_anchor_model.to(device).eval()

    policy_losses, value_losses, feas_losses, ent_vals, clip_fracs, gold_losses = [], [], [], [], [], []
    env_indices = list(range(B))

    for _epoch in range(ppo_epochs):
        combos = [(w, e_start) for w in windows for e_start in range(0, B, minibatch_envs)]
        random.shuffle(combos)

        for (w0, w1), e0 in combos:
            mb_envs = env_indices[e0 : min(B, e0 + minibatch_envs)]
            if not mb_envs:
                continue
            mb_idx = torch.tensor(mb_envs, dtype=torch.long)

            # [T_w, M, ...] -> [M, T_w, ...] for RecurrentMotorPolicy.forward_sequence(B, L)
            def sl(key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
                return rollout[key][w0:w1, mb_idx].transpose(0, 1).contiguous().to(device=device, dtype=dtype)

            h0 = rollout["h_init"][w0, :, mb_idx].transpose(0, 1).contiguous().to(device=device, dtype=torch.float32)
            # Wait: rollout["h_init"] shape is [T, gru_layers, B, gru_hidden]
            # rollout["h_init"][w0][:, mb_idx] is [gru_layers, M, gru_hidden] directly!
            h0 = rollout["h_init"][w0][:, mb_idx].contiguous().to(device=device, dtype=torch.float32)

            dones_mb = sl("done", torch.float32)
            heads, _ = model.forward_sequence(
                voxels=sl("voxels", torch.long),
                entities=sl("entities", torch.float32),
                proprio=sl("proprio", torch.float32),
                skill_idx=sl("skill_idx", torch.long),
                target_rel_pos=sl("target_rel_pos", torch.float32),
                target_block_id=sl("target_block_id", torch.long),
                target_id=sl("target_id", torch.long),
                hidden=h0,
                dones=dones_mb,
            )

            logp, ent = model.compute_action_logprob_entropy(
                heads,
                sl("yaw_idx", torch.long),
                sl("pitch_idx", torch.long),
                sl("move_x_idx", torch.long),
                sl("move_z_idx", torch.long),
                sl("buttons", torch.float32),
                sl("hotbar_idx", torch.long),
            )

            old_lp_mb = sl("old_logp", torch.float32)
            adv_mb = norm_adv[w0:w1, mb_idx].transpose(0, 1).contiguous().to(device)
            ret_mb = ret[w0:w1, mb_idx].transpose(0, 1).contiguous().to(device)
            old_v_mb = sl("old_val", torch.float32)

            ratio = torch.exp((logp - old_lp_mb).clamp(-10.0, 10.0))
            surr1 = ratio * adv_mb
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
            p_loss = -torch.min(surr1, surr2).mean()

            v_pred = heads["value"]
            v_clipped = old_v_mb + (v_pred - old_v_mb).clamp(-0.5, 0.5)
            v_loss = 0.5 * torch.max((v_pred - ret_mb) ** 2, (v_clipped - ret_mb) ** 2).mean()

            feas_t = rollout["feas_target"][w0:w1, mb_idx].transpose(0, 1).contiguous().to(device)
            valid_feas = feas_t >= -0.5
            if bool(valid_feas.any().item()):
                f_loss = F.binary_cross_entropy_with_logits(
                    heads["feasibility_logit"][valid_feas],
                    feas_t[valid_feas].clamp(0.0, 1.0),
                )
            else:
                f_loss = torch.zeros((), device=device)

            ent_mean = ent.mean()
            total_loss = p_loss + vf_coef * v_loss + feas_coef * f_loss - ent_coef * ent_mean

            # Optional Gold Bank supervised anchor
            if gold_seqs and gold_coef > 0.0:
                gs = random.choice(gold_seqs)
                g_len = gs["proprio"].shape[0]
                if g_len >= 4:
                    g_take = min(seq_len, g_len)
                    s0 = random.randint(0, max(0, g_len - g_take))
                    s1 = s0 + g_take
                    g_heads, _ = model.forward_sequence(
                        voxels=gs["voxels"][s0:s1].unsqueeze(0).to(device, dtype=torch.long),
                        entities=gs["entities"][s0:s1].unsqueeze(0).to(device, dtype=torch.float32),
                        proprio=gs["proprio"][s0:s1].unsqueeze(0).to(device, dtype=torch.float32),
                        skill_idx=gs["skill_idx"][s0:s1].unsqueeze(0).to(device, dtype=torch.long),
                        target_rel_pos=gs["target_rel_pos"][s0:s1].unsqueeze(0).to(device, dtype=torch.float32),
                        target_block_id=gs["target_block_id"][s0:s1].unsqueeze(0).to(device, dtype=torch.long),
                        target_id=gs["target_id"][s0:s1].unsqueeze(0).to(device, dtype=torch.long),
                        hidden=None,
                        dones=None,
                    )
                    g_ce = (
                        F.cross_entropy(g_heads["yaw_logits"][0], gs["yaw_idx"][s0:s1].to(device, dtype=torch.long))
                        + F.cross_entropy(g_heads["pitch_logits"][0], gs["pitch_idx"][s0:s1].to(device, dtype=torch.long))
                        + F.cross_entropy(g_heads["move_x_logits"][0], gs["move_x_idx"][s0:s1].to(device, dtype=torch.long))
                        + F.cross_entropy(g_heads["move_z_logits"][0], gs["move_z_idx"][s0:s1].to(device, dtype=torch.long))
                        + F.binary_cross_entropy_with_logits(g_heads["buttons_logits"][0], gs["buttons"][s0:s1].to(device, dtype=torch.float32))
                        + 0.5 * F.cross_entropy(g_heads["hotbar_logits"][0], gs["hotbar_idx"][s0:s1].to(device, dtype=torch.long))
                    )
                    total_loss = total_loss + gold_coef * g_ce
                    gold_losses.append(float(g_ce.item()))

            # Optional KL anchor toward best checkpoint (survival stability)
            if kl_anchor_model is not None and kl_anchor_coef > 0.0:
                with torch.no_grad():
                    a_heads, _ = kl_anchor_model.forward_sequence(
                        voxels=sl("voxels", torch.long),
                        entities=sl("entities", torch.float32),
                        proprio=sl("proprio", torch.float32),
                        skill_idx=sl("skill_idx", torch.long),
                        target_rel_pos=sl("target_rel_pos", torch.float32),
                        target_block_id=sl("target_block_id", torch.long),
                        target_id=sl("target_id", torch.long),
                        hidden=h0,
                        dones=dones_mb,
                    )
                kl = F.kl_div(
                    F.log_softmax(heads["yaw_logits"], dim=-1),
                    F.softmax(a_heads["yaw_logits"], dim=-1),
                    reduction="batchmean",
                ) + F.kl_div(
                    F.log_softmax(heads["pitch_logits"], dim=-1),
                    F.softmax(a_heads["pitch_logits"], dim=-1),
                    reduction="batchmean",
                )
                total_loss = total_loss + kl_anchor_coef * kl

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            policy_losses.append(float(p_loss.item()))
            value_losses.append(float(v_loss.item()))
            feas_losses.append(float(f_loss.item()))
            ent_vals.append(float(ent_mean.item()))
            clip_fracs.append(float(((ratio - 1.0).abs() > clip_eps).float().mean().item()))

    if kl_anchor_model is not None:
        kl_anchor_model.to("cpu")

    # Explained variance on rollout values vs returns
    y_true = ret.reshape(-1)
    y_pred = old_val.reshape(-1)
    var_y = float(y_true.var().item())
    ev = 1.0 - float((y_true - y_pred).var().item()) / max(1e-5, var_y)

    return {
        "mean_rew": float(rew.mean().item()),
        "policy_loss": sum(policy_losses) / max(1, len(policy_losses)),
        "val_loss": sum(value_losses) / max(1, len(value_losses)),
        "feas_loss": sum(feas_losses) / max(1, len(feas_losses)),
        "entropy": sum(ent_vals) / max(1, len(ent_vals)),
        "clip_frac": sum(clip_fracs) / max(1, len(clip_fracs)),
        "explained_var": ev,
        "gold_ce": sum(gold_losses) / max(1, len(gold_losses)) if gold_losses else 0.0,
    }


def train_lockstep_motor(
    num_arenas: int = 16,
    total_steps: int = 8192,
    rollout_steps: int = 512,
    seq_len: int = 16,
    ppo_epochs: int = 3,
    minibatch_envs: int = 4,
    lr: float = 7.5e-5,
    init_difficulty: int = -1,
    port: int = 25600,
    max_minutes: Optional[float] = None,
    bench_only: bool = False,
    deterministic: bool = False,
    bc_checkpoint: Optional[str] = None,
    record_replays: Optional[str] = None,
) -> Dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = RecurrentMotorPolicy().to(device=device, dtype=torch.float32)
    param_count = sum(p.numel() for p in model.parameters())

    load_candidates = []
    if bc_checkpoint:
        load_candidates.append(Path(bc_checkpoint))
    load_candidates.extend([
        CHECKPOINT_DIR / "motor_policy_latest.pt",
        CHECKPOINT_DIR / "motor_policy_bc.pt",
    ])
    loaded_from_latest = False
    for cand in load_candidates:
        if cand.exists():
            raw = torch.load(cand, map_location="cpu", weights_only=False)
            sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
            model.load_state_dict(sd, strict=True)
            loaded_from_latest = (cand == CHECKPOINT_DIR / "motor_policy_latest.pt")
            print(f"[Lockstep v3] Loaded RecurrentMotorPolicy weights from {cand} ({param_count:,} params)")
            break
    else:
        print(f"[Lockstep v3] Initialized fresh RecurrentMotorPolicy ({param_count:,} params)")

    latest_ckpt = CHECKPOINT_DIR / "motor_policy_latest.pt"
    best_ckpt = CHECKPOINT_DIR / "motor_policy_best.pt"
    gold_seqs = load_gold_sequences(MOTOR_GOLD_PATH)
    print(f"[Lockstep v3] Loaded {len(gold_seqs)} Curriculum Gold Bank trajectories.")

    pool_names = [a for a, _, _ in DEFAULT_ARENA_POOL]
    if int(init_difficulty) >= 0:
        curriculum_diff: Dict[str, int] = {a: max(0, min(3, int(init_difficulty))) for a in pool_names}
    else:
        curriculum_diff = {a: 0 for a in pool_names}
        if loaded_from_latest and LOCKSTEP_METRICS_PATH.exists():
            try:
                prev_sum = json.loads(LOCKSTEP_METRICS_PATH.read_text(encoding="utf-8"))
                saved_diff = prev_sum.get("curriculum_difficulty") or {}
                for a in pool_names:
                    if a in saved_diff:
                        curriculum_diff[a] = max(0, min(3, int(saved_diff[a])))
                print(f"[Lockstep v3] Resumed curriculum difficulties: {curriculum_diff}")
            except Exception:
                pass
    curriculum_hist: Dict[str, Deque[bool]] = {a: deque(maxlen=16) for a in pool_names}
    per_arena_stats: Dict[str, Dict[str, int]] = {a: {"passed": 0, "total": 0} for a in pool_names}

    heap_gb = 3 if num_arenas >= 12 else 2
    env = FabricLockstepEnv(port=port, heap_gb=heap_gb)

    def _sig_handler(signum, frame):
        print("\n[Lockstep v3] Interrupt received — tearing down Lockstep server cleanly...")
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    env.start()
    arena_types = [pool_names[i % len(pool_names)] for i in range(num_arenas)]
    arena_diffs = [curriculum_diff[a] for a in arena_types]
    rot_cursor = num_arenas
    obs = env.init_arenas(arena_types, difficulties=arena_diffs)

    recorder = None
    packer = None
    if record_replays:
        from neural_lab.replay_recorder import ReplayRecorder

        recorder = ReplayRecorder(
            Path(record_replays),
            mode="gym",
            policy_mode="deterministic" if deterministic else "stochastic",
        )
        for i, o in enumerate(obs):
            atype = o["arena_type"]
            snap = env.snapshot_world(i, radius=18, y_min=-6, y_max=14)
            recorder.start_episode(
                i,
                _pack_replay_obs(o),
                prompt=ARENA_PROMPTS.get(atype, atype),
                tool_name=o.get("tool_name", ARENA_TOOLS.get(atype, "engage_combat")),
                snapshot=snap,
            )
        packer = Replay8TickPacker(recorder, num_arenas)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hidden = model.init_hidden(num_arenas, device=device)

    steps_per_rollout = max(1, rollout_steps // num_arenas)
    total_env_steps = 0
    episodes_finished = 0
    episodes_passed = 0
    best_win_rate = -1.0
    ppo_updates = 0
    t_start = time.perf_counter()

    # Track per-slot episode trajectories for feasibility labels & Gold Bank harvesting
    ep_uid_counter = num_arenas
    slot_ep_uid = list(range(num_arenas))
    slot_ep_steps: List[List[Dict[str, torch.Tensor]]] = [[] for _ in range(num_arenas)]
    slot_ep_rew: List[float] = [0.0 for _ in range(num_arenas)]

    last_stats: Dict[str, float] = {
        "mean_rew": 0.0,
        "policy_loss": 0.0,
        "val_loss": 0.0,
        "feas_loss": 0.0,
        "entropy": 0.0,
        "clip_frac": 0.0,
        "explained_var": 0.0,
        "gold_ce": 0.0,
    }

    try:
        while True:
            if max_minutes is not None:
                if (time.perf_counter() - t_start) / 60.0 >= max_minutes:
                    break
            elif total_env_steps >= total_steps:
                break

            buf_vox, buf_ent, buf_prop = [], [], []
            buf_sk, buf_rel, buf_tbid, buf_tid = [], [], [], []
            buf_yaw, buf_pitch, buf_mx, buf_mz, buf_btn, buf_hb = [], [], [], [], [], []
            buf_logp, buf_val, buf_rew, buf_done, buf_hinit = [], [], [], [], []
            step_ep_uids: List[List[int]] = []
            ep_outcomes: Dict[int, float] = {}

            roll_t0 = time.perf_counter()
            model.eval()

            for _ in range(steps_per_rollout):
                tens = obs_list_to_tensors(obs, device=device)
                buf_hinit.append(hidden.detach().cpu())
                step_out, next_hidden = model.step(
                    **tens,
                    hidden=hidden,
                    deterministic=deterministic,
                )

                actions_1tick = [
                    model.step_dict_to_action_tuple(model.decode_action_dict(step_out, i))
                    for i in range(num_arenas)
                ]
                next_obs = env.step_ticks(actions_1tick, ticks=1, record=(recorder is not None))

                if packer is not None:
                    packer.push_tick(
                        next_obs,
                        actions_1tick,
                        step_out["value"].detach().cpu().tolist(),
                        [ARENA_PROMPTS.get(arena_types[i], arena_types[i]) for i in range(num_arenas)],
                        [ARENA_TOOLS.get(arena_types[i], "engage_combat") for i in range(num_arenas)],
                        env,
                    )

                rews = torch.tensor([float(o.get("reward", 0.0)) for o in next_obs], dtype=torch.float32)
                dones = torch.tensor([1.0 if o.get("done", False) else 0.0 for o in next_obs], dtype=torch.float32)

                buf_vox.append(tens["voxels"].cpu())
                buf_ent.append(tens["entities"].cpu())
                buf_prop.append(tens["proprio"].cpu())
                buf_sk.append(tens["skill_idx"].cpu())
                buf_rel.append(tens["target_rel_pos"].cpu())
                buf_tbid.append(tens["target_block_id"].cpu())
                buf_tid.append(tens["target_id"].cpu())
                buf_yaw.append(step_out["yaw_idx"].cpu())
                buf_pitch.append(step_out["pitch_idx"].cpu())
                buf_mx.append(step_out["move_x_idx"].cpu())
                buf_mz.append(step_out["move_z_idx"].cpu())
                buf_btn.append(step_out["buttons"].cpu())
                buf_hb.append(step_out["hotbar_idx"].cpu())
                buf_logp.append(step_out["log_prob"].cpu())
                buf_val.append(step_out["value"].cpu())
                buf_rew.append(rews)
                buf_done.append(dones)
                step_ep_uids.append(list(slot_ep_uid))

                # Collect per-episode slices for Gold Bank & reset completed arenas
                reset_ids: List[int] = []
                reset_types: List[str] = []
                reset_diffs: List[int] = []
                for i, o in enumerate(next_obs):
                    slot_ep_rew[i] += float(o.get("reward", 0.0))
                    slot_ep_steps[i].append(
                        {
                            "voxels": tens["voxels"][i].cpu(),
                            "entities": tens["entities"][i].cpu(),
                            "proprio": tens["proprio"][i].cpu(),
                            "skill_idx": tens["skill_idx"][i].cpu(),
                            "target_rel_pos": tens["target_rel_pos"][i].cpu(),
                            "target_block_id": tens["target_block_id"][i].cpu(),
                            "target_id": tens["target_id"][i].cpu(),
                            "yaw_idx": step_out["yaw_idx"][i].cpu(),
                            "pitch_idx": step_out["pitch_idx"][i].cpu(),
                            "move_x_idx": step_out["move_x_idx"][i].cpu(),
                            "move_z_idx": step_out["move_z_idx"][i].cpu(),
                            "buttons": step_out["buttons"][i].cpu(),
                            "hotbar_idx": step_out["hotbar_idx"][i].cpu(),
                        }
                    )

                    if o.get("done", False):
                        passed = bool(o.get("passed", False))
                        ep_outcomes[slot_ep_uid[i]] = 1.0 if passed else 0.0
                        episodes_finished += 1
                        if passed:
                            episodes_passed += 1

                        atype = arena_types[i]
                        per_arena_stats[atype]["total"] += 1
                        if passed:
                            per_arena_stats[atype]["passed"] += 1
                        curriculum_hist[atype].append(passed)

                        # Auto-promote curriculum at >= 60% rolling pass rate over >= 8 episodes
                        if len(curriculum_hist[atype]) >= 8 and curriculum_diff[atype] < 3:
                            rate = sum(1 for x in curriculum_hist[atype] if x) / len(curriculum_hist[atype])
                            if rate >= 0.60:
                                curriculum_diff[atype] += 1
                                curriculum_hist[atype].clear()
                                print(f"  [Curriculum] Promoted {atype} -> diff={curriculum_diff[atype]} (pass={rate*100:.1f}%)")

                        # Harvest Curriculum + Partial-Progress Gold Bank
                        if not bench_only and (passed or slot_ep_rew[i] >= 1.5) and len(slot_ep_steps[i]) >= 4:
                            traj = {
                                k: torch.stack([st[k] for st in slot_ep_steps[i]], dim=0)
                                for k in slot_ep_steps[i][0].keys()
                            }
                            traj["score"] = torch.tensor(
                                (10.0 if passed else 0.0) + float(curriculum_diff[atype]) * 2.0 + slot_ep_rew[i]
                            )
                            gold_seqs.append(traj)
                            if len(gold_seqs) > 320:
                                gold_seqs = sorted(gold_seqs, key=lambda x: float(x["score"]), reverse=True)[:256]

                        # Reset GRU hidden state & schedule next arena
                        next_hidden[:, i, :] = 0.0
                        slot_ep_steps[i].clear()
                        slot_ep_rew[i] = 0.0
                        ep_uid_counter += 1
                        slot_ep_uid[i] = ep_uid_counter

                        next_type = pool_names[rot_cursor % len(pool_names)]
                        rot_cursor += 1
                        arena_types[i] = next_type
                        reset_ids.append(i)
                        reset_types.append(next_type)
                        reset_diffs.append(curriculum_diff[next_type])

                hidden = next_hidden
                obs = next_obs
                if reset_ids:
                    obs = env.reset_arenas(reset_ids, reset_types, difficulties=reset_diffs)
                    if recorder is not None:
                        for rid in reset_ids:
                            if packer is not None:
                                packer.clear_slot(rid)
                            nt = arena_types[rid]
                            snap = env.snapshot_world(rid, radius=18, y_min=-6, y_max=14)
                            recorder.start_episode(
                                rid,
                                _pack_replay_obs(obs[rid]),
                                prompt=ARENA_PROMPTS.get(nt, nt),
                                tool_name=obs[rid].get("tool_name", ARENA_TOOLS.get(nt, "engage_combat")),
                                snapshot=snap,
                            )

                total_env_steps += num_arenas

            roll_dt = max(1e-4, time.perf_counter() - roll_t0)
            roll_tps = (steps_per_rollout * num_arenas) / roll_dt

            # Assign realized feasibility targets (-1.0 for incomplete episodes at rollout boundary)
            T_roll = len(buf_rew)
            feas_target = torch.full((T_roll, num_arenas), -1.0, dtype=torch.float32)
            for t_idx in range(T_roll):
                for b_idx in range(num_arenas):
                    uid = step_ep_uids[t_idx][b_idx]
                    if uid in ep_outcomes:
                        feas_target[t_idx, b_idx] = ep_outcomes[uid]

            if not bench_only:
                rollout_pack = {
                    "voxels": torch.stack(buf_vox, dim=0),
                    "entities": torch.stack(buf_ent, dim=0),
                    "proprio": torch.stack(buf_prop, dim=0),
                    "skill_idx": torch.stack(buf_sk, dim=0),
                    "target_rel_pos": torch.stack(buf_rel, dim=0),
                    "target_block_id": torch.stack(buf_tbid, dim=0),
                    "target_id": torch.stack(buf_tid, dim=0),
                    "yaw_idx": torch.stack(buf_yaw, dim=0),
                    "pitch_idx": torch.stack(buf_pitch, dim=0),
                    "move_x_idx": torch.stack(buf_mx, dim=0),
                    "move_z_idx": torch.stack(buf_mz, dim=0),
                    "buttons": torch.stack(buf_btn, dim=0),
                    "hotbar_idx": torch.stack(buf_hb, dim=0),
                    "old_logp": torch.stack(buf_logp, dim=0),
                    "old_val": torch.stack(buf_val, dim=0),
                    "rew": torch.stack(buf_rew, dim=0),
                    "done": torch.stack(buf_done, dim=0),
                    "h_init": torch.stack(buf_hinit, dim=0),
                    "feas_target": feas_target,
                }
                last_stats = run_bptt_ppo_update(
                    model=model,
                    optimizer=optimizer,
                    rollout=rollout_pack,
                    last_obs=obs,
                    last_hidden=hidden,
                    device=device,
                    seq_len=seq_len,
                    ppo_epochs=ppo_epochs,
                    minibatch_envs=minibatch_envs,
                    gold_seqs=gold_seqs,
                )
                ppo_updates += 1

            win_pct = (episodes_passed / max(1, episodes_finished)) * 100.0
            mean_diff = sum(curriculum_diff.values()) / max(1, len(curriculum_diff))
            print(
                f"  [Lockstep v3 | {total_env_steps}/{total_steps}] {roll_tps:.0f} TPS | "
                f"Eps={episodes_finished} Pass={win_pct:.1f}% Diff={mean_diff:.2f} | "
                f"Rew={last_stats['mean_rew']:+.4f} EV={last_stats['explained_var']:+.3f} "
                f"Ent={last_stats['entropy']:.2f} FeasBCE={last_stats['feas_loss']:.3f}"
            )

            if not bench_only:
                with open(LOCKSTEP_HISTORY_PATH, "a", encoding="utf-8") as hf:
                    hf.write(
                        json.dumps(
                            {
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "ppo_update": ppo_updates,
                                "total_steps": total_env_steps,
                                "tps": round(roll_tps, 1),
                                "episodes_finished": episodes_finished,
                                "episodes_passed": episodes_passed,
                                "win_rate_pct": round(win_pct, 2),
                                "mean_difficulty": round(mean_diff, 2),
                                "curriculum_diff": curriculum_diff,
                                **{k: round(float(v), 4) for k, v in last_stats.items()},
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )

            if not bench_only and episodes_finished >= 8 and win_pct > best_win_rate:
                best_win_rate = win_pct
                torch.save({"model_state_dict": model.state_dict(), "win_rate_pct": win_pct}, best_ckpt)
    finally:
        env.close()

    if recorder is not None:
        recorder.flush_active_as_completed()
        recorder.save_curated_playlist(max_per_category=3)

    if not bench_only:
        torch.save({"model_state_dict": model.state_dict(), "total_steps": total_env_steps}, latest_ckpt)
        if gold_seqs:
            save_gold_sequences(gold_seqs, MOTOR_GOLD_PATH)
        print(f"[Lockstep v3] Saved latest checkpoint to {latest_ckpt}")

    elapsed = max(1e-4, time.perf_counter() - t_start)
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    summary = {
        "status": "success",
        "version": "v3",
        "num_arenas": num_arenas,
        "total_ticks": total_env_steps,
        "elapsed_seconds": round(elapsed, 2),
        "effective_tps": round(total_env_steps / elapsed, 1),
        "episodes_finished": episodes_finished,
        "episodes_passed": episodes_passed,
        "win_rate_pct": round((episodes_passed / max(1, episodes_finished)) * 100.0, 2),
        "ppo_updates": ppo_updates,
        "curriculum_difficulty": curriculum_diff,
        "per_arena_stats": per_arena_stats,
        "gold_bank_size": len(gold_seqs),
        "peak_vram_mb": round(peak_vram, 1),
        "last_stats": {k: round(float(v), 4) for k, v in last_stats.items()},
    }
    if not bench_only:
        with open(LOCKSTEP_METRICS_PATH, "w", encoding="utf-8") as mf:
            json.dump(summary, mf, indent=2)
        refresh_training_dashboard()
    print(json.dumps(summary, indent=2))
    return summary


def refresh_training_dashboard() -> None:
    """Regenerates minebench/results/training_dashboard.html after Lockstep runs."""
    node_exe = ROOT_DIR / ".runtime" / "node" / "node.exe"
    gen_js = ROOT_DIR / "minebench" / "dist" / "minebench" / "generate_training_graphs.js"
    if node_exe.exists() and gen_js.exists():
        try:
            subprocess.run([str(node_exe), str(gen_js)], cwd=str(ROOT_DIR), capture_output=True, timeout=15)
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroCraft v3 1-Tick Recurrent BPTT PPO Trainer")
    parser.add_argument("--arenas", type=int, default=16)
    parser.add_argument("--total-steps", "--total-chunks", dest="total_steps", type=int, default=8192)
    parser.add_argument("--rollout-steps", "--rollout-chunks", dest="rollout_steps", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-envs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=7.5e-5)
    parser.add_argument("--init-difficulty", type=int, default=-1, help="0..3 or -1 to auto-resume from lockstep_motor_summary.json")
    parser.add_argument("--minutes", type=float, default=None)
    parser.add_argument("--port", type=int, default=25600)
    parser.add_argument("--bc-checkpoint", type=str, default=None)
    parser.add_argument("--record-replays", type=str, default=None)
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    train_lockstep_motor(
        num_arenas=args.arenas,
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        seq_len=args.seq_len,
        ppo_epochs=args.ppo_epochs,
        minibatch_envs=args.minibatch_envs,
        lr=args.lr,
        init_difficulty=args.init_difficulty,
        port=args.port,
        max_minutes=args.minutes,
        bench_only=args.bench_only,
        deterministic=args.deterministic,
        bc_checkpoint=args.bc_checkpoint,
        record_replays=args.record_replays,
    )
