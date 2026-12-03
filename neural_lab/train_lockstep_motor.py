"""
NeuroCraft Headless Fabric 1.20.4 Lockstep Bulk Motor RL Trainer (RTX 5060 GPU)
===============================================================================
Drives N parallel Mojang 1.20.4 arenas in zero-sleep lockstep (100% real vanilla
physics & mob AI, zero Mineflayer/TCP client overhead) with batched BF16 inference
and Clipped PPO + Stratified Gold Anchor updates on the 211.4M MinecraftActionHead.

Usage:
  neural_lab\\.venv\\Scripts\\python.exe neural_lab\\train_lockstep_motor.py --arenas 8 --total-chunks 1024
"""

import argparse
import atexit
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from neural_lab.action_head import (
    AIM_STD_MAX,
    AIM_STD_MIN,
    CANONICAL_MOTOR_TOOLS,
    CHUNK_SIZE,
    ENTITY_FEAT_DIM,
    LATENT_DIM,
    MOVE_STD_MAX,
    MOVE_STD_MIN,
    NUM_ENTITIES,
    PROPRIOCEPTION_DIM,
    MinecraftActionHead,
)
from neural_lab.train_action_head import (
    TOOL_TO_IDX,
    _resolve_canonical_motor_tool,
    load_motor_chunks_with_returns,
)

LOCKSTEP_SERVER_DIR = ROOT_DIR / "lockstep_sim" / "server"
CHECKPOINT_DIR = ROOT_DIR / "neural_lab" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "neural_lab" / "results"
MINEBENCH_RESULTS_DIR = ROOT_DIR / "minebench" / "results"
CACHED_LATENTS_PATH = RESULTS_DIR / "cached_motor_latents.pt"
LOCKSTEP_METRICS_PATH = RESULTS_DIR / "lockstep_metrics.json"
LOCKSTEP_HISTORY_PATH = RESULTS_DIR / "lockstep_history.jsonl"
MOTOR_GOLD_PATH = MINEBENCH_RESULTS_DIR / "real_motor_gold.jsonl"

DEFAULT_ARENA_POOL: List[Tuple[str, str, str]] = [
    ("combat_zombie_skirmish", "engage_combat", "Defeat the hostile zombie using sword melee and shield blocking."),
    ("combat_skeleton_duel", "engage_combat", "Close distance on the skeleton archer while blocking arrows and eliminate it."),
    ("combat_creeper_kiting", "engage_combat", "Kite and eliminate the creeper without letting it explode."),
    ("combat_spider_swarm", "engage_combat", "Fight off and defeat the swarm of spiders in the arena."),
    ("pvp_duel_melee", "engage_combat", "Win the 1v1 armored melee duel with strafing, critical hits, and shield timing."),
    ("agility_sky_parkour", "navigate_parkour_or_bridge", "Sprint-jump across the elevated stone brick platforms to reach the emerald goal block."),
    ("agility_ravine_bridge", "navigate_parkour_or_bridge", "Sneak-bridge across the ravine using cobblestone blocks to reach the emerald goal platform."),
]

ARENA_PROMPTS: Dict[str, str] = {a: p for a, _, p in DEFAULT_ARENA_POOL}
ARENA_TOOLS: Dict[str, str] = {a: t for a, t, _ in DEFAULT_ARENA_POOL}


def load_or_compute_prompt_latents(
    prompts_dict: Dict[str, str],
    cache_path: Path,
    device: str,
) -> Dict[str, torch.Tensor]:
    """
    Loads or extracts 1,536-dim Qwen2.5-Coder-1.5B latent intent vectors for a dict of prompt strings,
    caching to disk and freeing SLM VRAM immediately.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if isinstance(cached, dict) and all(k in cached and cached[k].shape == (LATENT_DIM,) for k in prompts_dict):
                return {k: v.float().to(device) for k, v in cached.items()}
        except Exception as e:
            print(f"[Lockstep] Cache reload notice ({e}); recomputing SLM latents...")

    latents_cpu: Dict[str, torch.Tensor] = {}
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        model_id = os.environ.get("SLM_MODEL_ID", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
        adapter_dir = CHECKPOINT_DIR / "slm_minecraft_savant_latest"
        print(f"[Lockstep] Extracting {len(prompts_dict)} x 1,536-dim SLM latent intents from {model_id}...")
        tok = AutoTokenizer.from_pretrained(model_id)
        slm = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map=device if torch.cuda.is_available() else "cpu",
        )
        if adapter_dir.exists():
            slm = PeftModel.from_pretrained(slm, str(adapter_dir))
            slm = slm.merge_and_unload()
        slm.eval()
        with torch.no_grad():
            for key, prompt in prompts_dict.items():
                msgs = [
                    {"role": "system", "content": "You are NeuroCraft, an autonomous Minecraft survival & combat agent."},
                    {"role": "user", "content": prompt},
                ]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(text, return_tensors="pt").to(slm.device)
                out = slm(**enc, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[-1][0, -1, :].float().cpu()
                latents_cpu[key] = h
        del slm, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.save(latents_cpu, cache_path)
        print(f"[Lockstep] Cached {len(latents_cpu)} real SLM intent latents to {cache_path}")
    except Exception as e:
        print(f"[Lockstep] Warning: Could not load SLM for latent extraction ({e}); using deterministic fallback latents.")
        for idx, key in enumerate(prompts_dict.keys()):
            gen = torch.Generator().manual_seed(4200 + idx)
            latents_cpu[key] = torch.randn(LATENT_DIM, generator=gen) * 0.5

    return {k: v.float().to(device) for k, v in latents_cpu.items()}


def load_or_compute_motor_latents(device: str) -> Dict[str, torch.Tensor]:
    """Loads cached 1,536-dim SLM latent intent vectors per gym arena prompt."""
    return load_or_compute_prompt_latents(ARENA_PROMPTS, CACHED_LATENTS_PATH, device)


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
        self.rfile = None
        self.wfile = None
        atexit.register(self.close)

    def start(self) -> None:
        launcher = self.server_dir / "fabric-server-launch.jar"
        if not launcher.exists():
            raise FileNotFoundError(f"Fabric launcher JAR not found at {launcher}")

        cmd = [
            "java",
            f"-Xmx{self.heap_gb}G",
            "-Xms1G",
            "-Dneurocraft.lockstep=true",
            f"-Dneurocraft.port={self.port}",
            "-jar",
            str(launcher),
            "nogui",
        ]
        print(f"[Lockstep] Launching Fabric 1.20.4 Lockstep server on 127.0.0.1:{self.port} ({self.server_dir.name})...")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        t0 = time.perf_counter()
        ready = False
        assert self.proc.stdout is not None
        while time.perf_counter() - t0 < self.startup_timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Fabric Lockstep server exited early with code {self.proc.returncode}")
            line = self.proc.stdout.readline()
            if not line:
                time.sleep(0.05)
                continue
            if "[NeuroCraft Lockstep] READY" in line:
                ready = True
                print(f"[Lockstep] Server ready in {time.perf_counter() - t0:.1f}s!")
                break
            if "ERROR" in line or "Exception" in line or "Failed" in line:
                print(f"  [Fabric] {line.strip()}")

        if not ready:
            self.close()
            raise TimeoutError(f"Fabric Lockstep server did not become ready within {self.startup_timeout_s}s")

        self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=60.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("r", encoding="utf-8", buffering=65536)
        self.wfile = self.sock.makefile("w", encoding="utf-8", buffering=65536)

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.wfile is not None and self.rfile is not None
        self.wfile.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.wfile.flush()
        line = self.rfile.readline()
        if not line:
            raise ConnectionError("Fabric Lockstep server closed connection unexpectedly.")
        return json.loads(line)

    def init_arenas(self, arena_types: List[str]) -> List[Dict[str, Any]]:
        resp = self._rpc({"cmd": "INIT", "arenas": arena_types})
        return resp["obs"]

    def reset_arenas(self, arena_ids: List[int], arena_types: List[str]) -> List[Dict[str, Any]]:
        resp = self._rpc({"cmd": "RESET", "arena_ids": arena_ids, "arena_types": arena_types})
        return resp["obs"]

    def step_chunks(self, actions: List[List[List[float]]], ticks: int = CHUNK_SIZE, record: bool = False) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "STEP", "ticks": ticks, "actions": actions}
        if record:
            payload["record"] = True
        resp = self._rpc(payload)
        return resp["obs"]

    def init_survival(self, num_bots: int, macro_goals: List[str], stall_chunks: int = 4000) -> List[Dict[str, Any]]:
        resp = self._rpc({"cmd": "INIT_SURVIVAL", "num_bots": num_bots, "macro_goals": macro_goals, "stall_chunks": stall_chunks})
        return resp["obs"]

    def reset_survival(self, bot_ids: List[int], macro_goals: List[str]) -> List[Dict[str, Any]]:
        resp = self._rpc({"cmd": "RESET_SURVIVAL", "bot_ids": bot_ids, "macro_goals": macro_goals})
        return resp["obs"]

    def step_survival(self, actions: List[List[List[float]]], ticks: int = CHUNK_SIZE, record: bool = False) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "STEP_SURVIVAL", "ticks": ticks, "actions": actions}
        if record:
            payload["record"] = True
        resp = self._rpc(payload)
        return resp["obs"]

    def tool_survival(self, bot_id: int, tool_name: str, target_item: str = "") -> str:
        resp = self._rpc({"cmd": "TOOL_SURVIVAL", "bot_id": bot_id, "tool_name": tool_name, "target_item": target_item})
        return str(resp.get("result", ""))

    def snapshot_world(self, slot_id: int, radius: int = 22, y_min: int = -8, y_max: int = 18) -> Dict[str, Any]:
        return self._rpc({"cmd": "SNAPSHOT", "slot_id": slot_id, "radius": radius, "y_min": y_min, "y_max": y_max})

    def close(self) -> None:
        try:
            if self.wfile is not None and self.sock is not None:
                self._rpc({"cmd": "SHUTDOWN"})
        except Exception:
            pass
        for h in (self.wfile, self.rfile, self.sock):
            try:
                if h is not None:
                    h.close()
            except Exception:
                pass
        self.wfile = None
        self.rfile = None
        self.sock = None
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        self.proc = None


def obs_list_to_tensors(
    obs_list: List[Dict[str, Any]],
    latents_map: Dict[str, torch.Tensor],
    device: str,
    per_slot_latents: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(obs_list)
    lat = torch.zeros(n, LATENT_DIM, dtype=torch.float32, device=device)
    prop = torch.zeros(n, PROPRIOCEPTION_DIM, dtype=torch.float32, device=device)
    vox = torch.zeros(n, 15, 15, 15, dtype=torch.long, device=device)
    ent = torch.zeros(n, NUM_ENTITIES, ENTITY_FEAT_DIM, dtype=torch.float32, device=device)
    tool_ids = torch.zeros(n, dtype=torch.long, device=device)

    for i, o in enumerate(obs_list):
        atype = o["arena_type"]
        h = per_slot_latents[i] if per_slot_latents is not None else latents_map[atype]
        lat[i] = (h * 0.1).clamp(-10.0, 10.0)
        prop[i] = torch.tensor(o["proprio24"], dtype=torch.float32, device=device)
        vox[i] = torch.tensor(o["voxels"], dtype=torch.long, device=device).view(15, 15, 15).clamp(0, 31)
        ent[i] = torch.tensor(o["entities"], dtype=torch.float32, device=device)
        canon = _resolve_canonical_motor_tool(o.get("tool_name", ARENA_TOOLS.get(atype, "engage_combat")))
        tool_ids[i] = TOOL_TO_IDX.get(canon, 0)
    return lat, prop, vox, ent, tool_ids


def sample_motor_actions(
    model: MinecraftActionHead,
    lat_t: torch.Tensor,
    prop_t: torch.Tensor,
    vox_t: torch.Tensor,
    ent_t: torch.Tensor,
    dtype: torch.dtype,
    correlated_explore: bool = True,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Runs batched ActionHead inference and on-policy action sampling.
    When deterministic=True, returns pure mean policy (aim_mu, move_mu, probs >= 0.5)
    with zero exploration noise for clean evaluation & showcase replays.
    """
    with torch.no_grad():
        out = model(lat_t.to(dtype), prop_t.to(dtype), voxels=vox_t, entities=ent_t.to(dtype))
        aim_mu = torch.nan_to_num(out["trajectory_aim"].float(), nan=0.0)
        move_mu = torch.nan_to_num(out["trajectory_movement"].float(), nan=0.0)
        disc_logits = torch.nan_to_num(out["trajectory_discrete_logits"].float(), nan=0.0).clamp(-10.0, 10.0)
        ext_logits = torch.nan_to_num(out["trajectory_extended_logits"].float(), nan=0.0).clamp(-10.0, 10.0)
        disc_probs = torch.sigmoid(disc_logits)
        ext_probs = torch.sigmoid(ext_logits)

        if deterministic:
            aim_act = aim_mu.clone()
            aim_act[:, :, 0] = aim_act[:, :, 0].clamp(-180.0, 180.0)
            aim_act[:, :, 1] = aim_act[:, :, 1].clamp(-90.0, 90.0)
            move_act = move_mu.clamp(-1.0, 1.0)
            disc_act = (disc_probs >= 0.5).float()
            ext_act = (ext_probs >= 0.5).float()
            old_logp, _, old_val = model.evaluate_action_chunk(out, aim_act, move_act, disc_act, ext_act)
            return aim_act, move_act, disc_act, ext_act, old_logp, old_val, out

        aim_std, move_std = model.get_action_stds()
        if correlated_explore and CHUNK_SIZE > 1:
            eps = torch.empty_like(aim_mu)
            eps[:, 0, :] = torch.randn_like(aim_mu[:, 0, :])
            rho = 0.75
            scale = math.sqrt(max(1e-6, 1.0 - rho * rho))
            for t_k in range(1, CHUNK_SIZE):
                eps[:, t_k, :] = rho * eps[:, t_k - 1, :] + scale * torch.randn_like(aim_mu[:, 0, :])
        else:
            eps = torch.randn_like(aim_mu)
        aim_act = aim_mu + eps * aim_std.view(1, 1, 2)
        aim_act[:, :, 0] = aim_act[:, :, 0].clamp(-180.0, 180.0)
        aim_act[:, :, 1] = aim_act[:, :, 1].clamp(-90.0, 90.0)
        move_act = (move_mu + torch.randn_like(move_mu) * move_std.view(1, 1, 2)).clamp(-1.0, 1.0)
        disc_probs = torch.sigmoid(disc_logits)
        if correlated_explore and CHUNK_SIZE > 1:
            half = max(1, CHUNK_SIZE // 2)
            # Half-chunk coherent copula holds for sustained skills: sneak (2) and shield/place use_item (4)
            def _half_chunk_bernoulli(probs_2d: torch.Tensor) -> torch.Tensor:
                u0 = torch.rand((probs_2d.shape[0], 1), device=probs_2d.device).expand(-1, half)
                u1 = torch.rand((probs_2d.shape[0], 1), device=probs_2d.device).expand(-1, CHUNK_SIZE - half)
                return (torch.cat([u0, u1], dim=1) < probs_2d).float()

            disc_act = torch.distributions.Bernoulli(probs=disc_probs).sample()
            disc_act[:, :, 2] = _half_chunk_bernoulli(disc_probs[:, :, 2])  # sneak (bridge edge-clamp)
            disc_act[:, :, 4] = _half_chunk_bernoulli(disc_probs[:, :, 4])  # use_item (5+ tick shield & place)

            ext_probs = torch.sigmoid(ext_logits)
            dig_act = _half_chunk_bernoulli(ext_probs[:, :, 0])
            drop_act = torch.distributions.Bernoulli(probs=ext_probs[:, :, 1]).sample()
            ext_act = torch.stack([dig_act, drop_act], dim=-1)
        else:
            disc_act = torch.distributions.Bernoulli(probs=disc_probs).sample()
            ext_act = torch.distributions.Bernoulli(logits=ext_logits).sample()
        old_logp, _, old_val = model.evaluate_action_chunk(out, aim_act, move_act, disc_act, ext_act)
    return aim_act, move_act, disc_act, ext_act, old_logp, old_val, out


def run_ppo_rollout_update(
    model: MinecraftActionHead,
    optimizer: torch.optim.Optimizer,
    buf_lat: List[torch.Tensor],
    buf_prop: List[torch.Tensor],
    buf_vox: List[torch.Tensor],
    buf_ent: List[torch.Tensor],
    buf_aim: List[torch.Tensor],
    buf_move: List[torch.Tensor],
    buf_disc: List[torch.Tensor],
    buf_ext: List[torch.Tensor],
    buf_tool: List[torch.Tensor],
    buf_old_logp: List[torch.Tensor],
    buf_old_val: List[torch.Tensor],
    buf_rew: List[torch.Tensor],
    buf_done: List[torch.Tensor],
    final_obs: List[Dict[str, Any]],
    latents_map: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    ppo_epochs: int,
    batch_size: int,
    gold_tensors: Optional[Tuple[torch.Tensor, ...]],
    gold_ratio: float,
    bench_only: bool = False,
    per_slot_latents: Optional[List[torch.Tensor]] = None,
    gamma: float = 0.95,
    lam: float = 0.90,
    adv_std_floor: float = 0.10,
    kl_anchor_model: Optional[MinecraftActionHead] = None,
    kl_anchor_weight: float = 0.0,
    buf_gate: Optional[List[torch.Tensor]] = None,
) -> Dict[str, float]:
    """Computes bootstrapped GAE returns/advantages and runs Clipped PPO updates."""
    T = len(buf_rew)
    num_slots = len(final_obs)
    rew_t = torch.stack(buf_rew, dim=0)     # [T, N]
    done_t = torch.stack(buf_done, dim=0)   # [T, N]
    val_t = torch.stack(buf_old_val, dim=0) # [T, N]
    adv_t = torch.zeros_like(rew_t)
    ret_t = torch.zeros_like(rew_t)
    gae = torch.zeros(num_slots, dtype=torch.float32, device=device)
    with torch.no_grad():
        last_lat, last_prop, last_vox, last_ent, _ = obs_list_to_tensors(
            final_obs, latents_map, device, per_slot_latents=per_slot_latents
        )
        last_out = model(last_lat.to(dtype), last_prop.to(dtype), voxels=last_vox, entities=last_ent.to(dtype))
        next_val = torch.nan_to_num(last_out["value"].float(), nan=0.0, posinf=10.0, neginf=-10.0)
    for t_idx in reversed(range(T)):
        mask = 1.0 - done_t[t_idx]
        delta = rew_t[t_idx] + gamma * next_val * mask - val_t[t_idx]
        gae = delta + gamma * lam * mask * gae
        adv_t[t_idx] = gae
        ret_t[t_idx] = gae + val_t[t_idx]
        next_val = val_t[t_idx]

    ret_flat = ret_t.reshape(-1)
    val_flat = val_t.reshape(-1)
    ret_var = torch.var(ret_flat, unbiased=False)
    explained_var = 0.0
    if float(ret_var.item()) > 1e-6:
        ev = 1.0 - float(torch.var(ret_flat - val_flat, unbiased=False).item()) / float(ret_var.item())
        explained_var = max(-2.0, min(1.0, ev))

    stats = {
        "mean_rew": float(rew_t.mean().item()),
        "explained_var": explained_var,
        "gold_aim_err": 0.0,
        "onpol_aim_err": 0.0,
        "clip_frac": 0.0,
        "val_loss": 0.0,
    }
    if bench_only:
        return stats

    f_lat = torch.cat(buf_lat, dim=0)
    f_prop = torch.cat(buf_prop, dim=0)
    f_vox = torch.cat(buf_vox, dim=0)
    f_ent = torch.cat(buf_ent, dim=0)
    f_aim = torch.cat(buf_aim, dim=0)
    f_move = torch.cat(buf_move, dim=0)
    f_disc = torch.cat(buf_disc, dim=0)
    f_ext = torch.cat(buf_ext, dim=0)
    f_tool = torch.cat(buf_tool, dim=0)
    if buf_gate is not None:
        f_gate = torch.cat(buf_gate, dim=0).float()
    else:
        none_idx = TOOL_TO_IDX.get("none", -1)
        f_gate = (f_tool != none_idx).float()
    f_val_tgt = ret_flat
    f_w = torch.ones_like(f_val_tgt)
    f_is_gold = torch.zeros_like(f_val_tgt)
    f_old_logp = torch.cat(buf_old_logp, dim=0)
    raw_adv = adv_t.reshape(-1)
    f_adv = ((raw_adv - raw_adv.mean()) / raw_adv.std(unbiased=False).clamp(min=adv_std_floor)).clamp(-2.0, 2.5)

    if gold_tensors is not None and gold_ratio > 0.0:
        g_n = min(gold_tensors[0].shape[0], max(32, int(f_lat.shape[0] * gold_ratio)))
        g_idx = torch.randperm(gold_tensors[0].shape[0], device=device)[:g_n]
        all_lat = torch.cat([f_lat, gold_tensors[0][g_idx]], dim=0)
        all_prop = torch.cat([f_prop, gold_tensors[1][g_idx]], dim=0)
        all_vox = torch.cat([f_vox, gold_tensors[2][g_idx]], dim=0)
        all_ent = torch.cat([f_ent, gold_tensors[3][g_idx]], dim=0)
        all_aim = torch.cat([f_aim, gold_tensors[4][g_idx]], dim=0)
        all_move = torch.cat([f_move, gold_tensors[5][g_idx]], dim=0)
        all_disc = torch.cat([f_disc, gold_tensors[6][g_idx]], dim=0)
        all_ext = torch.cat([f_ext, gold_tensors[7][g_idx]], dim=0)
        all_tool = torch.cat([f_tool, gold_tensors[8][g_idx]], dim=0)
        all_gate = torch.cat([f_gate, gold_tensors[9][g_idx]], dim=0)
        all_val = torch.cat([f_val_tgt, gold_tensors[10][g_idx]], dim=0)
        all_w = torch.cat([f_w, gold_tensors[11][g_idx]], dim=0)
        all_gold = torch.cat([f_is_gold, torch.ones(g_n, device=device)], dim=0)
        all_old_lp = torch.cat([f_old_logp, torch.zeros(g_n, device=device)], dim=0)
        all_adv = torch.cat([f_adv, torch.zeros(g_n, device=device)], dim=0)
    else:
        all_lat, all_prop, all_vox, all_ent = f_lat, f_prop, f_vox, f_ent
        all_aim, all_move, all_disc, all_ext = f_aim, f_move, f_disc, f_ext
        all_tool, all_gate, all_val, all_w = f_tool, f_gate, f_val_tgt, f_w
        all_gold, all_old_lp, all_adv = f_is_gold, f_old_logp, f_adv

    ds = TensorDataset(
        all_lat, all_prop, all_vox, all_ent, all_aim, all_move, all_disc, all_ext,
        all_tool, all_gate, all_val, all_w, all_gold, all_old_lp, all_adv
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    g_aim_sum, g_aim_cnt = 0.0, 0
    o_aim_sum, o_aim_cnt = 0.0, 0
    clip_sum, fresh_b_cnt = 0.0, 0
    val_loss_sum, b_cnt = 0.0, 0

    for _ep in range(ppo_epochs):
        model.eval()
        for (
            b_lat, b_prop, b_vox, b_ent, b_aim, b_move, b_disc, b_ext,
            b_tool, b_gate, b_val, b_w, b_gold, b_old_lp, b_adv
        ) in loader:
            optimizer.zero_grad()
            out = model(b_lat.to(dtype), b_prop.to(dtype), voxels=b_vox, entities=b_ent.to(dtype))
            new_lp, ent, pred_val = model.evaluate_action_chunk(out, b_aim, b_move, b_disc, b_ext)
            fresh_m = b_gold < 0.5
            gold_m = b_gold >= 0.5

            loss_ppo = torch.tensor(0.0, device=device)
            loss_kl = torch.tensor(0.0, device=device)
            loss_val = torch.tensor(0.0, device=device)
            if fresh_m.any():
                delta_lp = ((new_lp - b_old_lp) * float(CHUNK_SIZE)).clamp(-4.0, 4.0)
                ratio = torch.exp(delta_lp)
                s1 = ratio * b_adv
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv
                loss_ppo = -torch.min(s1, s2)[fresh_m].mean()
                loss_kl = 0.01 * ((new_lp - b_old_lp)[fresh_m] ** 2).mean()
                loss_val = F.smooth_l1_loss(pred_val[fresh_m].float(), b_val[fresh_m].float()) * 0.5
                clip_sum += float(((ratio[fresh_m] - 1.0).abs() > 0.2).float().mean().item())
                fresh_b_cnt += 1

            loss_anchor = torch.tensor(0.0, device=device)
            if gold_m.any():
                gw = b_w[gold_m].clamp(min=0.25)
                gw = gw / gw.mean().clamp(min=1e-4)
                l_aim = (F.mse_loss(out["trajectory_aim"][gold_m].float(), b_aim[gold_m].float(), reduction="none").mean(dim=(1, 2)) * gw).mean() * 0.015
                l_mov = (F.mse_loss(out["trajectory_movement"][gold_m].float(), b_move[gold_m].float(), reduction="none").mean(dim=(1, 2)) * gw).mean() * 1.5
                l_dsc = (F.binary_cross_entropy_with_logits(out["trajectory_discrete_logits"][gold_m].float(), b_disc[gold_m].float(), reduction="none").mean(dim=(1, 2)) * gw).mean() * 1.5
                loss_anchor = (l_aim + l_mov + l_dsc) * 0.02

            loss_policy_kl = torch.tensor(0.0, device=device)
            if kl_anchor_model is not None and kl_anchor_weight > 0.0:
                with torch.no_grad():
                    anc_out = kl_anchor_model(b_lat.to(dtype), b_prop.to(dtype), voxels=b_vox, entities=b_ent.to(dtype))
                kl_aim = F.mse_loss(out["trajectory_aim"].float(), anc_out["trajectory_aim"].float()) * 0.005
                kl_mov = F.mse_loss(out["trajectory_movement"].float(), anc_out["trajectory_movement"].float())
                kl_dsc = F.binary_cross_entropy_with_logits(
                    out["trajectory_discrete_logits"].float().clamp(-10.0, 10.0),
                    torch.sigmoid(anc_out["trajectory_discrete_logits"].float().clamp(-10.0, 10.0)),
                )
                loss_policy_kl = kl_anchor_weight * (kl_aim + kl_mov + kl_dsc)

            loss_tool = torch.tensor(0.0, device=device)
            tool_sup_m = gold_m | (fresh_m & ((b_adv > 0.0) | (b_gate > 0.5)))
            if tool_sup_m.any():
                l_t = F.cross_entropy(out["tool_logits"][tool_sup_m].float(), b_tool[tool_sup_m]) * 0.20
                gate_sup_m = tool_sup_m & (b_gate >= 0.0)
                l_g = (
                    F.binary_cross_entropy_with_logits(out["tool_gate_logit"][gate_sup_m].float(), b_gate[gate_sup_m].float()) * 0.15
                    if gate_sup_m.any()
                    else torch.tensor(0.0, device=device)
                )
                loss_tool = l_t + l_g

            loss_ent = -0.0001 * ent.mean()
            total_loss = 1.0 * loss_ppo + loss_kl + loss_anchor + loss_policy_kl + loss_tool + loss_val + loss_ent
            if not torch.isfinite(total_loss):
                continue
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            val_loss_sum += float(loss_val.detach().item())
            with torch.no_grad():
                model.aim_log_std.data.clamp_(math.log(AIM_STD_MIN), math.log(AIM_STD_MAX))
                model.move_log_std.data.clamp_(math.log(MOVE_STD_MIN), math.log(MOVE_STD_MAX))
                if gold_m.any():
                    g_aim_sum += float(torch.abs(out["trajectory_aim"][gold_m].float() - b_aim[gold_m].float()).mean().item())
                    g_aim_cnt += 1
                if fresh_m.any():
                    o_aim_sum += float(torch.abs(out["trajectory_aim"][fresh_m].float() - b_aim[fresh_m].float()).mean().item())
                    o_aim_cnt += 1
            b_cnt += 1

    stats["gold_aim_err"] = g_aim_sum / max(1, g_aim_cnt)
    stats["onpol_aim_err"] = o_aim_sum / max(1, o_aim_cnt)
    stats["clip_frac"] = clip_sum / max(1, fresh_b_cnt)
    stats["val_loss"] = val_loss_sum / max(1, b_cnt)
    return stats


def run_deterministic_eval_probe(
    env: FabricLockstepEnv,
    model: MinecraftActionHead,
    latents_map: Dict[str, torch.Tensor],
    pool_names: List[str],
    num_arenas: int,
    device: str,
    dtype: torch.dtype,
    eval_chunks: int = 512,
    harvest_gold: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Runs a brief zero-noise deterministic evaluation across all arenas to measure true
    mean-policy skill, select best checkpoints, and harvest noise-free winning Gold chunks.
    """
    arena_types = [pool_names[i % len(pool_names)] for i in range(num_arenas)]
    rot_cursor = num_arenas
    obs = env.reset_arenas(list(range(num_arenas)), arena_types)
    steps = max(1, eval_chunks // max(1, num_arenas))
    ep_fin = 0
    ep_pass = 0
    rew_sum = 0.0
    rew_cnt = 0
    gold_added = 0
    model.eval()

    for _ in range(steps):
        lat_t, prop_t, vox_t, ent_t, _ = obs_list_to_tensors(obs, latents_map, device)
        aim_act, move_act, disc_act, ext_act, _, _, _ = sample_motor_actions(
            model, lat_t, prop_t, vox_t, ent_t, dtype, deterministic=True
        )
        aim_cpu = aim_act.cpu().tolist()
        move_cpu = move_act.cpu().tolist()
        disc_cpu = disc_act.cpu().tolist()
        actions_payload = [
            [
                [
                    round(aim_cpu[i][t][0], 2),
                    round(aim_cpu[i][t][1], 2),
                    round(move_cpu[i][t][0], 3),
                    round(move_cpu[i][t][1], 3),
                    disc_cpu[i][t][0],
                    disc_cpu[i][t][1],
                    disc_cpu[i][t][2],
                    disc_cpu[i][t][3],
                    disc_cpu[i][t][4],
                    disc_cpu[i][t][5],
                ]
                for t in range(CHUNK_SIZE)
            ]
            for i in range(num_arenas)
        ]
        next_obs = env.step_chunks(actions_payload, ticks=CHUNK_SIZE)
        reset_ids: List[int] = []
        reset_types: List[str] = []
        for i, o in enumerate(next_obs):
            rew_sum += float(o["reward"])
            rew_cnt += 1
            if o["done"]:
                ep_fin += 1
                atype = o["arena_type"]
                if o["passed"]:
                    ep_pass += 1
                    if harvest_gold:
                        gold_rec = {
                            "latent_h": latents_map[atype].cpu().tolist(),
                            "proprio24": obs[i]["proprio24"],
                            "voxels": obs[i]["voxels"],
                            "entities": obs[i]["entities"],
                            "aimTargets": aim_cpu[i],
                            "moveTargets": move_cpu[i],
                            "discreteTargets": disc_cpu[i],
                            "extendedTargets": ext_act[i].cpu().tolist(),
                            "toolName": o["tool_name"],
                            "chunkReturn": float(o["reward"]),
                            "episodePassed": True,
                            "stepSuccess": True,
                            "source": "fabric_lockstep_det_eval",
                        }
                        with open(MOTOR_GOLD_PATH, "a", encoding="utf-8") as gf:
                            gf.write(json.dumps(gold_rec, separators=(",", ":")) + "\n")
                        gold_added += 1
                reset_ids.append(i)
                reset_types.append(pool_names[rot_cursor % len(pool_names)])
                rot_cursor += 1
        obs = env.reset_arenas(reset_ids, reset_types) if reset_ids else next_obs

    # Reset all arenas cleanly before returning to stochastic training
    fresh_obs = env.reset_arenas(list(range(num_arenas)), [pool_names[i % len(pool_names)] for i in range(num_arenas)])
    stats = {
        "eval_pass_rate_pct": round((ep_pass / max(1, ep_fin)) * 100.0, 2),
        "eval_mean_reward": round(rew_sum / max(1, rew_cnt), 4),
        "eval_episodes_passed": ep_pass,
        "eval_episodes_finished": ep_fin,
        "eval_gold_harvested": gold_added,
    }
    return stats, fresh_obs


def train_lockstep_bulk(
    num_arenas: int = 16,
    total_chunks: int = 2048,
    rollout_chunks: int = 1024,
    ppo_epochs: int = 2,
    batch_size: int = 64,
    gold_ratio: float = 0.1,
    lr: float = 2e-5,
    port: int = 25600,
    max_minutes: Optional[float] = None,
    bench_only: bool = False,
    record_replays: Optional[str] = None,
    deterministic: bool = False,
    eval_every: int = 10,
) -> Dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Extract/load cached real SLM latents BEFORE loading ActionHead to preserve VRAM headroom
    latents_map = load_or_compute_motor_latents(device)

    # 2. Load 211.4M MinecraftActionHead
    model = MinecraftActionHead().to(device=device, dtype=dtype)
    model.aim_log_std.data = model.aim_log_std.data.to(device=device, dtype=torch.float32)
    model.move_log_std.data = model.move_log_std.data.to(device=device, dtype=torch.float32)
    ckpt_path = CHECKPOINT_DIR / "action_head_latest.pt"
    if ckpt_path.exists():
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=False)
        model.aim_log_std.data = model.aim_log_std.data.to(device=device, dtype=torch.float32).clamp(
            math.log(AIM_STD_MIN), math.log(AIM_STD_MAX)
        )
        model.move_log_std.data = model.move_log_std.data.to(device=device, dtype=torch.float32).clamp(
            math.log(MOVE_STD_MIN), math.log(MOVE_STD_MAX)
        )
        print(f"[Lockstep] Loaded ActionHead weights from {ckpt_path}")

    # Load Stratified Gold Bank anchor chunks once on GPU for PPO stability
    gold_pack = load_motor_chunks_with_returns(
        MOTOR_GOLD_PATH, max_samples=1200, device=device, balance_by_tool=True, is_gold_flag=1.0
    )
    gold_tensors = gold_pack[0] if gold_pack is not None else None
    print(f"[Lockstep] Loaded {gold_tensors[0].shape[0] if gold_tensors is not None else 0} Gold Bank anchor chunks.")

    # 3. Boot Fabric 1.20.4 Lockstep Server (scale JVM heap cleanly for >=12 arenas)
    heap_gb = 3 if num_arenas >= 12 else 2
    env = FabricLockstepEnv(port=port, heap_gb=heap_gb)

    def _sig_handler(signum, frame):
        print("\n[Lockstep] Interrupt received, shutting down cleanly...")
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    env.start()
    pool_names = [a for a, _, _ in DEFAULT_ARENA_POOL]
    arena_types = [pool_names[i % len(pool_names)] for i in range(num_arenas)]
    rot_cursor = num_arenas

    obs = env.init_arenas(arena_types)
    recorder = None
    if record_replays:
        from neural_lab.replay_recorder import ReplayRecorder
        recorder = ReplayRecorder(Path(record_replays), mode="gym", policy_mode="deterministic" if deterministic else "stochastic")
        for i, o in enumerate(obs):
            atype = o["arena_type"]
            snap = env.snapshot_world(i, radius=18, y_min=-6, y_max=14)
            recorder.start_episode(i, o, prompt=ARENA_PROMPTS.get(atype, atype), tool_name=o.get("tool_name", ARENA_TOOLS.get(atype, "engage_combat")), snapshot=snap)
    t_start = time.perf_counter()

    # Load cumulative chunk offset from lockstep_history.jsonl so curves are continuous across runs
    cumulative_chunks_offset = 0
    if LOCKSTEP_HISTORY_PATH.exists():
        try:
            with open(LOCKSTEP_HISTORY_PATH, "r", encoding="utf-8") as hf:
                last_line = ""
                for ln in hf:
                    if ln.strip():
                        last_line = ln.strip()
                if last_line:
                    cumulative_chunks_offset = int(json.loads(last_line).get("cumulative_chunks", 0))
        except Exception:
            cumulative_chunks_offset = 0

    chunks_collected = 0
    episodes_finished = 0
    episodes_passed = 0
    per_arena_stats: Dict[str, Dict[str, int]] = {a: {"passed": 0, "total": 0} for a in pool_names}
    gold_candidates_written = 0
    last_gold_aim_deg = 0.0
    last_onpol_aim_deg = 0.0
    last_clip_frac = 0.0
    last_val_loss = 0.0
    last_explained_var = 0.0
    last_eval_pass_pct: Optional[float] = None
    last_eval_mean_rew: Optional[float] = None
    best_eval_pass_pct = -1.0
    ppo_updates = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    try:
        while True:
            if max_minutes is not None:
                if (time.perf_counter() - t_start) / 60.0 >= max_minutes:
                    break
            elif chunks_collected >= total_chunks:
                break
            # Buffers for one batched PPO rollout cycle
            buf_lat, buf_prop, buf_vox, buf_ent = [], [], [], []
            buf_aim, buf_move, buf_disc, buf_ext = [], [], [], []
            buf_tool, buf_old_logp, buf_old_val, buf_rew, buf_done = [], [], [], [], []

            steps_this_rollout = max(1, rollout_chunks // num_arenas)
            rollout_t0 = time.perf_counter()
            model.eval()

            for _ in range(steps_this_rollout):
                lat_t, prop_t, vox_t, ent_t, tool_t = obs_list_to_tensors(obs, latents_map, device)
                aim_act, move_act, disc_act, ext_act, old_logp, old_val, _out = sample_motor_actions(
                    model, lat_t, prop_t, vox_t, ent_t, dtype, deterministic=deterministic
                )

                # Pack [N][8][10] action payload for Fabric Lockstep server
                aim_cpu = aim_act.cpu().tolist()
                move_cpu = move_act.cpu().tolist()
                disc_cpu = disc_act.cpu().tolist()
                actions_payload = [
                    [
                        [
                            round(aim_cpu[i][t][0], 2),
                            round(aim_cpu[i][t][1], 2),
                            round(move_cpu[i][t][0], 3),
                            round(move_cpu[i][t][1], 3),
                            disc_cpu[i][t][0],
                            disc_cpu[i][t][1],
                            disc_cpu[i][t][2],
                            disc_cpu[i][t][3],
                            disc_cpu[i][t][4],
                            disc_cpu[i][t][5],
                        ]
                        for t in range(CHUNK_SIZE)
                    ]
                    for i in range(num_arenas)
                ]

                next_obs = env.step_chunks(actions_payload, ticks=CHUNK_SIZE, record=(recorder is not None))
                rewards = torch.tensor([float(o["reward"]) for o in next_obs], dtype=torch.float32, device=device)
                dones = torch.tensor([1.0 if o["done"] else 0.0 for o in next_obs], dtype=torch.float32, device=device)

                if recorder is not None:
                    vals_cpu = old_val.detach().cpu().tolist()
                    gates_cpu = _out["tool_gate_prob"].detach().cpu().tolist()
                    top_tools_cpu = torch.argmax(_out["tool_logits"], dim=-1).detach().cpu().tolist()
                    for i, o in enumerate(next_obs):
                        t_idx = int(top_tools_cpu[i])
                        t_name = CANONICAL_MOTOR_TOOLS[t_idx] if 0 <= t_idx < len(CANONICAL_MOTOR_TOOLS) else "none"
                        recorder.record_step(
                            slot_id=i,
                            obs_after=o,
                            actions_chunk=actions_payload[i],
                            value_v=float(vals_cpu[i]),
                            tool_gate_prob=float(gates_cpu[i]),
                            top_tool=t_name,
                        )
                        dmg = float(o.get("damage_dealt", 0.0))
                        bp = int(o.get("blocks_placed", 0))
                        if dmg > 0.0:
                            recorder.log_thought(i, "system1", ARENA_PROMPTS.get(o["arena_type"], ""), f"Landed hit for {dmg:.1f} damage (V={float(vals_cpu[i]):+.2f}, tool={t_name}).")
                        if bp > 0:
                            recorder.log_thought(i, "system1", ARENA_PROMPTS.get(o["arena_type"], ""), f"Placed {bp} block(s) across gap (V={float(vals_cpu[i]):+.2f}).")
                        if o["done"]:
                            verdict = "Episode PASSED — goal achieved!" if o["passed"] else "Episode ended (timeout/defeat)."
                            recorder.log_thought(i, "system2", ARENA_PROMPTS.get(o["arena_type"], ""), verdict)
                            recorder.finish_episode(i)

                buf_lat.append(lat_t)
                buf_prop.append(prop_t)
                buf_vox.append(vox_t)
                buf_ent.append(ent_t)
                buf_aim.append(aim_act)
                buf_move.append(move_act)
                buf_disc.append(disc_act)
                buf_ext.append(ext_act)
                buf_tool.append(tool_t)
                buf_old_logp.append(torch.nan_to_num(old_logp, nan=0.0, posinf=0.0, neginf=-5.0))
                buf_old_val.append(torch.nan_to_num(old_val, nan=0.0, posinf=10.0, neginf=-10.0))
                buf_rew.append(rewards)
                buf_done.append(dones)

                # Track completed episodes & harvest passing gold chunks
                reset_ids: List[int] = []
                reset_types: List[str] = []
                for i, o in enumerate(next_obs):
                    if o["done"]:
                        episodes_finished += 1
                        atype = o["arena_type"]
                        per_arena_stats.setdefault(atype, {"passed": 0, "total": 0})
                        per_arena_stats[atype]["total"] += 1
                        if o["passed"]:
                            episodes_passed += 1
                            per_arena_stats[atype]["passed"] += 1
                            if not bench_only:
                                gold_rec = {
                                    "latent_h": latents_map[atype].cpu().tolist(),
                                    "proprio24": obs[i]["proprio24"],
                                    "voxels": obs[i]["voxels"],
                                    "entities": obs[i]["entities"],
                                    "aimTargets": aim_cpu[i],
                                    "moveTargets": move_cpu[i],
                                    "discreteTargets": disc_cpu[i],
                                    "extendedTargets": ext_act[i].cpu().tolist(),
                                    "toolName": o["tool_name"],
                                    "chunkReturn": float(o["reward"]),
                                    "episodePassed": True,
                                    "stepSuccess": True,
                                    "source": "fabric_lockstep_1_20_4",
                                }
                                with open(MOTOR_GOLD_PATH, "a", encoding="utf-8") as gf:
                                    gf.write(json.dumps(gold_rec, separators=(",", ":")) + "\n")
                                gold_candidates_written += 1
                        reset_ids.append(i)
                        next_type = pool_names[rot_cursor % len(pool_names)]
                        rot_cursor += 1
                        reset_types.append(next_type)

                obs = next_obs
                if reset_ids:
                    obs = env.reset_arenas(reset_ids, reset_types)
                    if recorder is not None:
                        for rid in reset_ids:
                            o_r = obs[rid]
                            atype = o_r["arena_type"]
                            snap = env.snapshot_world(rid, radius=18, y_min=-6, y_max=14)
                            recorder.start_episode(rid, o_r, prompt=ARENA_PROMPTS.get(atype, atype), tool_name=o_r.get("tool_name", ARENA_TOOLS.get(atype, "engage_combat")), snapshot=snap)

                chunks_collected += num_arenas

            rollout_dt = max(1e-4, time.perf_counter() - rollout_t0)
            rollout_cps = (steps_this_rollout * num_arenas) / rollout_dt
            rollout_tps = rollout_cps * CHUNK_SIZE

            ppo_stats = run_ppo_rollout_update(
                model=model,
                optimizer=optimizer,
                buf_lat=buf_lat,
                buf_prop=buf_prop,
                buf_vox=buf_vox,
                buf_ent=buf_ent,
                buf_aim=buf_aim,
                buf_move=buf_move,
                buf_disc=buf_disc,
                buf_ext=buf_ext,
                buf_tool=buf_tool,
                buf_old_logp=buf_old_logp,
                buf_old_val=buf_old_val,
                buf_rew=buf_rew,
                buf_done=buf_done,
                final_obs=obs,
                latents_map=latents_map,
                device=device,
                dtype=dtype,
                ppo_epochs=ppo_epochs,
                batch_size=batch_size,
                gold_tensors=gold_tensors,
                gold_ratio=gold_ratio,
                bench_only=bench_only,
            )
            mean_rew = ppo_stats["mean_rew"]
            last_explained_var = ppo_stats["explained_var"]
            if not bench_only:
                ppo_updates += 1
                last_gold_aim_deg = ppo_stats["gold_aim_err"]
                last_onpol_aim_deg = ppo_stats["onpol_aim_err"]
                last_clip_frac = ppo_stats["clip_frac"]
                last_val_loss = ppo_stats["val_loss"]

            aim_s, move_s = model.get_action_stds()
            elapsed_now = max(1e-4, time.perf_counter() - t_start)
            e2e_cps = chunks_collected / elapsed_now
            target_label = f"{max_minutes:.1f}m" if max_minutes is not None else f"{total_chunks} chunks"
            print(
                f"  [Lockstep {chunks_collected} ({target_label})] "
                f"Rollout: {rollout_cps:.1f} c/s ({rollout_tps:.0f} TPS) | E2E: {e2e_cps:.1f} c/s | "
                f"Eps: {episodes_passed}/{episodes_finished} passed | Rew: {mean_rew:+.4f} | "
                f"EV: {last_explained_var:+.3f} VLoss: {last_val_loss:.3f} | "
                f"GoldAimErr: {last_gold_aim_deg:.2f}° (std={float(aim_s[0].detach().item()):.2f}°/{float(aim_s[1].detach().item()):.2f}°) | "
                f"Clip: {last_clip_frac:.3f}"
            )
            if not bench_only:
                if eval_every > 0 and (ppo_updates % eval_every == 0) and recorder is None:
                    ev_stats, obs = run_deterministic_eval_probe(
                        env=env,
                        model=model,
                        latents_map=latents_map,
                        pool_names=pool_names,
                        num_arenas=num_arenas,
                        device=device,
                        dtype=dtype,
                        eval_chunks=512,
                        harvest_gold=True,
                    )
                    last_eval_pass_pct = ev_stats["eval_pass_rate_pct"]
                    last_eval_mean_rew = ev_stats["eval_mean_reward"]
                    gold_candidates_written += ev_stats["eval_gold_harvested"]
                    print(
                        f"    [Det-Eval @ {chunks_collected}] Zero-Noise Pass: "
                        f"{ev_stats['eval_episodes_passed']}/{ev_stats['eval_episodes_finished']} "
                        f"({last_eval_pass_pct:.2f}%) | Rew: {last_eval_mean_rew:+.4f} | "
                        f"Gold+: {ev_stats['eval_gold_harvested']}"
                    )
                    if last_eval_pass_pct > best_eval_pass_pct:
                        best_eval_pass_pct = last_eval_pass_pct
                        torch.save(model.state_dict(), CHECKPOINT_DIR / "action_head_best.pt")

                hist_rec = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "rollout": ppo_updates,
                    "cumulative_chunks": cumulative_chunks_offset + chunks_collected,
                    "session_chunks": chunks_collected,
                    "num_arenas": num_arenas,
                    "rollout_cps": round(rollout_cps, 2),
                    "rollout_tps": round(rollout_tps, 1),
                    "e2e_cps": round(e2e_cps, 2),
                    "episodes_finished": episodes_finished,
                    "episodes_passed": episodes_passed,
                    "pass_rate_pct": round((episodes_passed / max(1, episodes_finished)) * 100.0, 2),
                    "mean_chunk_reward": round(mean_rew, 4),
                    "value_loss": round(last_val_loss, 4),
                    "explained_var": round(last_explained_var, 4),
                    "gold_aim_error_deg": round(last_gold_aim_deg, 2),
                    "onpolicy_aim_error_deg": round(last_onpol_aim_deg, 2),
                    "aim_yaw_std_deg": round(float(aim_s[0].detach().item()), 2),
                    "aim_pitch_std_deg": round(float(aim_s[1].detach().item()), 2),
                    "move_std": round(float(move_s.mean().detach().item()), 3),
                    "clip_fraction": round(last_clip_frac, 4),
                    "per_arena_stats": {k: dict(v) for k, v in per_arena_stats.items()},
                }
                if last_eval_pass_pct is not None:
                    hist_rec["eval_pass_rate_pct"] = last_eval_pass_pct
                    hist_rec["eval_mean_reward"] = last_eval_mean_rew
                with open(LOCKSTEP_HISTORY_PATH, "a", encoding="utf-8") as hf:
                    hf.write(json.dumps(hist_rec, separators=(",", ":")) + "\n")
    finally:
        env.close()

    if recorder is not None:
        recorder.save_curated_playlist(max_per_category=4)

    total_time = max(1e-4, time.perf_counter() - t_start)
    if not bench_only:
        torch.save(model.state_dict(), ckpt_path)
        print(f"[Lockstep] Saved updated 211.4M ActionHead weights to {ckpt_path}")

    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    final_aim_std, final_move_std = model.get_action_stds()
    metrics = {
        "status": "success",
        "num_arenas": num_arenas,
        "total_chunks": chunks_collected,
        "total_ticks": chunks_collected * CHUNK_SIZE,
        "elapsed_seconds": round(total_time, 2),
        "chunks_per_second": round(chunks_collected / total_time, 2),
        "effective_tps": round((chunks_collected * CHUNK_SIZE) / total_time, 1),
        "episodes_finished": episodes_finished,
        "episodes_passed": episodes_passed,
        "gold_chunks_harvested": gold_candidates_written,
        "ppo_updates": ppo_updates,
        "gold_aim_error_deg": round(last_gold_aim_deg, 2),
        "onpolicy_aim_error_deg": round(last_onpol_aim_deg, 2),
        "clip_fraction": round(last_clip_frac, 4),
        "aim_yaw_std_deg": round(float(final_aim_std[0].item()), 2),
        "aim_pitch_std_deg": round(float(final_aim_std[1].item()), 2),
        "move_std": round(float(final_move_std.mean().item()), 3),
        "peak_vram_mb": round(peak_vram, 1),
        "per_arena_stats": per_arena_stats,
        "bench_only": bench_only,
    }
    with open(LOCKSTEP_METRICS_PATH, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)
    if not bench_only:
        try:
            from neural_lab.render_lockstep_curves import render_lockstep_curves
            render_lockstep_curves()
        except Exception as re:
            print(f"[Lockstep] Curve render notice: {re}")
        try:
            node_bin = ROOT_DIR / ".runtime" / "node" / "node.exe"
            graph_js = ROOT_DIR / "minebench" / "dist" / "minebench" / "generate_training_graphs.js"
            if node_bin.exists() and graph_js.exists():
                subprocess.run([str(node_bin), str(graph_js)], cwd=str(ROOT_DIR), timeout=10, check=False)
        except Exception as ge:
            print(f"[Lockstep] Dashboard refresh notice: {ge}")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroCraft Headless Fabric 1.20.4 Lockstep Bulk Motor PPO Trainer")
    parser.add_argument("--arenas", type=int, default=16, help="Parallel sharded arenas inside Fabric JVM")
    parser.add_argument("--total-chunks", type=int, default=2048, help="Total 8-tick motor chunks to collect (ignored if --minutes is set)")
    parser.add_argument("--minutes", type=float, default=None, help="Run for N minutes instead of fixed chunk count")
    parser.add_argument("--rollout-chunks", type=int, default=1024, help="Chunks per Clipped PPO update")
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO epochs per rollout")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--gold-ratio", type=float, default=0.1, help="Gold Bank anchor ratio relative to fresh rollout size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--port", type=int, default=25600, help="Localhost lockstep RPC port")
    parser.add_argument("--bench-only", action="store_true", help="Benchmark throughput without saving weights or history")
    parser.add_argument("--record-replays", type=str, default=None, help="Directory to export curated .json.gz replays (e.g. web_demo/replays)")
    parser.add_argument("--deterministic", action="store_true", help="Run zero-noise deterministic mean policy (for evaluation / clean showcase replays)")
    parser.add_argument("--eval-every", type=int, default=10, help="Run a 512-chunk zero-noise deterministic eval every N PPO updates (0 to disable)")
    args = parser.parse_args()
    train_lockstep_bulk(
        num_arenas=args.arenas,
        total_chunks=args.total_chunks,
        rollout_chunks=args.rollout_chunks,
        ppo_epochs=args.ppo_epochs,
        batch_size=args.batch_size,
        gold_ratio=args.gold_ratio,
        lr=args.lr,
        port=args.port,
        max_minutes=args.minutes,
        bench_only=args.bench_only,
        record_replays=args.record_replays,
        deterministic=args.deterministic,
        eval_every=args.eval_every,
    )
