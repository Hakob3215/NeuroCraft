"""
NeuroCraft v3 Headless Fabric 1.20.4 Lockstep Open-World Survival Trainer
=========================================================================
Trains the unified ~9.72M `RecurrentMotorPolicy` inside persistent Overworld
seeds (`lockstep_sim/survival_server/`) at 1-tick closed-loop resolution using:
  - Stationary frozen `goal_spec` conditioning compiled from macro goals +
    live inventory/environment affordances (zero drifting `latent_h` caches).
  - Canonical MC 1.20.4 recipe validation via `mc_recipes_1_20_4.json`
    (`mc_vocab.load_recipes_by_output()`).
  - Optional frozen Brain 3 (`Qwen/Qwen2.5-3B-Instruct` 4-bit NF4, automatic
    1.5B BF16 fallback) batched strategic GUI/sub-goal planning (`--live-slm`).
  - Truncated BPTT PPO (`seq_len=16`, GRU resets on episode `done`, optional KL
    anchor toward `motor_policy_best.pt`, Gold Bank trajectory anchoring).
"""

import argparse
import gc
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.mc_vocab import (
    SKILL_TO_IDX,
    load_recipes_by_output,
    map_block_name_to_id,
    resolve_target_ids,
)
from neural_lab.motor_policy import RecurrentMotorPolicy
from neural_lab.train_lockstep_motor import (
    CHECKPOINT_DIR,
    MINEBENCH_RESULTS_DIR,
    MOTOR_GOLD_PATH,
    RESULTS_DIR,
    FabricLockstepEnv,
    Replay8TickPacker,
    _pack_replay_obs,
    load_gold_sequences,
    obs_list_to_tensors,
    refresh_training_dashboard,
    run_bptt_ppo_update,
    save_gold_sequences,
)

SURVIVAL_SERVER_DIR = ROOT_DIR / "lockstep_sim" / "survival_server"
SURVIVAL_HISTORY_PATH = RESULTS_DIR / "lockstep_survival_history.jsonl"
SURVIVAL_METRICS_PATH = RESULTS_DIR / "lockstep_survival_summary.json"
BRAIN3_MODEL_ID = os.environ.get("BRAIN3_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
BRAIN3_FALLBACK_ID = os.environ.get("BRAIN3_FALLBACK_MODEL_ID", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
GUI_TOOL_NAMES = {"craft_item", "smelt_item", "equip_armor_or_item"}

SURVIVAL_MACRO_GOALS: List[str] = [
    "Survive Overworld from scratch: gather oak_log and craft oak_planks, sticks, crafting_table, and wooden_pickaxe.",
    "Mine stone for cobblestone, craft stone_pickaxe and furnace, smelt raw_iron into iron_ingot, and equip iron gear.",
    "Explore caves and surface biome to mine coal_ore and iron_ore, hunt passive animals for food, and cook beef.",
    "Defeat nearby hostile zombies, skeletons, spiders, and creepers with sword and shield to survive the night.",
    "Descend deep to Y<=15, mine diamonds safely near water and lava, craft diamond_pickaxe and iron armor.",
]

RECIPES_BY_OUT = load_recipes_by_output()


def _infer_frozen_survival_goal(macro_goal: str, obs: Dict[str, Any]) -> Dict[str, Any]:
    """Compiles Brain 2 stationary GoalSpec from survival inventory + nearby environment."""
    surv = obs.get("survival") or {}
    inv = surv.get("inventory") or {}
    ents = obs.get("entities") or []
    g_lower = macro_goal.lower()

    # Priority 1: immediate close hostile combat threat
    if ents and float(ents[0][3]) * 48.0 < 8.0:
        return {
            "skill_type": "combat",
            "target_name": "zombie",
            "target_rel_pos": [ents[0][0], ents[0][1], ents[0][2], ents[0][3], 1.0],
        }

    # Tech progression target selection based on current inventory & macro goal
    has_wood = sum(v for k, v in inv.items() if "log" in k or "planks" in k) > 0
    has_stone_pick = inv.get("stone_pickaxe", 0) > 0 or inv.get("iron_pickaxe", 0) > 0
    if "diamond" in g_lower and has_stone_pick:
        target = "diamond_ore"
    elif "iron" in g_lower and has_stone_pick:
        target = "iron_ore"
    elif not has_wood:
        target = "oak_log"
    elif inv.get("wooden_pickaxe", 0) > 0 and not has_stone_pick:
        target = "stone"
    elif "hostile" in g_lower or "defeat" in g_lower:
        return {
            "skill_type": "combat",
            "target_name": "zombie",
            "target_rel_pos": [0.0, 0.0, 0.25, 0.15, 0.5],
        }
    else:
        target = "oak_log"

    tid, tbid = resolve_target_ids(target)
    return {
        "skill_type": "mine",
        "target_name": target,
        "target_id": tid,
        "target_block_id": tbid if tbid > 0 else map_block_name_to_id(target),
        "target_rel_pos": obs.get("goal_spec", {}).get("target_rel_pos", [0.0, 0.0, 0.1, 0.1, 0.5]),
    }


def _compute_survival_affordances(surv: Dict[str, Any], last_tool_res: str = "") -> Dict[str, Any]:
    inv = surv.get("inventory", {}) or {}
    craftable: List[str] = []
    # Validate craftability strictly against canonical mc_recipes_1_20_4.json (allowAutoPrereqs=False)
    for item_name in ("oak_planks", "stick", "crafting_table", "wooden_pickaxe", "stone_pickaxe", "furnace", "iron_sword", "iron_chestplate", "shield"):
        recs = RECIPES_BY_OUT.get(item_name, [])
        for r in recs:
            raw_ing = r.get("ingredients") or []
            if isinstance(raw_ing, dict):
                ing_pairs = list(raw_ing.items())
            elif isinstance(raw_ing, list):
                ing_pairs = [
                    (str(entry.get("item", "")), int(entry.get("count", 1)))
                    for entry in raw_ing
                    if isinstance(entry, dict) and entry.get("item")
                ]
            else:
                ing_pairs = []
            if ing_pairs and all(
                sum(v for k, v in inv.items() if k == req or (req == "oak_planks" and k.endswith("_planks"))) >= cnt
                for req, cnt in ing_pairs
            ):
                craftable.append(item_name)
                break
    smeltable = ["raw_iron"] if (inv.get("raw_iron", 0) >= 1 and (inv.get("coal", 0) >= 1 or any("planks" in k for k in inv))) else []
    return {
        "craftable_now": craftable[:8],
        "smeltable_now": smeltable,
        "last_tool_res": last_tool_res,
    }


class LiveBrain3SurvivalPlanner:
    """Optional frozen Stage-1 Brain 3 planner invoked sparingly for survival GUI/sub-goal routing."""

    def __init__(self, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.model_id = BRAIN3_MODEL_ID
        self.model = None
        self.tokenizer = None
        self._load()

    def _load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.device.startswith("cuda"):
            try:
                from transformers import BitsAndBytesConfig

                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                self.tokenizer = AutoTokenizer.from_pretrained(BRAIN3_MODEL_ID)
                self.model = AutoModelForCausalLM.from_pretrained(
                    BRAIN3_MODEL_ID,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                ).eval()
                return
            except Exception as err:
                print(f"[Survival Brain 3] 4-bit NF4 load failed ({err}), falling back to {BRAIN3_FALLBACK_ID} BF16.")

        self.model_id = BRAIN3_FALLBACK_ID
        self.tokenizer = AutoTokenizer.from_pretrained(BRAIN3_FALLBACK_ID)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            BRAIN3_FALLBACK_ID,
            dtype=dtype,
            device_map={"": 0} if self.device.startswith("cuda") else None,
            low_cpu_mem_usage=True,
        ).eval()

    def offload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def reload(self) -> None:
        if self.model is None:
            self._load()

    def plan_bots_batch(
        self, summaries: List[Dict[str, Any]]
    ) -> List[Tuple[Optional[Tuple[str, str]], Dict[str, Any]]]:
        """Queries frozen Brain 3 cleanly for combinatorial GUI decisions (`craft_item`/`smelt_item`/`equip`)."""
        results: List[Tuple[Optional[Tuple[str, str]], Dict[str, Any]]] = []
        if self.model is None or self.tokenizer is None:
            return [(None, {"thought": "", "tool_name": "gather_resource", "tool_args": {}}) for _ in summaries]

        for s in summaries:
            aff = s.get("_affordances", {})
            if not aff.get("craftable_now") and not aff.get("smeltable_now"):
                results.append((None, {"thought": "Gather nearby resources", "tool_name": "gather_resource", "tool_args": {}}))
                continue

            sys_p = (
                "You are Brain 3 of NeuroCraft. Choose ONLY ONE valid JSON action for current craftable/smeltable gear. "
                'Tools: craft_item(itemName), smelt_item(itemName), equip_armor_or_item(itemName), gather_resource(blockType). '
                'Respond JSON: {"thought":"...","toolCall":{"name":"...","arguments":{"itemName":"..."}}}'
            )
            usr_p = json.dumps({"inv": s.get("inventory", {}), "craftable": aff.get("craftable_now"), "smeltable": aff.get("smeltable_now")})
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
            txt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = self.tokenizer([txt], return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out = self.model.generate(**inp, max_new_tokens=96, do_sample=False, no_repeat_ngram_size=8)
            gen = self.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gui_call: Optional[Tuple[str, str]] = None
            meta = {"thought": gen[:120], "tool_name": "gather_resource", "tool_args": {}}
            try:
                j0, j1 = gen.find("{"), gen.rfind("}")
                if j0 >= 0 and j1 > j0:
                    parsed = json.loads(gen[j0 : j1 + 1])
                    tc = parsed.get("toolCall") or {}
                    tname = str(tc.get("name", ""))
                    targs = tc.get("arguments") or {}
                    iname = str(targs.get("itemName", targs.get("blockType", "")))
                    meta = {"thought": str(parsed.get("thought", "")), "tool_name": tname, "tool_args": targs}
                    if tname in GUI_TOOL_NAMES and iname:
                        gui_call = (tname, iname)
            except Exception:
                pass
            results.append((gui_call, meta))
        return results


def train_lockstep_survival(
    num_bots: int = 8,
    total_steps: int = 8192,
    rollout_steps: int = 512,
    seq_len: int = 16,
    ppo_epochs: int = 2,
    minibatch_envs: int = 4,
    lr: float = 2e-4,
    kl_anchor_coef: float = 0.05,
    slm_interval: int = 128,
    stall_chunks: int = 4000,
    port: int = 25601,
    max_minutes: Optional[float] = None,
    live_slm: bool = False,
    bench_only: bool = False,
    record_replays: Optional[str] = None,
) -> Dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    live_planner = LiveBrain3SurvivalPlanner(device) if live_slm else None

    model = RecurrentMotorPolicy().to(device=device, dtype=torch.float32)
    for cand in (CHECKPOINT_DIR / "motor_policy_latest.pt", CHECKPOINT_DIR / "motor_policy_bc.pt"):
        if cand.exists():
            raw = torch.load(cand, map_location="cpu", weights_only=False)
            sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
            model.load_state_dict(sd, strict=True)
            print(f"[Survival v3] Loaded RecurrentMotorPolicy from {cand.name}")
            break

    kl_anchor_model: Optional[RecurrentMotorPolicy] = None
    best_ckpt = CHECKPOINT_DIR / "motor_policy_best.pt"
    if kl_anchor_coef > 0.0 and best_ckpt.exists():
        raw = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
        kl_anchor_model = RecurrentMotorPolicy().to("cpu", dtype=torch.float32)
        kl_anchor_model.load_state_dict(sd, strict=True)
        for p in kl_anchor_model.parameters():
            p.requires_grad_(False)

    gold_seqs = load_gold_sequences(MOTOR_GOLD_PATH)
    heap_gb = 4 if num_bots >= 8 else 3
    env = FabricLockstepEnv(port=port, heap_gb=heap_gb, startup_timeout_s=180.0, server_dir=SURVIVAL_SERVER_DIR)

    def _sig(signum, frame):
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    env.start()
    bot_goals = [SURVIVAL_MACRO_GOALS[i % len(SURVIVAL_MACRO_GOALS)] for i in range(num_bots)]
    obs = env.init_survival(num_bots=num_bots, macro_goals=bot_goals, stall_chunks=stall_chunks)

    recorder = None
    packer = None
    if record_replays:
        from neural_lab.replay_recorder import ReplayRecorder

        recorder = ReplayRecorder(Path(record_replays), mode="survival", max_chunks_per_episode=90)
        for i, o in enumerate(obs):
            snap = env.snapshot_world(i, radius=24, y_min=-8, y_max=20)
            recorder.start_episode(i, _pack_replay_obs(o), prompt=bot_goals[i], tool_name="gather_resource", snapshot=snap)
        packer = Replay8TickPacker(recorder, num_bots)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hidden = model.init_hidden(num_bots, device=device)

    steps_per_rollout = max(1, rollout_steps // num_bots)
    total_env_steps = 0
    episodes_finished = 0
    episodes_passed = 0
    ppo_updates = 0
    goal_cursor = num_bots
    advancements_unlocked = 0
    blocks_mined_total = 0
    gui_ops_succeeded = 0
    unique_items_ever: set[str] = set()
    unique_biomes_ever: set[str] = set()
    last_tool_results = [""] * num_bots
    t_start = time.perf_counter()
    last_stats: Dict[str, float] = {"mean_rew": 0.0, "explained_var": 0.0, "val_loss": 0.0, "clip_frac": 0.0}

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
            roll_t0 = time.perf_counter()
            model.eval()

            for step_i in range(steps_per_rollout):
                if live_planner is not None and (step_i % max(1, slm_interval)) == 0:
                    summaries = []
                    for bi, o in enumerate(obs):
                        s_copy = dict(o.get("survival") or {})
                        s_copy["_affordances"] = _compute_survival_affordances(s_copy, last_tool_results[bi])
                        summaries.append(s_copy)
                    plans = live_planner.plan_bots_batch(summaries)
                    for bi, (gui_call, meta) in enumerate(plans):
                        if gui_call is not None:
                            res = env.tool_survival(bi, gui_call[0], gui_call[1])
                            last_tool_results[bi] = res
                            if res.startswith(("CRAFTED:", "SMELTED:", "EQUIPPED")):
                                gui_ops_succeeded += 1
                        if recorder is not None:
                            recorder.log_thought(
                                bi, "system2", bot_goals[bi], meta.get("thought", ""), {"name": meta.get("tool_name", "gather_resource"), "arguments": meta.get("tool_args", {})}
                            )

                frozen_goals = [_infer_frozen_survival_goal(bot_goals[bi], obs[bi]) for bi in range(num_bots)]
                tens = obs_list_to_tensors(obs, device=device, override_goals=frozen_goals)
                buf_hinit.append(hidden.detach().cpu())
                step_out, next_hidden = model.step(**tens, hidden=hidden, deterministic=False)

                actions_1tick = [
                    model.step_dict_to_action_tuple(model.decode_action_dict(step_out, i))
                    for i in range(num_bots)
                ]
                next_obs = env.step_survival(actions_1tick, ticks=1, record=(recorder is not None))

                if packer is not None:
                    packer.push_tick(
                        next_obs,
                        actions_1tick,
                        step_out["value"].detach().cpu().tolist(),
                        bot_goals,
                        ["gather_resource"] * num_bots,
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

                reset_ids: List[int] = []
                reset_goals: List[str] = []
                for i, o in enumerate(next_obs):
                    surv = o.get("survival") or {}
                    blocks_mined_total += int(o.get("blocks_mined", 0))
                    if surv.get("biome"):
                        unique_biomes_ever.add(str(surv["biome"]))
                    for k in (surv.get("inventory") or {}).keys():
                        unique_items_ever.add(str(k))
                    if str(surv.get("last_discovery", "")).startswith("advancement:"):
                        advancements_unlocked += 1
                    if o.get("done", False):
                        episodes_finished += 1
                        if o.get("passed", False):
                            episodes_passed += 1
                        next_hidden[:, i, :] = 0.0
                        ng = SURVIVAL_MACRO_GOALS[goal_cursor % len(SURVIVAL_MACRO_GOALS)]
                        goal_cursor += 1
                        bot_goals[i] = ng
                        last_tool_results[i] = ""
                        reset_ids.append(i)
                        reset_goals.append(ng)

                hidden = next_hidden
                obs = next_obs
                if reset_ids:
                    obs = env.reset_survival(reset_ids, reset_goals)
                    if recorder is not None:
                        for rid in reset_ids:
                            if packer is not None:
                                packer.clear_slot(rid)
                            snap = env.snapshot_world(rid, radius=24, y_min=-8, y_max=20)
                            recorder.start_episode(rid, _pack_replay_obs(obs[rid]), prompt=bot_goals[rid], tool_name="gather_resource", snapshot=snap)

                total_env_steps += num_bots

            roll_tps = (steps_per_rollout * num_bots) / max(1e-4, time.perf_counter() - roll_t0)
            if not bench_only:
                if live_planner is not None:
                    live_planner.offload()
                T_roll = len(buf_rew)
                feas_target = torch.full((T_roll, num_bots), -1.0, dtype=torch.float32)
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
                override_end = [_infer_frozen_survival_goal(bot_goals[bi], obs[bi]) for bi in range(num_bots)]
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
                    kl_anchor_model=kl_anchor_model,
                    kl_anchor_coef=kl_anchor_coef,
                    override_goals=override_end,
                )
                if live_planner is not None:
                    live_planner.reload()
                ppo_updates += 1

            print(
                f"  [Survival v3 | {total_env_steps}/{total_steps}] {roll_tps:.0f} TPS | "
                f"Rew={last_stats['mean_rew']:+.4f} EV={last_stats['explained_var']:+.3f} "
                f"Items={len(unique_items_ever)} Biomes={len(unique_biomes_ever)} Advs={advancements_unlocked} Mined={blocks_mined_total}"
            )
            if not bench_only:
                with open(SURVIVAL_HISTORY_PATH, "a", encoding="utf-8") as hf:
                    hf.write(
                        json.dumps(
                            {
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "ppo_update": ppo_updates,
                                "total_steps": total_env_steps,
                                "tps": round(roll_tps, 1),
                                "unique_items": len(unique_items_ever),
                                "unique_biomes": len(unique_biomes_ever),
                                "advancements": advancements_unlocked,
                                "blocks_mined": blocks_mined_total,
                                **{k: round(float(v), 4) for k, v in last_stats.items()},
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
    finally:
        env.close()

    if recorder is not None:
        recorder.flush_active_as_completed()
        recorder.save_curated_playlist(max_per_category=3)

    if not bench_only:
        torch.save({"model_state_dict": model.state_dict(), "total_steps": total_env_steps}, CHECKPOINT_DIR / "motor_policy_latest.pt")
        print(f"[Survival v3] Saved latest checkpoint to {CHECKPOINT_DIR / 'motor_policy_latest.pt'}")

    elapsed = max(1e-4, time.perf_counter() - t_start)
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    metrics = {
        "status": "success",
        "version": "v3",
        "num_bots": num_bots,
        "total_ticks": total_env_steps,
        "elapsed_seconds": round(elapsed, 2),
        "effective_tps": round(total_env_steps / elapsed, 1),
        "episodes_finished": episodes_finished,
        "episodes_passed": episodes_passed,
        "ppo_updates": ppo_updates,
        "unique_items_count": len(unique_items_ever),
        "unique_biomes_count": len(unique_biomes_ever),
        "advancements_unlocked": advancements_unlocked,
        "blocks_mined": blocks_mined_total,
        "gui_ops_succeeded": gui_ops_succeeded,
        "peak_vram_mb": round(peak_vram, 1),
        "live_slm": live_slm,
    }
    if not bench_only:
        with open(SURVIVAL_METRICS_PATH, "w", encoding="utf-8") as mf:
            json.dump(metrics, mf, indent=2)
        refresh_training_dashboard()
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroCraft v3 Lockstep Survival Trainer")
    parser.add_argument("--bots", type=int, default=8)
    parser.add_argument("--total-steps", "--total-chunks", dest="total_steps", type=int, default=8192)
    parser.add_argument("--rollout-steps", "--rollout-chunks", dest="rollout_steps", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-envs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--kl-anchor-coef", type=float, default=0.05)
    parser.add_argument("--slm-interval", type=int, default=128)
    parser.add_argument("--stall-chunks", type=int, default=4000)
    parser.add_argument("--minutes", type=float, default=None)
    parser.add_argument("--port", type=int, default=25601)
    parser.add_argument("--live-slm", "--live-brain3", dest="live_slm", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--record-replays", type=str, default=None)
    args = parser.parse_args()

    train_lockstep_survival(
        num_bots=args.bots,
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        seq_len=args.seq_len,
        ppo_epochs=args.ppo_epochs,
        minibatch_envs=args.minibatch_envs,
        lr=args.lr,
        kl_anchor_coef=args.kl_anchor_coef,
        slm_interval=args.slm_interval,
        stall_chunks=args.stall_chunks,
        port=args.port,
        max_minutes=args.minutes,
        live_slm=args.live_slm,
        bench_only=args.bench_only,
        record_replays=args.record_replays,
    )
