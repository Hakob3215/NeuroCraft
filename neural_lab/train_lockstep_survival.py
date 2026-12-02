"""
NeuroCraft Headless Fabric 1.20.4 Lockstep Open-World Survival Trainer
======================================================================
Runs N parallel survival bots in real procedural vanilla Minecraft 1.20.4 terrain
with progress-based horizons (death / Dragon / stall guard), Vanilla Advancements,
first-time item & biome discovery rewards, hindsight gold harvesting, and optional
batched 4-bit System 2 SLM sub-goal + GUI tool co-evolution.

Usage:
  neural_lab\\.venv\\Scripts\\python.exe neural_lab\\train_lockstep_survival.py --bots 8 --minutes 5
"""

import argparse
import json
import math
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from neural_lab.action_head import (
    AIM_STD_MAX,
    AIM_STD_MIN,
    CANONICAL_MOTOR_TOOLS,
    CHUNK_SIZE,
    LATENT_DIM,
    MOVE_STD_MAX,
    MOVE_STD_MIN,
    MinecraftActionHead,
)
from neural_lab.train_action_head import load_motor_chunks_with_returns
from neural_lab.train_lockstep_motor import (
    CHECKPOINT_DIR,
    MINEBENCH_RESULTS_DIR,
    MOTOR_GOLD_PATH,
    RESULTS_DIR,
    TOOL_TO_IDX,
    FabricLockstepEnv,
    load_or_compute_prompt_latents,
    obs_list_to_tensors,
    run_ppo_rollout_update,
    sample_motor_actions,
)

SURVIVAL_SERVER_DIR = ROOT_DIR / "lockstep_sim" / "survival_server"
SURVIVAL_LATENTS_PATH = RESULTS_DIR / "cached_survival_latents.pt"
SURVIVAL_METRICS_PATH = RESULTS_DIR / "lockstep_survival_metrics.json"
SURVIVAL_HISTORY_PATH = RESULTS_DIR / "lockstep_survival_history.jsonl"
GRPO_DATASET_PATH = MINEBENCH_RESULTS_DIR / "grpo_verified_trajectories.jsonl"

SURVIVAL_MACRO_GOALS: List[str] = [
    "Gather wood, craft wooden and stone tools, mine iron ore, smelt iron ingots, and equip full iron armor.",
    "Gear up with iron/diamond tools and armor, build a Nether portal, and explore a Nether Fortress.",
    "Explore the world to find a Jungle, Ocean Monument, or Ancient City while surviving mobs and unlocking advancements.",
    "Advance through the tech tree to collect Ender Pearls and Blaze Rods, find a Stronghold, and defeat the Ender Dragon.",
    "Survive across biomes, hunt hostiles, mine ores underground, cook food, and unlock Vanilla Advancements.",
    "Obtain diamond tools and diamond armor by mining deep caves and surviving nightfall.",
    "Explore oceans and rare structures, craft a shield and weapons, and survive hostile encounters.",
    "Gather resources freely, craft workstations, smelt ores, explore new biomes, and progress without dying.",
]


def _log_to_planks_name(log_item: str) -> str:
    if log_item.startswith("stripped_"):
        log_item = log_item[len("stripped_"):]
    for suffix in ("_log", "_stem", "_wood"):
        if log_item.endswith(suffix):
            return log_item[:-len(suffix)] + "_planks"
    if log_item == "bamboo_block":
        return "bamboo_planks"
    return "oak_planks"


def _compute_survival_affordances(
    summary: Dict[str, Any],
    voxels: Optional[List[int]] = None,
    last_tool_res: str = "",
) -> Dict[str, Any]:
    """Computes grounded local workstation/resource presence and strictly craftable items (allowAutoPrereqs=false)."""
    inv = summary.get("inventory", {}) or {}
    log_plank_targets: List[str] = []
    for k, v in inv.items():
        if int(v) >= 1 and (k.endswith(("_log", "_stem", "_wood")) or k in ("bamboo_block", "stripped_bamboo_block")):
            p_name = _log_to_planks_name(k)
            if p_name not in log_plank_targets:
                log_plank_targets.append(p_name)
    logs = sum(int(v) for k, v in inv.items() if k.endswith(("_log", "_stem", "_wood")) or k in ("bamboo_block", "stripped_bamboo_block"))
    planks = sum(int(v) for k, v in inv.items() if k.endswith("_planks"))
    sticks = int(inv.get("stick", 0))
    cobble = int(inv.get("cobblestone", 0))
    iron_ingot = int(inv.get("iron_ingot", 0))
    raw_iron = int(inv.get("raw_iron", 0))
    coal = int(inv.get("coal", 0)) + int(inv.get("charcoal", 0))

    has_table = False
    has_furnace = False
    near_names: List[str] = []
    if voxels and len(voxels) == 3375:
        vset = set(voxels)
        if 7 in vset:
            near_names.append("wood_log")
        if 12 in vset:
            near_names.append("coal_ore")
        if 13 in vset:
            near_names.append("iron_ore")
        if 15 in vset:
            near_names.append("diamond_ore")
        # Workstations must be within LockstepBotActor.isNearbyBlock reach (dx,dz in [-4,4], dy in [-2,2])
        for dx in range(-4, 5):
            base_x = (dx + 7) * 225
            for dy in range(-2, 3):
                base_xy = base_x + (dy + 3) * 15
                for dz in range(-4, 5):
                    vid = voxels[base_xy + (dz + 7)]
                    if vid == 17:
                        has_table = True
                    elif vid == 18:
                        has_furnace = True
                if has_table and has_furnace:
                    break
            if has_table and has_furnace:
                break
        if has_table:
            near_names.append("crafting_table")
        if has_furnace:
            near_names.append("furnace")

    craftable: List[str] = list(log_plank_targets)
    if planks >= 2:
        craftable.append("stick")
    if planks >= 4:
        craftable.append("crafting_table")
    if has_table:
        if planks >= 3 and sticks >= 2:
            craftable.extend(["wooden_pickaxe", "wooden_axe"])
        if planks >= 2 and sticks >= 1:
            craftable.append("wooden_sword")
        if cobble >= 3 and sticks >= 2:
            craftable.extend(["stone_pickaxe", "stone_axe"])
        if cobble >= 2 and sticks >= 1:
            craftable.append("stone_sword")
        if cobble >= 8:
            craftable.append("furnace")
        if iron_ingot >= 3 and sticks >= 2:
            craftable.append("iron_pickaxe")
        if iron_ingot >= 1 and planks >= 6:
            craftable.append("shield")
    if coal >= 1 and sticks >= 1:
        craftable.append("torch")
    smeltable: List[str] = []
    if has_furnace and raw_iron >= 1 and (coal >= 1 or logs >= 1 or planks >= 1):
        smeltable.append("iron_ingot")

    need_place: List[str] = []
    if int(inv.get("crafting_table", 0)) >= 1 and not has_table:
        need_place.append("crafting_table")
    if int(inv.get("furnace", 0)) >= 1 and not has_furnace:
        need_place.append("furnace")

    return {
        "nearby": near_names,
        "craftable_now": craftable,
        "smeltable_now": smeltable,
        "need_place": need_place,
        "last_tool_res": last_tool_res,
    }


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    idx = text.find("{")
    decoder = json.JSONDecoder()
    while idx >= 0:
        try:
            obj, _end = decoder.raw_decode(text[idx:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        idx = text.find("{", idx + 1)
    return None


def _append_verified_slm_trajectory(
    messages: List[Dict[str, str]],
    tool_name: str,
    tool_args: Dict[str, Any],
    base_prompt: str,
    reward_val: float,
    step_idx: int,
    target_tag: str = "",
) -> None:
    """Logs verified Lockstep Survival toolCall successes in Savant QLoRA/GRPO format."""
    if tool_name not in ("craft_item", "smelt_item", "equip_armor_or_item", "gather_resource", "engage_combat", "eat_food"):
        return
    clean_asst = json.dumps(
        {
            "thought": f"Verified survival step executing {tool_name}.",
            "toolCall": {"name": tool_name, "arguments": tool_args},
            "goalCompleted": False,
        }
    )
    safe_tag = re.sub(r"[^a-z0-9_]+", "_", (target_tag or "step").lower()).strip("_")[:32]
    rec = {
        "provider": "lockstep_survival",
        "taskId": f"lockstep_surv_{tool_name}_{safe_tag}" if safe_tag else f"lockstep_surv_{tool_name}",
        "domain": "SURVIVAL",
        "basePrompt": base_prompt,
        "passed": True,
        "advantage": 1.0,
        "rawReward": round(float(max(1.0, reward_val)), 2),
        "step": int(step_idx % 20),
        "verifiedFinalStep": False,
        "messages": [
            messages[0],
            messages[1],
            {"role": "assistant", "content": clean_asst},
        ],
    }
    try:
        with open(GRPO_DATASET_PATH, "a", encoding="utf-8") as gf:
            gf.write(json.dumps(rec) + "\n")
    except Exception:
        pass


class LiveSurvivalSLM:
    """Optional BF16 Qwen2.5-Coder-1.5B director with dynamic CPU offload during PPO backprop."""

    def __init__(self, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        self.device = device
        model_id = os.environ.get("SLM_MODEL_ID", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
        adapter_dir = CHECKPOINT_DIR / "slm_minecraft_savant_latest"
        print(f"[Survival-SLM] Loading BF16 {model_id} for periodic survival planning...")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            device_map=device if device.startswith("cuda") else "cpu",
        )
        if adapter_dir.exists():
            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
            self.model = self.model.merge_and_unload()
        self.model.eval()

    def offload(self) -> None:
        if self.device.startswith("cuda"):
            self.model.to("cpu")
            torch.cuda.empty_cache()

    def reload(self) -> None:
        if self.device.startswith("cuda"):
            self.model.to(self.device)

    def _build_chat_messages(self, summary: Dict[str, Any]) -> List[Dict[str, str]]:
        inv = summary.get("inventory", {}) or {}
        inv_str = ", ".join(f"{v}x {k}" for k, v in inv.items()) or "empty"
        hotbar_str = ", ".join(summary.get("hotbar", []) or []) or "empty"
        pos = summary.get("pos", [0, 64, 0])
        aff = summary.get("_affordances", {})
        near_str = ", ".join(aff.get("nearby", [])) or "none"
        craft_str = ", ".join(aff.get("craftable_now", [])) or "none"
        smelt_str = ", ".join(aff.get("smeltable_now", [])) or "none"
        need_place_str = ", ".join(aff.get("need_place", [])) or "none"
        last_res = aff.get("last_tool_res", "") or "none"
        workstations = [n for n in (aff.get("nearby", []) or []) if n in ("crafting_table", "furnace")]
        ws_str = ", ".join(workstations) or "none"

        sys_prompt = (
            f"You are NeuroAgent, an autonomous Minecraft AI companion.\n"
            f"State: Pos({int(round(pos[0]))},{int(round(pos[1]))},{int(round(pos[2]))}) HP:{summary.get('hp', 20)}/20 Food:{summary.get('food', 20)}/20 Held:{summary.get('held_item', 'none')} Biome:{summary.get('biome', 'plains')}\n"
            f"Inventory: [{inv_str}] | Hotbar: [{hotbar_str}]\n"
            f"Workstations Nearby: [{ws_str}] | Immediately Craftable: [{craft_str}] | Smeltable: [{smelt_str}] | Need Place: [{need_place_str}]\n"
            f"Nearby Blocks: [{near_str}]\n"
            f"Recent Actions: [{last_res}]\n"
            f"Tools:\n"
            f"- craft_item(itemName, count)\n"
            f"- smelt_item(inputItem, count)\n"
            f"- equip_armor_or_item(itemName)\n"
            f"- gather_resource(blockType, count)\n"
            f"- explore_or_dig_for_ores(mode, steps)\n"
            f"- engage_combat(targetType, maxRange, count)\n"
            f"- eat_food(foodName)\n"
            f"- navigate_parkour_or_bridge(goalBlock, allowBridge)\n"
            f"Respond ONLY with valid JSON."
        )
        user_prompt = (
            f"Player \"Trainer\" says: \"{summary.get('macro_goal')}\"\n"
            f"Return ONLY a valid JSON object: {{\"thought\":\"...\", \"toolCall\":{{\"name\":\"...\", \"arguments\":{{}}}}}}"
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _build_chat_prompt(self, summary: Dict[str, Any]) -> str:
        return self.tok.apply_chat_template(
            self._build_chat_messages(summary), tokenize=False, add_generation_prompt=True
        )

    @torch.no_grad()
    def plan_bots_batch(
        self, summaries: List[Dict[str, Any]]
    ) -> List[Tuple[torch.Tensor, Optional[Tuple[str, str]], Dict[str, Any]]]:
        """Plans native CognitiveDecision toolCalls and 1,536-dim latent intents in one GPU batch."""
        if not summaries:
            return []
        self.tok.padding_side = "left"
        msg_lists = [self._build_chat_messages(s) for s in summaries]
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msg_lists]
        enc = self.tok(texts, padding=True, return_tensors="pt").to(self.model.device)
        prompt_width = enc["input_ids"].shape[1]
        gen = self.model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tok.pad_token_id,
            output_hidden_states=False,
        )
        replies = [
            self.tok.decode(gen[i, prompt_width:], skip_special_tokens=True)
            for i in range(len(summaries))
        ]
        # Extract last-token 1,536-dim latent via base transformer without allocating 151k-vocab logits
        full_texts = [t + r[:200] for t, r in zip(texts, replies)]
        out_enc = self.tok(full_texts, padding=True, return_tensors="pt").to(self.model.device)
        base_model = getattr(self.model, "model", None)
        if base_model is not None:
            h_out = base_model(**out_enc, use_cache=False)
            hs = h_out.last_hidden_state[:, -1, :].float()
        else:
            h_out = self.model(**out_enc, output_hidden_states=True, use_cache=False)
            hs = h_out.hidden_states[-1][:, -1, :].float()

        results: List[Tuple[torch.Tensor, Optional[Tuple[str, str]], Dict[str, Any]]] = []
        for i, reply in enumerate(replies):
            gui_call: Optional[Tuple[str, str]] = None
            tool_name = "gather_resource"
            tool_args: Dict[str, Any] = {}
            obj = _extract_first_json_object(reply)
            if obj is not None:
                tc = obj.get("toolCall")
                if isinstance(tc, dict):
                    tname = str(tc.get("name") or "").strip()
                    targs = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                    if tname:
                        tool_name = tname
                        tool_args = dict(targs)
                        if tname == "craft_item":
                            titem = str(targs.get("itemName") or targs.get("recipeName") or targs.get("item") or "").strip()
                            if titem:
                                gui_call = ("craft_item", titem)
                        elif tname == "smelt_item":
                            titem = str(targs.get("inputItem") or targs.get("itemName") or targs.get("oreType") or "").strip()
                            gui_call = ("smelt_item", titem)
                        elif tname in ("equip_armor_or_item", "equip_best"):
                            titem = str(targs.get("itemName") or targs.get("item") or "").strip()
                            gui_call = ("equip_armor_or_item", titem)
                else:
                    # Compatibility fallback if base model emits legacy gui_tool JSON
                    tname = str(obj.get("gui_tool", "none")).strip()
                    titem = str(obj.get("target_item", "")).strip()
                    if tname in ("craft_item", "smelt_item", "equip_best", "equip_armor_or_item"):
                        canon = "equip_armor_or_item" if tname == "equip_best" else tname
                        tool_name = canon
                        tool_args = {"itemName": titem} if titem else {}
                        gui_call = (canon, titem)
            thought_txt = ""
            if obj is not None:
                thought_txt = str(obj.get("thought") or obj.get("subgoal") or "").strip()
            if not thought_txt:
                thought_txt = reply.strip().replace("\n", " ")[:180]
            meta = {"messages": msg_lists[i], "tool_name": tool_name, "tool_args": tool_args, "thought": thought_txt}
            results.append((hs[i], gui_call, meta))
        return results

    @torch.no_grad()
    def plan_bot(self, summary: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[Tuple[str, str]]]:
        h, gui_call, _ = self.plan_bots_batch([summary])[0]
        return h, gui_call


def train_lockstep_survival(
    num_bots: int = 8,
    total_chunks: int = 4096,
    rollout_chunks: int = 1024,
    ppo_epochs: int = 2,
    batch_size: int = 64,
    gold_ratio: float = 0.30,
    lr: float = 2e-5,
    gamma: float = 0.99,
    kl_anchor_weight: float = 0.05,
    slm_interval: int = 64,
    stall_chunks: int = 4000,
    port: int = 25601,
    max_minutes: Optional[float] = None,
    live_slm: bool = False,
    bench_only: bool = False,
    record_replays: Optional[str] = None,
) -> Dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    goal_prompts = {g: g for g in SURVIVAL_MACRO_GOALS}
    latents_map = load_or_compute_prompt_latents(goal_prompts, SURVIVAL_LATENTS_PATH, device)

    live_planner = LiveSurvivalSLM(device) if live_slm else None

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
        print(f"[Survival] Loaded ActionHead weights from {ckpt_path}")

    gold_pack = load_motor_chunks_with_returns(
        MOTOR_GOLD_PATH, max_samples=1200, device=device, balance_by_tool=True, is_gold_flag=1.0
    )
    gold_tensors = gold_pack[0] if gold_pack is not None else None
    print(f"[Survival] Loaded {gold_tensors[0].shape[0] if gold_tensors is not None else 0} Gold Bank anchor chunks.")

    kl_anchor_model: Optional[MinecraftActionHead] = None
    best_ckpt_path = CHECKPOINT_DIR / "action_head_best.pt"
    if kl_anchor_weight > 0.0 and best_ckpt_path.exists():
        try:
            kl_anchor_model = MinecraftActionHead().to(device="cpu", dtype=dtype)
            kl_anchor_model.load_state_dict(torch.load(best_ckpt_path, map_location="cpu", weights_only=True), strict=False)
            kl_anchor_model.eval()
            for p in kl_anchor_model.parameters():
                p.requires_grad_(False)
            print(f"[Survival] Loaded CPU-parked KL anchor from {best_ckpt_path} (weight={kl_anchor_weight:.3f})")
        except Exception as e:
            print(f"[Survival] Warning loading KL anchor ({e}); continuing without KL anchor.")
            kl_anchor_model = None

    heap_gb = 4 if num_bots >= 8 else 3
    env = FabricLockstepEnv(port=port, heap_gb=heap_gb, startup_timeout_s=180.0, server_dir=SURVIVAL_SERVER_DIR)

    def _sig_handler(signum, frame):
        print("\n[Survival] Interrupt received, shutting down cleanly...")
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    env.start()
    bot_goals = [SURVIVAL_MACRO_GOALS[i % len(SURVIVAL_MACRO_GOALS)] for i in range(num_bots)]
    per_bot_latents = [latents_map[g] for g in bot_goals]
    obs = env.init_survival(num_bots=num_bots, macro_goals=bot_goals, stall_chunks=stall_chunks)
    recorder = None
    if record_replays:
        from neural_lab.replay_recorder import ReplayRecorder
        recorder = ReplayRecorder(Path(record_replays), mode="survival", max_chunks_per_episode=90)
        for i, o in enumerate(obs):
            snap = env.snapshot_world(i, radius=24, y_min=-8, y_max=20)
            recorder.start_episode(i, o, prompt=bot_goals[i], tool_name="gather_resource", snapshot=snap)
    t_start = time.perf_counter()

    chunks_collected = 0
    episodes_finished = 0
    episodes_passed = 0
    ppo_updates = 0
    goal_cursor = num_bots

    advancements_unlocked = 0
    blocks_mined_total = 0
    kills_total = 0
    gold_harvested = 0
    gui_ops_succeeded = 0
    unique_items_ever: set[str] = set()
    unique_biomes_ever: set[str] = set()
    last_val_loss = 0.0
    last_ev = 0.0
    last_clip = 0.0
    last_gold_err = 0.0
    last_onpol_err = 0.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    last_tool_results: List[str] = [""] * num_bots
    last_plan_meta: List[Optional[Dict[str, Any]]] = [None] * num_bots
    last_slm_step = -999
    need_slm_refresh = False

    try:
        while True:
            if max_minutes is not None:
                if (time.perf_counter() - t_start) / 60.0 >= max_minutes:
                    break
            elif chunks_collected >= total_chunks:
                break

            buf_lat, buf_prop, buf_vox, buf_ent = [], [], [], []
            buf_aim, buf_move, buf_disc, buf_ext = [], [], [], []
            buf_tool, buf_gate, buf_old_logp, buf_old_val, buf_rew, buf_done = [], [], [], [], [], []

            steps_this_rollout = max(1, rollout_chunks // num_bots)
            rollout_t0 = time.perf_counter()
            model.eval()

            for step_i in range(steps_this_rollout):
                # Grounded batched System 2 refresh BEFORE sampling actions so fresh latents/GUI gear apply immediately
                global_step = chunks_collected // max(1, num_bots)
                periodic_due = (step_i % max(1, slm_interval)) == 0
                event_due = need_slm_refresh and ((global_step - last_slm_step) >= 16)
                gui_fired_mask = torch.full((num_bots,), -1.0, dtype=torch.float32, device=device)
                active_plan_tools = [obs[bi].get("tool_name", "gather_resource") for bi in range(num_bots)]
                if live_planner is not None and (periodic_due or event_due):
                    summaries: List[Dict[str, Any]] = []
                    for bi, o in enumerate(obs):
                        s_copy = dict(o.get("survival", {}) or {})
                        s_copy["_affordances"] = _compute_survival_affordances(
                            s_copy, voxels=o.get("voxels"), last_tool_res=last_tool_results[bi]
                        )
                        summaries.append(s_copy)
                    plans = live_planner.plan_bots_batch(summaries)
                    last_slm_step = global_step
                    need_slm_refresh = False
                    for bi, (h_new, gui_call, meta) in enumerate(plans):
                        per_bot_latents[bi] = h_new.to(device)
                        last_plan_meta[bi] = meta
                        active_plan_tools[bi] = meta.get("tool_name", "gather_resource")
                        res = ""
                        if gui_call is not None:
                            res = env.tool_survival(bi, gui_call[0], gui_call[1])
                            last_tool_results[bi] = res
                            if res.startswith(("CRAFTED:", "SMELTED:", "EQUIPPED")):
                                gui_ops_succeeded += 1
                                gui_fired_mask[bi] = 1.0
                                if not bench_only:
                                    _append_verified_slm_trajectory(
                                        meta["messages"],
                                        gui_call[0],
                                        meta.get("tool_args", {"itemName": gui_call[1]}),
                                        bot_goals[bi],
                                        reward_val=25.0 if res.startswith(("CRAFTED:", "SMELTED:")) else 15.0,
                                        step_idx=gui_ops_succeeded,
                                        target_tag=gui_call[1] or "gear",
                                    )
                        if recorder is not None:
                            recorder.log_thought(
                                slot_id=bi,
                                source="system2",
                                subgoal=bot_goals[bi],
                                thought=meta.get("thought") or f"Selected {meta.get('tool_name')}",
                                tool_call={"name": meta.get("tool_name", "gather_resource"), "arguments": meta.get("tool_args", {})},
                                result=res,
                            )

                lat_t, prop_t, vox_t, ent_t, tool_t = obs_list_to_tensors(
                    obs, latents_map, device, per_slot_latents=per_bot_latents
                )
                for bi, pt_name in enumerate(active_plan_tools):
                    if pt_name in TOOL_TO_IDX:
                        tool_t[bi] = TOOL_TO_IDX[pt_name]
                aim_act, move_act, disc_act, ext_act, old_logp, old_val, _out = sample_motor_actions(
                    model, lat_t, prop_t, vox_t, ent_t, dtype
                )
                # Allow System 1's tool_gate_head to signal neural replanning for whichever bot predicts a GUI op
                if live_planner is not None:
                    gui_tool_indices = {
                        TOOL_TO_IDX.get("craft_item"),
                        TOOL_TO_IDX.get("smelt_item"),
                        TOOL_TO_IDX.get("equip_armor_or_item"),
                    }
                    gate_probs = _out["tool_gate_prob"]
                    top_indices = torch.argmax(_out["tool_logits"], dim=-1)
                    for bi in range(num_bots):
                        if float(gate_probs[bi].item()) >= 0.65 and int(top_indices[bi].item()) in gui_tool_indices:
                            need_slm_refresh = True
                            break

                # Pack [N][8][12] payload including dig_block and drop_item
                aim_cpu = aim_act.cpu().tolist()
                move_cpu = move_act.cpu().tolist()
                disc_cpu = disc_act.cpu().tolist()
                ext_cpu = ext_act.cpu().tolist()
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
                            ext_cpu[i][t][0],
                            ext_cpu[i][t][1],
                        ]
                        for t in range(CHUNK_SIZE)
                    ]
                    for i in range(num_bots)
                ]

                next_obs = env.step_survival(actions_payload, ticks=CHUNK_SIZE, record=(recorder is not None))
                rewards = torch.tensor([float(o["reward"]) for o in next_obs], dtype=torch.float32, device=device)
                dones = torch.tensor([1.0 if o["done"] else 0.0 for o in next_obs], dtype=torch.float32, device=device)

                if recorder is not None:
                    vals_cpu = old_val.detach().cpu().tolist()
                    gates_cpu = _out["tool_gate_prob"].detach().cpu().tolist()
                    top_tools_cpu = torch.argmax(_out["tool_logits"], dim=-1).detach().cpu().tolist()
                    for i, o in enumerate(next_obs):
                        t_idx = int(top_tools_cpu[i])
                        t_name = CANONICAL_MOTOR_TOOLS[t_idx] if 0 <= t_idx < len(CANONICAL_MOTOR_TOOLS) else "none"
                        pm = last_plan_meta[i]
                        recorder.record_step(
                            slot_id=i,
                            obs_after=o,
                            actions_chunk=actions_payload[i],
                            value_v=float(vals_cpu[i]),
                            tool_gate_prob=float(gates_cpu[i]),
                            top_tool=t_name,
                            thought=(pm.get("thought", "") if pm else ""),
                            slm_tool_call=({"name": pm.get("tool_name", ""), "arguments": pm.get("tool_args", {})} if pm else None),
                        )
                        if int(o.get("blocks_mined", 0)) > 0:
                            recorder.log_thought(i, "system1", bot_goals[i], f"Mined {int(o['blocks_mined'])} block(s) (V={float(vals_cpu[i]):+.2f}).")
                        if not o["done"] and recorder.needs_world_snapshot(i, o.get("bot_pos", [0.0, 0.0, 0.0]), dist_thresh=12.0):
                            snap = env.snapshot_world(i, radius=24, y_min=-8, y_max=20)
                            recorder.merge_world_snapshot(i, snap)
                        if o["done"]:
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
                buf_gate.append(gui_fired_mask)
                buf_old_logp.append(torch.nan_to_num(old_logp, nan=0.0, posinf=0.0, neginf=-5.0))
                buf_old_val.append(torch.nan_to_num(old_val, nan=0.0, posinf=10.0, neginf=-10.0))
                buf_rew.append(rewards)
                buf_done.append(dones)

                reset_ids: List[int] = []
                reset_goals: List[str] = []
                for i, o in enumerate(next_obs):
                    surv = o.get("survival", {})
                    blocks_mined_total += int(o.get("blocks_mined", 0))
                    biome = str(surv.get("biome", ""))
                    if biome:
                        unique_biomes_ever.add(biome)
                    for item_name in surv.get("inventory", {}).keys():
                        unique_items_ever.add(item_name)

                    disc = str(surv.get("last_discovery", ""))
                    if int(o.get("blocks_placed", 0)) > 0:
                        need_slm_refresh = True
                    if disc.startswith("advancement:"):
                        advancements_unlocked += 1
                        need_slm_refresh = True
                        if last_plan_meta[i] is not None and float(o["reward"]) > 0.2:
                            _append_verified_slm_trajectory(
                                last_plan_meta[i]["messages"],
                                last_plan_meta[i].get("tool_name", "gather_resource"),
                                last_plan_meta[i].get("tool_args", {}),
                                bot_goals[i],
                                reward_val=float(o["reward"]) * 10.0,
                                step_idx=advancements_unlocked,
                                target_tag=disc,
                            )
                    if disc.startswith("item:"):
                        need_slm_refresh = True
                    if disc and float(o["reward"]) > 0.2:
                        # Hindsight-relabeled Gold Bank harvest from genuine survival discovery
                        gold_rec = {
                            "latent_h": per_bot_latents[i].detach().cpu().tolist(),
                            "proprio24": obs[i]["proprio24"],
                            "voxels": obs[i]["voxels"],
                            "entities": obs[i]["entities"],
                            "aimTargets": aim_cpu[i],
                            "moveTargets": move_cpu[i],
                            "discreteTargets": disc_cpu[i],
                            "extendedTargets": ext_cpu[i],
                            "toolName": o.get("tool_name", "gather_resource"),
                            "chunkReturn": float(o["reward"]),
                            "episodePassed": True,
                            "stepSuccess": True,
                            "hindsightGoal": disc,
                            "source": "fabric_lockstep_survival_1_20_4",
                        }
                        with open(MOTOR_GOLD_PATH, "a", encoding="utf-8") as gf:
                            gf.write(json.dumps(gold_rec, separators=(",", ":")) + "\n")
                        gold_harvested += 1

                    if o["done"]:
                        episodes_finished += 1
                        if o["passed"]:
                            episodes_passed += 1
                        next_goal = SURVIVAL_MACRO_GOALS[goal_cursor % len(SURVIVAL_MACRO_GOALS)]
                        goal_cursor += 1
                        bot_goals[i] = next_goal
                        per_bot_latents[i] = latents_map[next_goal]
                        last_tool_results[i] = ""
                        last_plan_meta[i] = None
                        reset_ids.append(i)
                        reset_goals.append(next_goal)

                obs = next_obs
                if reset_ids:
                    obs = env.reset_survival(reset_ids, reset_goals)
                    if recorder is not None:
                        for rid in reset_ids:
                            snap = env.snapshot_world(rid, radius=24, y_min=-8, y_max=20)
                            recorder.start_episode(rid, obs[rid], prompt=bot_goals[rid], tool_name="gather_resource", snapshot=snap)

                chunks_collected += num_bots

            rollout_dt = max(1e-4, time.perf_counter() - rollout_t0)
            rollout_cps = (steps_this_rollout * num_bots) / rollout_dt
            rollout_tps = rollout_cps * CHUNK_SIZE

            if not bench_only:
                if live_planner is not None:
                    live_planner.offload()
                if kl_anchor_model is not None and device.startswith("cuda"):
                    kl_anchor_model.to(device=device, dtype=dtype)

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
                    bench_only=False,
                    per_slot_latents=per_bot_latents,
                    gamma=gamma,
                    adv_std_floor=0.10,
                    kl_anchor_model=kl_anchor_model,
                    kl_anchor_weight=kl_anchor_weight,
                    buf_gate=buf_gate,
                )
                if kl_anchor_model is not None and device.startswith("cuda"):
                    kl_anchor_model.to("cpu")
                    torch.cuda.empty_cache()
                if live_planner is not None:
                    live_planner.reload()
                ppo_updates += 1
                mean_rew = ppo_stats["mean_rew"]
                last_ev = ppo_stats["explained_var"]
                last_clip = ppo_stats["clip_frac"]
                last_val_loss = ppo_stats["val_loss"]
                last_gold_err = ppo_stats["gold_aim_err"]
                last_onpol_err = ppo_stats["onpol_aim_err"]
            else:
                mean_rew = float(torch.stack(buf_rew).mean().item()) if buf_rew else 0.0

            aim_s, move_s = model.get_action_stds()
            elapsed_now = max(1e-4, time.perf_counter() - t_start)
            e2e_cps = chunks_collected / elapsed_now
            max_chunks_alive = max((int(o.get("survival", {}).get("chunks_elapsed", 0)) for o in obs), default=0)
            print(
                f"  [Survival {chunks_collected}] Rollout: {rollout_cps:.1f} c/s ({rollout_tps:.0f} TPS) | E2E: {e2e_cps:.1f} c/s | "
                f"Rew: {mean_rew:+.4f} EV: {last_ev:+.3f} Clip: {last_clip:.3f} | "
                f"Items: {len(unique_items_ever)} Biomes: {len(unique_biomes_ever)} Advs: {advancements_unlocked} Mined: {blocks_mined_total} MaxAge: {max_chunks_alive}"
            )
            hist_rec = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "rollout": ppo_updates,
                "session_chunks": chunks_collected,
                "num_bots": num_bots,
                "rollout_cps": round(rollout_cps, 2),
                "rollout_tps": round(rollout_tps, 1),
                "e2e_cps": round(e2e_cps, 2),
                "episodes_finished": episodes_finished,
                "episodes_passed": episodes_passed,
                "mean_chunk_reward": round(mean_rew, 4),
                "explained_var": round(last_ev, 4),
                "value_loss": round(last_val_loss, 4),
                "clip_fraction": round(last_clip, 4),
                "unique_items_discovered": len(unique_items_ever),
                "unique_biomes_visited": len(unique_biomes_ever),
                "advancements_unlocked": advancements_unlocked,
                "blocks_mined": blocks_mined_total,
                "gold_harvested": gold_harvested,
                "aim_yaw_std_deg": round(float(aim_s[0].detach().item()), 2),
                "move_std": round(float(move_s.mean().detach().item()), 3),
            }
            with open(SURVIVAL_HISTORY_PATH, "a", encoding="utf-8") as hf:
                hf.write(json.dumps(hist_rec, separators=(",", ":")) + "\n")
    finally:
        env.close()

    if recorder is not None:
        recorder.flush_active_as_completed()
        recorder.save_curated_playlist(max_per_category=3)

    total_time = max(1e-4, time.perf_counter() - t_start)
    if not bench_only:
        torch.save(model.state_dict(), ckpt_path)
        print(f"[Survival] Saved updated 211.4M ActionHead weights to {ckpt_path}")

    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    metrics = {
        "status": "success",
        "num_bots": num_bots,
        "total_chunks": chunks_collected,
        "total_ticks": chunks_collected * CHUNK_SIZE,
        "elapsed_seconds": round(total_time, 2),
        "chunks_per_second": round(chunks_collected / total_time, 2),
        "effective_tps": round((chunks_collected * CHUNK_SIZE) / total_time, 1),
        "episodes_finished": episodes_finished,
        "episodes_passed": episodes_passed,
        "ppo_updates": ppo_updates,
        "explained_var": round(last_ev, 4),
        "clip_fraction": round(last_clip, 4),
        "gold_aim_error_deg": round(last_gold_err, 2),
        "onpolicy_aim_error_deg": round(last_onpol_err, 2),
        "unique_items_discovered": sorted(unique_items_ever),
        "unique_items_count": len(unique_items_ever),
        "unique_biomes_visited": sorted(unique_biomes_ever),
        "unique_biomes_count": len(unique_biomes_ever),
        "advancements_unlocked": advancements_unlocked,
        "blocks_mined": blocks_mined_total,
        "gold_harvested": gold_harvested,
        "gui_ops_succeeded": gui_ops_succeeded,
        "peak_vram_mb": round(peak_vram, 1),
        "live_slm": live_slm,
    }
    with open(SURVIVAL_METRICS_PATH, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroCraft Headless Fabric 1.20.4 Lockstep Open-World Survival Trainer")
    parser.add_argument("--bots", type=int, default=8, help="Parallel open-world survival bots")
    parser.add_argument("--total-chunks", type=int, default=4096, help="Total chunks (ignored if --minutes set)")
    parser.add_argument("--minutes", type=float, default=None, help="Run for N minutes")
    parser.add_argument("--rollout-chunks", type=int, default=1024, help="Chunks per PPO update")
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO epochs per rollout")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--gold-ratio", type=float, default=0.30, help="Gold Bank anchor ratio")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="GAE discount factor for survival horizon")
    parser.add_argument("--kl-anchor-weight", type=float, default=0.05, help="Policy KL anchor weight toward action_head_best.pt")
    parser.add_argument("--slm-interval", type=int, default=64, help="Chunks between batched System 2 SLM queries (with --live-slm)")
    parser.add_argument("--stall-chunks", type=int, default=4000, help="Stall guard horizon in chunks")
    parser.add_argument("--port", type=int, default=25601, help="Lockstep survival RPC port")
    parser.add_argument("--live-slm", action="store_true", help="Enable periodic batched BF16 System 2 SLM planning & GUI tool execution")
    parser.add_argument("--bench-only", action="store_true", help="Run evaluation/recording without PPO updates or overwriting weights")
    parser.add_argument("--record-replays", type=str, default=None, help="Directory to export curated .json.gz replays (e.g. web_demo/replays)")
    args = parser.parse_args()
    train_lockstep_survival(
        num_bots=args.bots,
        total_chunks=args.total_chunks,
        rollout_chunks=args.rollout_chunks,
        ppo_epochs=args.ppo_epochs,
        batch_size=args.batch_size,
        gold_ratio=args.gold_ratio,
        lr=args.lr,
        gamma=args.gamma,
        kl_anchor_weight=args.kl_anchor_weight,
        slm_interval=args.slm_interval,
        stall_chunks=args.stall_chunks,
        port=args.port,
        max_minutes=args.minutes,
        live_slm=args.live_slm,
        bench_only=args.bench_only,
        record_replays=args.record_replays,
    )
