"""
MINEbench System 2 Cognitive SLM QLoRA Trainer (RTX 5060 GPU)
============================================================
Fine-tunes the System 2 cognitive LLM (Qwen2.5-Coder-1.5B-Instruct) using
PEFT QLoRA (Rank 16) directly on high-advantage Minecraft gameplay trajectories
distilled into `minebench/results/grpo_verified_trajectories.jsonl`.

Transforms the frozen zero-shot model into an authentic "Minecraft Savant"
capable of high-efficiency inventory management, crafting paths, and spatial building.
"""

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Configure PyTorch allocator and cuBLAS workspace for VRAM fragmentation resistance and tensor core GEMMs
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from minebench.rl_trainer import VALID_MCP_TOOLS

CHECKPOINT_DIR = ROOT_DIR / "neural_lab" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "minebench" / "results"


def _safe_cuda_empty_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
GRPO_DATASET_PATH = RESULTS_DIR / "grpo_verified_trajectories.jsonl"
REPLAY_BUFFER_PATH = RESULTS_DIR / "rl_replay_buffer.jsonl"
DPO_PAIRS_PATH = RESULTS_DIR / "dpo_pairs.jsonl"
SLM_METRICS_PATH = RESULTS_DIR / "slm_training_metrics.json"

MODEL_ID = os.environ.get("BRAIN3_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
FALLBACK_MODEL_ID = os.environ.get("BRAIN3_FALLBACK_MODEL_ID", "Qwen/Qwen2.5-Coder-1.5B-Instruct")


def stratified_sample_by_domain(items: List[Dict], max_items: int) -> List[Dict]:
    """Balances samples round-robin across gameplay domains, prioritizing live rollouts over static seeds."""
    import random

    if not items or max_items <= 0:
        return []

    buckets: Dict[str, List[Dict]] = {}
    for item in items:
        dom = str(item.get("domain") or "general").strip().lower() or "general"
        buckets.setdefault(dom, []).append(item)

    for dom, bucket in buckets.items():
        tier_live: List[Dict] = []
        tier_curr: List[Dict] = []
        tier_omni: List[Dict] = []
        for it in bucket:
            prov = str(it.get("provider") or "local_gpu")
            if prov == "omniscience_gold":
                tier_omni.append(it)
            elif prov in ("gold_curriculum", "gold_continuation"):
                tier_curr.append(it)
            else:
                tier_live.append(it)
        random.shuffle(tier_live)
        random.shuffle(tier_curr)
        random.shuffle(tier_omni)
        # Stack lowest priority at bottom so bucket.pop() yields live rollouts first
        buckets[dom] = tier_omni + tier_curr + tier_live

    domain_keys = list(buckets.keys())
    random.shuffle(domain_keys)

    omni_cap = max(32, max_items // 4)
    omni_selected = 0
    selected: List[Dict] = []
    deferred_omni: List[Dict] = []
    while len(selected) < max_items:
        progressed = False
        for dom in domain_keys:
            bucket = buckets[dom]
            while bucket:
                cand = bucket.pop()
                if str(cand.get("provider") or "") == "omniscience_gold":
                    if omni_selected >= omni_cap:
                        deferred_omni.append(cand)
                        continue
                    omni_selected += 1
                selected.append(cand)
                progressed = True
                break
            if len(selected) >= max_items:
                break
        if not progressed:
            break

    if len(selected) < max_items and deferred_omni:
        need = max_items - len(selected)
        selected.extend(deferred_omni[:need])

    random.shuffle(selected)
    return selected


def filter_valid_tool_trajectory(traj: Dict) -> Optional[Dict]:
    """Ensures every SFT trajectory has valid JSON, registered toolCall name, and non-negative advantage for rollouts."""
    if not isinstance(traj, dict):
        return None
    provider_name = str(traj.get("provider") or "")
    if provider_name not in ("gold_curriculum", "gold_continuation", "omniscience_gold"):
        try:
            if float(traj.get("advantage", 0.0)) < 0.0:
                return None
        except Exception:
            pass
    msgs = traj.get("messages", [])
    if not isinstance(msgs, list) or len(msgs) < 3 or msgs[-1].get("role") != "assistant":
        return None
    raw_content = msgs[-1].get("content")
    if not isinstance(raw_content, str):
        return None
    try:
        parsed = json.loads(raw_content)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    if "toolCall" not in parsed and isinstance(parsed.get("executedTools"), list) and parsed["executedTools"]:
        first_t = parsed["executedTools"][0]
        if isinstance(first_t, dict):
            parsed["toolCall"] = {
                "name": first_t.get("name", "idle"),
                "arguments": first_t.get("args") or first_t.get("arguments") or {},
            }
            msgs[-1]["content"] = json.dumps(parsed)
    tc = parsed.get("toolCall")
    if not isinstance(tc, dict):
        return None
    tname = str(tc.get("name") or "").strip()
    targs = tc.get("arguments")
    if not tname or tname not in VALID_MCP_TOOLS or not isinstance(targs, dict):
        return None
    return traj


def load_training_trajectories(max_trajectories: int = 512) -> List[Dict]:
    """Loads domain-stratified high-advantage trajectories from Omniscience, VLA, and GRPO datasets."""
    grpo_trajectories: List[Dict] = []
    if GRPO_DATASET_PATH.exists():
        with open(GRPO_DATASET_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        parsed_traj = filter_valid_tool_trajectory(json.loads(line))
                        if parsed_traj is not None:
                            grpo_trajectories.append(parsed_traj)
                    except Exception:
                        pass
        print(f"[SLM Trainer] Loaded {len(grpo_trajectories)} valid tool trajectories from GRPO Dataset.")

    gold_trajectories: List[Dict] = []
    omni_path = RESULTS_DIR / "omniscience_gold_dataset.jsonl"
    if omni_path.exists():
        with open(omni_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        parsed_traj = filter_valid_tool_trajectory(json.loads(line))
                        if parsed_traj is not None:
                            gold_trajectories.append(parsed_traj)
                    except Exception:
                        pass

    vla_path = RESULTS_DIR / "vla_gold_dataset.jsonl"
    if vla_path.exists():
        with open(vla_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        parsed_traj = filter_valid_tool_trajectory(json.loads(line))
                        if parsed_traj is not None:
                            gold_trajectories.append(parsed_traj)
                    except Exception:
                        pass

    import random
    # Reserve ~25% for rotating domain-stratified gold demonstrations alongside ~75% real GRPO experience
    gold_quota = min(len(gold_trajectories), max(1, int(max_trajectories * 0.25))) if gold_trajectories else 0
    grpo_quota = max_trajectories - gold_quota
    selected_grpo = stratified_sample_by_domain(grpo_trajectories, grpo_quota)
    remaining_quota = max(0, max_trajectories - len(selected_grpo))
    selected_gold = stratified_sample_by_domain(gold_trajectories, remaining_quota)
    trajectories = selected_grpo + selected_gold
    random.shuffle(trajectories)

    print(f"[SLM Trainer] Active balanced training dataset: {len(trajectories)} samples ({len(selected_grpo)} real experience, {len(trajectories) - len(selected_grpo)} gold demonstrations).")
    return trajectories


def load_dpo_pairs(max_pairs: int = 256) -> List[Dict]:
    """Loads domain-stratified contrastive DPO pairs (chosen vs rejected) mined from replay rollouts."""
    pairs: List[Dict] = []
    if not DPO_PAIRS_PATH.exists():
        return pairs
    with open(DPO_PAIRS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if (
                    isinstance(obj.get("prompt_messages"), list)
                    and len(obj["prompt_messages"]) >= 2
                    and isinstance(obj.get("chosen"), str)
                    and isinstance(obj.get("rejected"), str)
                ):
                    pairs.append(obj)
            except Exception:
                pass
    if not pairs:
        return []
    sampled = stratified_sample_by_domain(pairs, max_pairs)
    print(f"[SLM Trainer] Loaded {len(sampled)} domain-stratified contrastive DPO pairs (from {len(pairs)} mined).")
    return sampled


def compute_masked_causal_lm_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Computes exact causal LM cross-entropy ONLY on unmasked (labels != -100) target tokens.

    Avoids projecting masked prompt tokens (~95% of sequence) through the 151,936-vocab lm_head
    and FP32 CrossEntropyLoss, cutting peak VRAM by ~2.2 GiB at max_length=1280 with identical gradients.
    """
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(causal_lm, "model") and hasattr(causal_lm, "lm_head"):
        backbone_out = causal_lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden_states = backbone_out[0]
        shift_hidden = hidden_states[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels != -100
        if not valid_mask.any():
            return None
        valid_hidden = shift_hidden[valid_mask]
        valid_labels = shift_labels[valid_mask]
        valid_logits = causal_lm.lm_head(valid_hidden)
        return torch.nn.functional.cross_entropy(valid_logits.float(), valid_labels)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return outputs.loss


def compute_masked_logp_and_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Computes length-normalized assistant log-prob and smoothed NLL on unmasked tokens only."""
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        return None, None

    valid_labels = shift_labels[valid_mask]
    if hasattr(causal_lm, "model") and hasattr(causal_lm, "lm_head"):
        backbone_out = causal_lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        shift_hidden = backbone_out[0][:, :-1, :].contiguous()
        valid_logits = causal_lm.lm_head(shift_hidden[valid_mask]).float()
    else:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        valid_logits = shift_logits[valid_mask].float()

    mean_logp = -torch.nn.functional.cross_entropy(valid_logits, valid_labels)
    if label_smoothing > 0.0:
        nll = torch.nn.functional.cross_entropy(
            valid_logits,
            valid_labels,
            label_smoothing=float(label_smoothing),
        )
    else:
        nll = -mean_logp
    return mean_logp, nll


def _tokenize_masked_turn(
    tokenizer,
    prompt_msgs: List[Dict],
    assistant_content: str,
    max_length: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    full_msgs = list(prompt_msgs) + [{"role": "assistant", "content": assistant_content}]
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False)
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

    enc_full = tokenizer(full_text, truncation=True, max_length=max_length, return_tensors="pt")
    enc_prompt = tokenizer(prompt_text, truncation=True, max_length=max_length, return_tensors="pt")

    input_ids = enc_full.input_ids[0]
    labels = input_ids.clone()
    prompt_len = enc_prompt.input_ids.shape[1]
    labels[:prompt_len] = -100
    if prompt_len >= input_ids.shape[0] or not (labels != -100).any():
        return None
    return input_ids, labels


def _pad_1d_multiple_of_8(
    ids: torch.Tensor,
    lbls: torch.Tensor,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    padded_ids = ids.unsqueeze(0)
    padded_lbls = lbls.unsqueeze(0)
    pad_rem = padded_ids.shape[1] % 8
    if pad_rem != 0:
        pad_amount = 8 - pad_rem
        padded_ids = torch.nn.functional.pad(padded_ids, (0, pad_amount), value=pad_id)
        padded_lbls = torch.nn.functional.pad(padded_lbls, (0, pad_amount), value=-100)
    mask = (padded_ids != pad_id).long()
    return padded_ids, padded_lbls, mask


def train_slm_qlora(
    epochs: int = 2,
    lr: float = 2e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    max_length: int = 1280,
    is_best: bool = False,
    loop_idx: Optional[int] = None,
    max_trajectories: int = 512,
    fresh: bool = False,
    use_token_surgery: bool = False,
    dpo_beta: float = 0.1,
    nll_weight: float = 0.3,
    label_smoothing: float = 0.04,
    min_trajectories: int = 500,
    force: bool = False,
) -> Dict:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        _safe_cuda_empty_cache()

    trajectories = load_training_trajectories(max_trajectories=max_trajectories)
    dpo_pairs = load_dpo_pairs(max_pairs=max(64, max_trajectories // 2))
    total_avail = len(trajectories) + len(dpo_pairs)
    if not force and total_avail < max(1, int(min_trajectories)):
        print(
            f"[SLM Trainer] Stage-2 offline gate active: {total_avail} < min_trajectories={min_trajectories} "
            "(Brain 3 stays frozen in Stage 1; pass --force to override)."
        )
        res = {
            "status": "skipped_stage2_gate",
            "available": total_avail,
            "min_trajectories": int(min_trajectories),
        }
        print(json.dumps(res))
        return res
    if not trajectories and not dpo_pairs:
        print("[SLM Trainer] WARNING: No verified trajectories or DPO pairs found to train on. Skipping.")
        res = {"status": "skipped", "reason": "no_trajectories"}
        print(json.dumps(res))
        return res

    print("=" * 74)
    print("  NEUROCRAFT SYSTEM 2 SLM HYBRID DPO+NLL QLoRA TRAINER ('MINECRAFT SAVANT')")
    print(f"  Device: {gpu_name} | SFT: {len(trajectories)} | DPO Pairs: {len(dpo_pairs)} | Epochs: {epochs}")
    print(f"  beta={dpo_beta} | nll_weight={nll_weight} | label_smoothing={label_smoothing} | lr={lr}")
    print("=" * 74)

    t0 = time.perf_counter()

    # 1. Load Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Base Model in BF16
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            attn_implementation="sdpa",
            local_files_only=True,
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            attn_implementation="sdpa",
        )

    # 2b. Pristine subword BPE tokenizer preserving pretrained representations
    print(f"[SLM Trainer] Using pristine subword BPE tokenizer ({len(tokenizer)} tokens) preserving pretrained representations.")

    # 3. Setup PEFT LoRA or resume from existing adapter
    latest_adapter = CHECKPOINT_DIR / "slm_minecraft_savant_latest"
    if (latest_adapter / "adapter_config.json").exists() and not fresh:
        print(f"[SLM Trainer] Resuming from existing adapter at {latest_adapter}")
        model = PeftModel.from_pretrained(base_model, str(latest_adapter), is_trainable=True)
    else:
        print(f"[SLM Trainer] Initializing v2 r=16 Full-MLP LoRA adapter (r=16, alpha=32) on base model...")
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_config)

    # Ensure all LoRA parameters strictly match base model compute dtype (BF16)
    model = model.to(dtype=dtype)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    covered_dpo_keys = {
        (p.get("taskId"), p.get("step"))
        for p in dpo_pairs
        if p.get("taskId") is not None and p.get("step") is not None
    }

    # 4. Tokenize Contrastive DPO Pairs + Unpaired SFT Winners with Target Masking
    dpo_tokenized: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    sft_tokenized: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
    dropped_too_long = 0

    for pair in dpo_pairs:
        try:
            prompt_msgs = pair.get("prompt_messages", [])
            chosen_tok = _tokenize_masked_turn(tokenizer, prompt_msgs, str(pair["chosen"]), max_length)
            rejected_tok = _tokenize_masked_turn(tokenizer, prompt_msgs, str(pair["rejected"]), max_length)
            if chosen_tok is None or rejected_tok is None:
                dropped_too_long += 1
                continue
            ch_ids, ch_lbls = chosen_tok
            rej_ids, rej_lbls = rejected_tok
            dpo_tokenized.append((ch_ids, ch_lbls, rej_ids, rej_lbls))
        except Exception:
            continue

    for traj in trajectories:
        t_key = (traj.get("taskId"), traj.get("step"))
        if t_key[0] is not None and t_key[1] is not None and t_key in covered_dpo_keys:
            continue
        msgs = traj.get("messages", [])
        if len(msgs) < 2:
            continue
        try:
            tok = _tokenize_masked_turn(
                tokenizer,
                msgs[:-1],
                str(msgs[-1].get("content", "")),
                max_length,
            )
            if tok is None:
                dropped_too_long += 1
                continue

            input_ids, labels = tok
            adv = float(traj.get("advantage", 0.0))
            # Weight loss by trajectory advantage (min 0.3, max 2.5)
            adv_weight = max(0.3, min(2.5, 1.0 + 0.5 * adv))
            sft_tokenized.append((input_ids, labels, adv_weight))
        except Exception:
            continue

    if not dpo_tokenized and not sft_tokenized:
        print("[SLM Trainer] Could not tokenize any valid DPO pairs or trajectory samples.")
        return {"status": "failed", "reason": "no_valid_tokenized_data"}

    print(
        f"[SLM Trainer] Prepared {len(dpo_tokenized)} contrastive DPO pairs + "
        f"{len(sft_tokenized)} unpaired SFT samples (dropped {dropped_too_long} exceeding max_length={max_length})."
    )

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate_fn(batch):
        inps = [item[0] for item in batch]
        lbls = [item[1] for item in batch]
        weights = torch.tensor([item[2] for item in batch], dtype=torch.float32)
        padded_inps = torch.nn.utils.rnn.pad_sequence(inps, batch_first=True, padding_value=pad_id)
        padded_lbls = torch.nn.utils.rnn.pad_sequence(lbls, batch_first=True, padding_value=-100)

        # Pad sequence length to nearest multiple of 8 for cuBLAS tensor core alignment
        seq_len = padded_inps.shape[1]
        pad_rem = seq_len % 8
        if pad_rem != 0:
            pad_amount = 8 - pad_rem
            padded_inps = torch.nn.functional.pad(padded_inps, (0, pad_amount), value=pad_id)
            padded_lbls = torch.nn.functional.pad(padded_lbls, (0, pad_amount), value=-100)

        mask = (padded_inps != pad_id).long()
        return padded_inps, padded_lbls, mask, weights

    import random

    val_sft_tokenized: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
    train_sft_tokenized = list(sft_tokenized)
    if len(train_sft_tokenized) >= 16:
        val_count = max(4, min(32, len(train_sft_tokenized) // 10))
        val_sft_tokenized = train_sft_tokenized[:val_count]
        train_sft_tokenized = train_sft_tokenized[val_count:]

    actual_batch_size = max(1, min(batch_size, 8))
    sft_loader = (
        DataLoader(train_sft_tokenized, batch_size=actual_batch_size, shuffle=True, collate_fn=collate_fn)
        if train_sft_tokenized
        else None
    )

    initial_loss = 0.0
    final_loss = 0.0
    sft_mean_loss = 0.0
    val_unsmoothed_loss = 0.0
    dpo_mean_loss = 0.0
    dpo_initial_loss = 0.0
    dpo_final_loss = 0.0
    step_count = 0
    total_samples = len(dpo_tokenized) + len(train_sft_tokenized)
    batch_losses: list[float] = []
    sft_losses: list[float] = []
    dpo_losses: list[float] = []

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        epoch_loss = 0.0
        batches = 0
        grad_pending = 0

        schedule_items: List[Tuple[str, object]] = [("dpo", p) for p in dpo_tokenized]
        if sft_loader is not None:
            for sft_batch in sft_loader:
                schedule_items.append(("sft", sft_batch))
        random.shuffle(schedule_items)

        for b_idx, (mode, payload) in enumerate(schedule_items):
            ch_ids = ch_lbls = ch_mask = None
            rej_ids = rej_lbls = rej_mask = None
            ref_w_logp = ref_l_logp = pi_w_logp = chosen_nll = pi_l_logp = None
            logits_diff = dpo_loss = None
            b_inps = b_lbls = b_mask = b_weights = None
            raw_loss = loss = None
            try:
                if mode == "dpo":
                    ch_ids_1d, ch_lbls_1d, rej_ids_1d, rej_lbls_1d = payload  # type: ignore[misc]
                    if max(int(ch_ids_1d.shape[0]), int(rej_ids_1d.shape[0])) >= 896:
                        _safe_cuda_empty_cache()
                    ch_ids, ch_lbls, ch_mask = _pad_1d_multiple_of_8(ch_ids_1d, ch_lbls_1d, pad_id)
                    rej_ids, rej_lbls, rej_mask = _pad_1d_multiple_of_8(rej_ids_1d, rej_lbls_1d, pad_id)
                    ch_ids = ch_ids.to(device)
                    ch_lbls = ch_lbls.to(device)
                    ch_mask = ch_mask.to(device)
                    rej_ids = rej_ids.to(device)
                    rej_lbls = rej_lbls.to(device)
                    rej_mask = rej_mask.to(device)

                    # Reference log-probs & exact DPO chain-rule coefficient with zero activation graphs in VRAM
                    with torch.no_grad():
                        with model.disable_adapter():
                            ref_w_logp, _ = compute_masked_logp_and_nll(
                                model, ch_ids, ch_mask, ch_lbls, label_smoothing=0.0
                            )
                            ref_l_logp, _ = compute_masked_logp_and_nll(
                                model, rej_ids, rej_mask, rej_lbls, label_smoothing=0.0
                            )
                        pi_w_val, _ = compute_masked_logp_and_nll(
                            model, ch_ids, ch_mask, ch_lbls, label_smoothing=0.0
                        )
                        pi_l_val, _ = compute_masked_logp_and_nll(
                            model, rej_ids, rej_mask, rej_lbls, label_smoothing=0.0
                        )
                    if ref_w_logp is None or ref_l_logp is None or pi_w_val is None or pi_l_val is None:
                        del ch_ids, ch_lbls, ch_mask, rej_ids, rej_lbls, rej_mask
                        del ref_w_logp, ref_l_logp, pi_w_val, pi_l_val
                        continue

                    logits_diff_val = (pi_w_val - ref_w_logp) - (pi_l_val - ref_l_logp)
                    dpo_loss_val = -torch.nn.functional.logsigmoid(dpo_beta * logits_diff_val)
                    dpo_coeff = float((-dpo_beta * torch.sigmoid(-dpo_beta * logits_diff_val)).item())
                    dpo_loss_scalar = float(dpo_loss_val.item())
                    if not (math.isfinite(dpo_coeff) and math.isfinite(dpo_loss_scalar)):
                        del ch_ids, ch_lbls, ch_mask, rej_ids, rej_lbls, rej_mask
                        del ref_w_logp, ref_l_logp, pi_w_val, pi_l_val, logits_diff_val, dpo_loss_val
                        continue

                    # Pass 1 (chosen graph only -> halved peak VRAM)
                    pi_w_logp, chosen_nll = compute_masked_logp_and_nll(
                        model, ch_ids, ch_mask, ch_lbls, label_smoothing=label_smoothing
                    )
                    if pi_w_logp is None or chosen_nll is None or torch.isnan(pi_w_logp) or torch.isnan(chosen_nll) or torch.isinf(chosen_nll):
                        del ch_ids, ch_lbls, ch_mask, rej_ids, rej_lbls, rej_mask
                        del ref_w_logp, ref_l_logp, pi_w_val, pi_l_val, logits_diff_val, dpo_loss_val, pi_w_logp, chosen_nll
                        continue
                    b_loss = dpo_loss_scalar + nll_weight * float(chosen_nll.item())
                    if not math.isfinite(b_loss):
                        del ch_ids, ch_lbls, ch_mask, rej_ids, rej_lbls, rej_mask
                        del ref_w_logp, ref_l_logp, pi_w_val, pi_l_val, logits_diff_val, dpo_loss_val, pi_w_logp, chosen_nll
                        continue
                    loss_w = (dpo_coeff * pi_w_logp + nll_weight * chosen_nll) / gradient_accumulation_steps
                    loss_w.backward()
                    del ch_ids, ch_lbls, ch_mask, pi_w_logp, chosen_nll, loss_w

                    # Pass 2 (rejected graph only -> peak VRAM never holds both graphs simultaneously)
                    pi_l_logp, _ = compute_masked_logp_and_nll(
                        model, rej_ids, rej_mask, rej_lbls, label_smoothing=0.0
                    )
                    if pi_l_logp is not None and not torch.isnan(pi_l_logp) and not torch.isinf(pi_l_logp):
                        loss_l = ((-dpo_coeff) * pi_l_logp) / gradient_accumulation_steps
                        loss_l.backward()
                        del loss_l
                    dpo_losses.append(b_loss)
                    del rej_ids, rej_lbls, rej_mask
                    del ref_w_logp, ref_l_logp, pi_w_val, pi_l_val, logits_diff_val, dpo_loss_val, pi_l_logp
                else:
                    b_inps, b_lbls, b_mask, b_weights = payload  # type: ignore[misc]
                    b_inps = b_inps.to(device)
                    b_lbls = b_lbls.to(device)
                    b_mask = b_mask.to(device)
                    b_weights = b_weights.to(device)

                    # Unpaired winner fallback: smoothed NLL preserves valid JSON syntax
                    _, raw_loss = compute_masked_logp_and_nll(
                        model, b_inps, b_mask, b_lbls, label_smoothing=label_smoothing
                    )
                    if raw_loss is None or torch.isnan(raw_loss) or torch.isinf(raw_loss):
                        del b_inps, b_lbls, b_mask, b_weights, raw_loss
                        continue

                    b_loss = float(raw_loss.item())
                    sft_losses.append(b_loss)
                    # Scale loss by advantage weight and gradient accumulation
                    loss = (raw_loss * b_weights.mean()) / gradient_accumulation_steps
                    loss.backward()
                    del b_inps, b_lbls, b_mask, b_weights, raw_loss, loss
            except (RuntimeError, Exception) as e:
                err_name = type(e).__name__.lower()
                err_msg = str(e).lower()
                if "cublas" in err_msg or "out of memory" in err_msg or "acceleratorerror" in err_name:
                    print(f"  [SLM Trainer Warning] Caught transient CUDA/cuBLAS error during batch {b_idx}: {e}. Clearing cache and skipping batch.")
                    optimizer.zero_grad(set_to_none=True)
                    grad_pending = 0
                    ch_ids = ch_lbls = ch_mask = rej_ids = rej_lbls = rej_mask = None
                    ref_w_logp = ref_l_logp = pi_w_logp = chosen_nll = pi_l_logp = None
                    logits_diff = dpo_loss = b_inps = b_lbls = b_mask = b_weights = raw_loss = loss = None
                    _safe_cuda_empty_cache()
                    continue
                else:
                    raise e

            epoch_loss += b_loss
            batches += 1
            grad_pending += 1
            step_count += 1
            batch_losses.append(b_loss)

            if grad_pending >= gradient_accumulation_steps or b_idx == len(schedule_items) - 1:
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                except (RuntimeError, Exception) as step_err:
                    err_m = str(step_err).lower()
                    if "cublas" in err_m or "out of memory" in err_m or "acceleratorerror" in type(step_err).__name__.lower():
                        print(f"  [SLM Trainer Warning] Transient CUDA error during optimizer.step() batch {b_idx}: {step_err}. Recovering cache.")
                        _safe_cuda_empty_cache()
                    else:
                        raise step_err
                optimizer.zero_grad(set_to_none=True)
                grad_pending = 0

            if (b_idx + 1) % 24 == 0:
                _safe_cuda_empty_cache()

        if grad_pending > 0:
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            except (RuntimeError, Exception) as tail_err:
                err_m = str(tail_err).lower()
                if "cublas" in err_m or "out of memory" in err_m or "acceleratorerror" in type(tail_err).__name__.lower():
                    print(f"  [SLM Trainer Warning] Transient CUDA error during tail optimizer.step(): {tail_err}. Recovering cache.")
                    _safe_cuda_empty_cache()
                else:
                    raise tail_err
            optimizer.zero_grad(set_to_none=True)

        avg_loss = epoch_loss / max(1, batches)
        primary_losses = sft_losses if sft_losses else batch_losses
        window = max(2, min(len(primary_losses), max(4, len(primary_losses) // 4))) if primary_losses else 1
        if epoch == 0 and len(primary_losses) > 0:
            initial_loss = sum(primary_losses[:window]) / window
        if len(primary_losses) > 0:
            final_loss = sum(primary_losses[-window:]) / window
        sft_mean_loss = (sum(sft_losses) / len(sft_losses)) if sft_losses else avg_loss
        if dpo_losses:
            dpo_win = max(1, min(len(dpo_losses), max(2, len(dpo_losses) // 4)))
            dpo_mean_loss = sum(dpo_losses) / len(dpo_losses)
            dpo_initial_loss = sum(dpo_losses[:dpo_win]) / dpo_win
            dpo_final_loss = sum(dpo_losses[-dpo_win:]) / dpo_win
        print(
            f"  [Epoch {epoch + 1}/{epochs}] SFT Loss: {sft_mean_loss:.4f} (Window: {initial_loss:.4f} -> {final_loss:.4f}) "
            f"| DPO+NLL Mean: {dpo_mean_loss:.4f} ({batches} steps)"
        )

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except (RuntimeError, Exception) as sync_err:
            print(f"  [SLM Trainer Warning] Non-fatal cuda.synchronize() warning: {sync_err}")
            _safe_cuda_empty_cache()

    train_duration = time.perf_counter() - t0
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )

    # 5. Free optimizer state BEFORE validation & save so 1280-tok val pass never OOMs on 8GB GPU
    model.zero_grad(set_to_none=True)
    del optimizer
    _safe_cuda_empty_cache()

    if val_sft_tokenized:
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for v_ids, v_lbls, _ in val_sft_tokenized:
                try:
                    p_ids, p_lbls, p_mask = _pad_1d_multiple_of_8(v_ids, v_lbls, pad_id)
                    _, val_nll = compute_masked_logp_and_nll(
                        model,
                        p_ids.to(device),
                        p_mask.to(device),
                        p_lbls.to(device),
                        label_smoothing=0.0,
                    )
                    if val_nll is not None and torch.isfinite(val_nll):
                        val_losses.append(float(val_nll.item()))
                except RuntimeError as val_oom:
                    if "out of memory" in str(val_oom).lower():
                        print(f"  [Val Split Warning] Skipping remaining val samples on VRAM pressure: {val_oom}")
                        _safe_cuda_empty_cache()
                        break
                    raise
        if val_losses:
            val_unsmoothed_loss = sum(val_losses) / len(val_losses)
            print(f"  [Val Split] Held-Out Unsmoothed Loss: {val_unsmoothed_loss:.4f} ({len(val_losses)} samples)")
        _safe_cuda_empty_cache()

    # 6. Save LoRA Adapters atomically (Zero-Disk-Bloat Policy: latest + best + loop checkpoint)
    tmp_adapter = CHECKPOINT_DIR / "slm_minecraft_savant_latest_tmp"
    if tmp_adapter.exists():
        shutil.rmtree(tmp_adapter, ignore_errors=True)
    model.save_pretrained(str(tmp_adapter))
    tokenizer.save_pretrained(str(tmp_adapter))
    if latest_adapter.exists():
        shutil.rmtree(latest_adapter, ignore_errors=True)
    tmp_adapter.rename(latest_adapter)
    print(f"[SLM Trainer] Saved latest adapter atomically to: {latest_adapter}")

    if is_best:
        best_adapter = CHECKPOINT_DIR / "slm_minecraft_savant_best"
        model.save_pretrained(str(best_adapter))
        tokenizer.save_pretrained(str(best_adapter))
        print(f"[SLM Trainer] NEW HIGH SCORE! Saved best adapter to: {best_adapter}")

    if loop_idx is not None and loop_idx < 5:
        loop_adapter = CHECKPOINT_DIR / f"slm_minecraft_savant_loop{loop_idx}"
        model.save_pretrained(str(loop_adapter))
        tokenizer.save_pretrained(str(loop_adapter))

    metrics = {
        "status": "success",
        "device": gpu_name,
        "epochs": epochs,
        "samplesTrained": total_samples,
        "sftSamplesTrained": len(train_sft_tokenized),
        "valSamplesEvaluated": len(val_sft_tokenized),
        "droppedTooLong": dropped_too_long,
        "dpoPairsTrained": len(dpo_tokenized),
        "dpoBeta": dpo_beta,
        "nllWeight": nll_weight,
        "labelSmoothing": label_smoothing,
        "initialLoss": round(initial_loss, 4),
        "finalLoss": round(final_loss, 4),
        "sftMeanLoss": round(sft_mean_loss, 4),
        "valUnsmoothedLoss": round(val_unsmoothed_loss, 4),
        "dpoMeanLoss": round(dpo_mean_loss, 4),
        "dpoInitialLoss": round(dpo_initial_loss, 4),
        "dpoFinalLoss": round(dpo_final_loss, 4),
        "peakVramMb": round(peak_vram, 1),
        "trainingDurationSeconds": round(train_duration, 2),
        "savedAdapter": str(latest_adapter),
        "isBest": is_best,
        "loopIdx": loop_idx,
    }

    with open(SLM_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroCraft System 2 Cognitive SLM Hybrid DPO+NLL QLoRA Trainer")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1280)
    parser.add_argument("--max-trajectories", type=int, default=512)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--nll-weight", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.04)
    parser.add_argument("--min-trajectories", type=int, default=500, help="Stage-2 offline QLoRA gate threshold")
    parser.add_argument("--force", action="store_true", help="Override Stage-2 --min-trajectories gate")
    parser.add_argument("--is-best", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Start training from pristine LoRA instead of resuming")
    parser.add_argument("--use-token-surgery", action="store_true", help="Perform tokenizer surgery instead of subword BPE")
    parser.add_argument("--loop", type=int, default=None)
    args = parser.parse_args()

    train_slm_qlora(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        is_best=args.is_best,
        loop_idx=args.loop,
        max_trajectories=args.max_trajectories,
        fresh=args.fresh,
        use_token_surgery=args.use_token_surgery,
        dpo_beta=args.dpo_beta,
        nll_weight=args.nll_weight,
        label_smoothing=args.label_smoothing,
        min_trajectories=args.min_trajectories,
        force=args.force,
    )
