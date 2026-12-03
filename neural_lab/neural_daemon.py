"""
NeuroCraft v3 RTX 5060 Unified Neural Inference Daemon
=======================================================
Hosts the 3-Brain GPU/CPU inference stack strictly within <= 6.0 GB VRAM:
  1. Brain 1 (`RecurrentMotorPolicy`, ~9.72M BF16, ~18.6 MiB VRAM):
     - Stateful per-bot 2-layer GRU hidden cache (`bot_hidden`)
     - 1-tick (50ms) closed-loop control + SayCan feasibility queries:
       * POST /motor/step
       * POST /motor/reset
       * POST /motor/feasibility
  2. Brain 3 (`Qwen/Qwen2.5-3B-Instruct` 4-bit NF4, ~2.0 GB VRAM, frozen in Stage 1):
     - Automatic fallback to `Qwen/Qwen2.5-Coder-1.5B-Instruct` BF16 if NF4 fails
     - Grounded strategic JSON planning (no raw `latent_h` extraction):
       * POST /brain3/plan
       * POST /llm/chat
  3. External Dueling DQN Sparring Opponent (CPU, 0 MiB VRAM):
     - POST /dqn_sparring/predict
  4. Lifecycle & Training Offload:
     - GET  /health
     - POST /pause_brain3   (alias: /pause_slm)
     - POST /reload_models  (alias: /reload_adapter)
     - POST /shutdown
"""

import argparse
import asyncio
import base64
import gc
import importlib.util
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from aiohttp import web
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from neural_lab.mc_vocab import (
    SKILL_TO_IDX,
    decode_voxels_u16_b64,
    map_block_name_to_id,
    resolve_target_ids,
)
from neural_lab.motor_policy import RecurrentMotorPolicy

CHECKPOINT_DIR = ROOT_DIR / "neural_lab" / "checkpoints"
DEFAULT_BRAIN3_MODEL = os.environ.get("BRAIN3_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
FALLBACK_BRAIN3_MODEL = os.environ.get("BRAIN3_FALLBACK_MODEL_ID", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
VRAM_CEILING_MB = 6144.0


class FastJsonStoppingCriteria(StoppingCriteria):
    """Stops generation early once a balanced top-level JSON object is closed."""

    def __init__(self, tokenizer: Any, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 6:
            return False
        text = self.tokenizer.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        start = text.find("{")
        if start < 0:
            return False
        depth = 0
        in_str = False
        esc = False
        for ch in text[start:]:
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return True
        return False


def _decode_voxels_u16(payload: Dict[str, Any]) -> np.ndarray:
    """Decodes base64 little-endian uint16[3375] (or integer list) into [15, 15, 15] int64."""
    b64 = payload.get("voxels_b64")
    if isinstance(b64, str) and len(b64) > 0:
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype="<u2")
        if arr.size == 15 * 15 * 15:
            return arr.astype(np.int64).reshape(15, 15, 15)
    voxels = payload.get("voxels")
    if isinstance(voxels, list):
        flat = np.asarray(voxels, dtype=np.int64).reshape(-1)
        if flat.size == 15 * 15 * 15:
            return flat.reshape(15, 15, 15)
    return np.zeros((15, 15, 15), dtype=np.int64)


class NeuralStackServer:
    """Unified v3 RTX 5060 server hosting Brain 1 Motor Policy + frozen Brain 3 LLM + CPU DQN."""

    def __init__(self, skip_llm: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.motor_dtype = torch.float32
        self.llm_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self.vocab = None
        self.skip_llm = skip_llm or (os.environ.get("NEURAL_SKIP_LLM", "").lower() == "true")
        self.paused = False

        self.motor_policy: Optional[RecurrentMotorPolicy] = None
        self.motor_checkpoint_path: Optional[str] = None
        self.bot_hidden: Dict[str, torch.Tensor] = {}

        self.tokenizer: Any = None
        self.brain3_model: Any = None
        self.brain3_model_id: str = DEFAULT_BRAIN3_MODEL
        self.brain3_quantized: bool = False
        self.active_adapter: Optional[str] = None
        self.llm_lock: Optional[asyncio.Lock] = None

        self.dqn_opponent: Any = None

        self.telemetry: Dict[str, Any] = {
            "motor_calls": 0,
            "motor_avg_ms": 0.0,
            "feasibility_calls": 0,
            "brain3_calls": 0,
            "brain3_avg_ms": 0.0,
            "dqn_calls": 0,
        }

    def _resolve_motor_checkpoint(self) -> Optional[Path]:
        candidates = [
            CHECKPOINT_DIR / "motor_policy_best.pt",
            CHECKPOINT_DIR / "motor_policy_latest.pt",
            CHECKPOINT_DIR / "motor_policy_bc.pt",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def _load_motor_policy(self) -> None:
        """Loads ~9.72M RecurrentMotorPolicy onto target device."""
        model = RecurrentMotorPolicy()
        param_count = sum(p.numel() for p in model.parameters())
        ckpt = self._resolve_motor_checkpoint()
        if ckpt is not None:
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)
            state_dict = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
            model.load_state_dict(state_dict, strict=True)
            self.motor_checkpoint_path = str(ckpt)
            print(f"[Brain 1] Loaded RecurrentMotorPolicy weights from {ckpt.name} ({param_count:,} params)")
        else:
            self.motor_checkpoint_path = None
            print(f"[Brain 1] Initialized fresh RecurrentMotorPolicy ({param_count:,} params)")
        self.motor_policy = model.to(self.device, dtype=self.motor_dtype).eval()
        self.bot_hidden.clear()

    def _load_brain3_model(self) -> None:
        """Loads frozen Stage-1 Brain 3 LLM (Qwen2.5-3B NF4 with automatic 1.5B BF16 fallback)."""
        if self.skip_llm:
            print("[Brain 3] Skipped LLM load (skip_llm=True).")
            self.brain3_model = None
            return

        model_id = DEFAULT_BRAIN3_MODEL
        loaded = False

        # Prefer 4-bit NF4 quantization when CUDA + bitsandbytes are available
        if self.device.type == "cuda":
            try:
                from transformers import BitsAndBytesConfig

                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                t0 = time.perf_counter()
                tok = AutoTokenizer.from_pretrained(model_id)
                mdl = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                ).eval()
                # Quick forward smoke check to ensure Blackwell kernel compatibility
                probe = tok("{}", return_tensors="pt").to(self.device)
                with torch.inference_mode():
                    _ = mdl(**probe, logits_to_keep=1, output_hidden_states=False)
                self.tokenizer = tok
                self.brain3_model = mdl
                self.brain3_model_id = model_id
                self.brain3_quantized = True
                loaded = True
                print(
                    f"[Brain 3] Loaded {model_id} (4-bit NF4) in {(time.perf_counter() - t0):.2f}s"
                )
            except Exception as err:
                print(
                    f"[Brain 3] Warning: 4-bit NF4 load of {model_id} failed ({err}); "
                    f"falling back to {FALLBACK_BRAIN3_MODEL} BF16."
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if not loaded:
            fallback_id = FALLBACK_BRAIN3_MODEL
            t0 = time.perf_counter()
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_id)
            if self.device.type == "cuda":
                self.brain3_model = AutoModelForCausalLM.from_pretrained(
                    fallback_id,
                    dtype=torch.bfloat16,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                ).eval()
            else:
                self.brain3_model = AutoModelForCausalLM.from_pretrained(
                    fallback_id,
                    dtype=torch.float32,
                    low_cpu_mem_usage=True,
                ).eval()
            self.brain3_model_id = fallback_id
            self.brain3_quantized = False
            print(
                f"[Brain 3] Loaded fallback {fallback_id} ({self.llm_dtype}) in {(time.perf_counter() - t0):.2f}s"
            )

        # Optional Stage-2 offline LoRA adapter (frozen during Stage 1)
        self.active_adapter = None
        if os.environ.get("NEURAL_ENABLE_BRAIN3_LORA", "").lower() == "true":
            adapter_dir = CHECKPOINT_DIR / "brain3_lora_latest"
            if not adapter_dir.exists():
                adapter_dir = CHECKPOINT_DIR / "slm_minecraft_savant_latest"
            if adapter_dir.exists():
                try:
                    from peft import PeftModel

                    self.brain3_model = PeftModel.from_pretrained(self.brain3_model, str(adapter_dir)).eval()
                    self.active_adapter = str(adapter_dir)
                    print(f"[Brain 3] Attached Stage-2 LoRA adapter from {adapter_dir.name}")
                except Exception as peft_err:
                    print(f"[Brain 3] Warning: Failed to load LoRA adapter ({peft_err}); continuing frozen base.")

    def _load_dqn_opponent(self) -> None:
        ext_dir = ROOT_DIR / "external_agents" / "Minecraft-AI-Agent"
        dqn_py = ext_dir / "dqn.py"
        dqn_ckpt = ext_dir / "Previous AI models" / "Model 1 (0.13).pt"
        if dqn_py.exists() and dqn_ckpt.exists():
            try:
                spec = importlib.util.spec_from_file_location("ext_dqn", str(dqn_py))
                if spec and spec.loader:
                    ext_dqn = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(ext_dqn)
                    dqn = ext_dqn.DQN(55, 7, duellingDQN=True).to("cpu")
                    dqn.load_state_dict(torch.load(dqn_ckpt, map_location="cpu", weights_only=True))
                    dqn.eval()
                    self.dqn_opponent = dqn
                    print("[Sparring AI] Loaded external Dueling DQN opponent on CPU (0 MiB VRAM)")
            except Exception as de:
                print(f"[Sparring AI] Warning: Could not load external DQN opponent: {de}")

    def load_models(self) -> None:
        print("=" * 74)
        if torch.cuda.is_available():
            print(f"[NeuralDaemon v3] Hardware: {torch.cuda.get_device_name(0)}")
            torch.cuda.reset_peak_memory_stats()
        else:
            print("[NeuralDaemon v3] Hardware: CPU")

        self._load_motor_policy()
        self._load_brain3_model()
        self._load_dqn_opponent()
        self.paused = False

        if torch.cuda.is_available():
            alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(
                f"[NeuralDaemon v3] VRAM Footprint: allocated={alloc_mb:.1f} MiB, "
                f"peak={peak_mb:.1f} MiB (ceiling={VRAM_CEILING_MB:.0f} MiB)"
            )
        print("=" * 74)

    def _encode_motor_tensors(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        proprio_raw = data.get("proprio20", [0.0] * 20)
        if len(proprio_raw) < 20:
            proprio_raw = list(proprio_raw) + [0.0] * (20 - len(proprio_raw))
        proprio = torch.tensor(proprio_raw[:20], dtype=self.motor_dtype, device=self.device).unsqueeze(0)

        b64 = data.get("voxels_b64")
        if isinstance(b64, str) and len(b64) > 0:
            vox_np = decode_voxels_u16_b64(b64)
        else:
            vox_np = _decode_voxels_u16(data)
        voxels = torch.from_numpy(vox_np).to(self.device, dtype=torch.long).unsqueeze(0)

        ent_raw = data.get("entities", [])
        ent_arr = np.zeros((16, 12), dtype=np.float32)
        if isinstance(ent_raw, list):
            for idx, row in enumerate(ent_raw[:16]):
                if isinstance(row, list):
                    n = min(12, len(row))
                    ent_arr[idx, :n] = row[:n]
        entities = torch.from_numpy(ent_arr).to(self.device, dtype=self.motor_dtype).unsqueeze(0)

        goal_raw = data.get("goal_spec") or {}
        if not isinstance(goal_raw, dict):
            goal_raw = {}

        if "skill_idx" in goal_raw and goal_raw["skill_idx"] is not None:
            sk_val = int(goal_raw["skill_idx"])
        else:
            sk_val = SKILL_TO_IDX.get(str(goal_raw.get("skill_type", "explore")).lower(), 6)
        skill_idx = torch.tensor([sk_val], dtype=torch.long, device=self.device)

        rel_raw = goal_raw.get("target_rel_pos", [0.0, 0.0, 0.0, 0.0, 0.0])
        if not isinstance(rel_raw, list) or len(rel_raw) < 5:
            rel_raw = (list(rel_raw) if isinstance(rel_raw, list) else []) + [0.0] * 5
        target_rel_pos = torch.tensor(rel_raw[:5], dtype=self.motor_dtype, device=self.device).unsqueeze(0)

        target_name = str(goal_raw.get("target_name", "") or "")
        resolved_tid, resolved_tbid = resolve_target_ids(target_name)

        if goal_raw.get("target_id") is not None:
            tid_val = int(goal_raw["target_id"])
        else:
            tid_val = resolved_tid

        if goal_raw.get("target_block_id") is not None:
            tbid_val = int(goal_raw["target_block_id"])
        else:
            b_id = map_block_name_to_id(target_name) if target_name else 0
            tbid_val = b_id if b_id > 0 else resolved_tbid

        return {
            "proprio": proprio,
            "voxels": voxels,
            "entities": entities,
            "skill_idx": skill_idx,
            "target_rel_pos": target_rel_pos,
            "target_id": torch.tensor([max(0, tid_val)], dtype=torch.long, device=self.device),
            "target_block_id": torch.tensor([max(0, tbid_val)], dtype=torch.long, device=self.device),
        }

    # ------------------------------------------------------------------
    # HTTP Handlers
    # ------------------------------------------------------------------

    async def handle_health(self, request: web.Request) -> web.Response:
        alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        res_mb = torch.cuda.memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        if self.brain3_model is not None:
            try:
                slm_dev = str(next(self.brain3_model.parameters()).device)
            except StopIteration:
                slm_dev = str(self.device)
        else:
            slm_dev = "none"

        return web.json_response(
            {
                "status": "ok",
                "version": "v3",
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "paused": self.paused,
                "motor_loaded": self.motor_policy is not None,
                "motor_checkpoint": self.motor_checkpoint_path,
                "motor_hidden_bots": list(self.bot_hidden.keys()),
                "brain3_loaded": self.brain3_model is not None,
                "brain3_model": self.brain3_model_id if self.brain3_model is not None else None,
                "brain3_quantized_nf4": self.brain3_quantized,
                "slm_device": slm_dev,
                "slm_model": self.brain3_model_id if self.brain3_model is not None else None,
                "vram_allocated_mb": round(alloc_mb, 2),
                "vram_reserved_mb": round(res_mb, 2),
                "vram_peak_mb": round(peak_mb, 2),
                "vram_ceiling_mb": VRAM_CEILING_MB,
                "telemetry": self.telemetry,
            }
        )

    async def handle_motor_reset(self, request: web.Request) -> web.Response:
        try:
            data = await request.json()
        except Exception:
            data = {}
        bot_id = data.get("bot_id")
        if bot_id:
            self.bot_hidden.pop(str(bot_id), None)
        else:
            self.bot_hidden.clear()
        return web.json_response({"status": "ok", "bot_id": bot_id or "all"})

    async def handle_motor_step(self, request: web.Request) -> web.Response:
        if self.paused or self.motor_policy is None:
            return web.json_response({"error": "Brain 1 motor policy paused or unloaded"}, status=503)

        t0 = time.perf_counter()
        try:
            data = await request.json()
        except Exception as exc:
            return web.json_response({"error": f"Invalid JSON: {exc}"}, status=400)

        bot_id = str(data.get("bot_id", "NeuroAgent"))
        deterministic = not bool(data.get("explore", True))
        tensors = self._encode_motor_tensors(data)

        hidden = self.bot_hidden.get(bot_id)
        with torch.inference_mode():
            step_out, next_hidden = self.motor_policy.step(
                voxels=tensors["voxels"],
                entities=tensors["entities"],
                proprio=tensors["proprio"],
                skill_idx=tensors["skill_idx"],
                target_rel_pos=tensors["target_rel_pos"],
                target_block_id=tensors["target_block_id"],
                target_id=tensors["target_id"],
                hidden=hidden,
                deterministic=deterministic,
            )
            self.bot_hidden[bot_id] = next_hidden.detach()
            act = self.motor_policy.decode_action_dict(step_out, batch_idx=0)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        n = self.telemetry["motor_calls"] + 1
        self.telemetry["motor_calls"] = n
        self.telemetry["motor_avg_ms"] = round(
            (self.telemetry["motor_avg_ms"] * (n - 1) + latency_ms) / n, 3
        )
        act["latency_ms"] = round(latency_ms, 3)
        return web.json_response(act)

    async def handle_motor_feasibility(self, request: web.Request) -> web.Response:
        """Evaluates SayCan sub-goal value & feasibility without mutating `bot_hidden`."""
        if self.paused or self.motor_policy is None:
            return web.json_response({"error": "Brain 1 motor policy paused or unloaded"}, status=503)

        t0 = time.perf_counter()
        try:
            data = await request.json()
        except Exception as exc:
            return web.json_response({"error": f"Invalid JSON: {exc}"}, status=400)

        bot_id = str(data.get("bot_id", "NeuroAgent"))
        tensors = self._encode_motor_tensors(data)
        hidden = self.bot_hidden.get(bot_id)

        with torch.inference_mode():
            step_out, _ = self.motor_policy.step(
                voxels=tensors["voxels"],
                entities=tensors["entities"],
                proprio=tensors["proprio"],
                skill_idx=tensors["skill_idx"],
                target_rel_pos=tensors["target_rel_pos"],
                target_block_id=tensors["target_block_id"],
                target_id=tensors["target_id"],
                hidden=hidden,
                deterministic=True,
            )
        self.telemetry["feasibility_calls"] += 1
        return web.json_response(
            {
                "state_value": round(float(step_out["value"][0].item()), 4),
                "feasibility": round(float(step_out["feasibility"][0].item()), 4),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        )

    def _run_brain3_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int,
        repetition_penalty: float,
        temperature: float,
        top_p: float,
        do_sample: bool,
    ) -> Dict[str, Any]:
        """Runs Brain 3 LLM inference without hidden-state extraction."""
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        if prompt_len > 1536 and self.device.type == "cuda":
            torch.cuda.empty_cache()

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "repetition_penalty": float(repetition_penalty),
            "no_repeat_ngram_size": 8,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
            "output_hidden_states": False,
            "stopping_criteria": StoppingCriteriaList([FastJsonStoppingCriteria(self.tokenizer, prompt_len)]),
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.05, float(temperature))
            gen_kwargs["top_p"] = min(1.0, max(0.05, float(top_p)))

        try:
            with torch.inference_mode():
                gen_out = self.brain3_model.generate(**inputs, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gen_kwargs["max_new_tokens"] = min(192, int(max_new_tokens))
            with torch.inference_mode():
                gen_out = self.brain3_model.generate(**inputs, **gen_kwargs)

        new_tokens = gen_out[0][prompt_len:]
        content = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        toks = int(new_tokens.shape[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        toks_per_sec = toks / max(1e-4, latency_ms / 1000.0)

        if self.device.type == "cuda" and prompt_len > 2048:
            torch.cuda.empty_cache()

        return {
            "content": content,
            "tokens_generated": toks,
            "tokens_per_sec": round(toks_per_sec, 1),
            "latency_ms": round(latency_ms, 1),
            "model_id": self.brain3_model_id,
        }

    async def handle_llm_chat(self, request: web.Request) -> web.Response:
        if self.paused or self.brain3_model is None or self.tokenizer is None:
            return web.json_response({"error": "Brain 3 LLM not loaded or paused"}, status=503)

        if self.llm_lock is None:
            self.llm_lock = asyncio.Lock()

        data = await request.json()
        system_prompt = str(data.get("system_prompt", ""))
        user_prompt = str(data.get("user_prompt", ""))
        max_new_tokens = int(data.get("max_new_tokens", 320))
        repetition_penalty = float(data.get("repetition_penalty", 1.1))
        temperature = float(data.get("temperature", 0.35))
        top_p = float(data.get("top_p", 0.9))
        do_sample = bool(data.get("do_sample", temperature > 0.05))

        async with self.llm_lock:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                self._run_brain3_sync,
                system_prompt,
                user_prompt,
                max_new_tokens,
                repetition_penalty,
                temperature,
                top_p,
                do_sample,
            )

        n = self.telemetry["brain3_calls"] + 1
        self.telemetry["brain3_calls"] = n
        self.telemetry["brain3_avg_ms"] = round(
            (self.telemetry["brain3_avg_ms"] * (n - 1) + result["latency_ms"]) / n, 2
        )
        return web.json_response(result)

    async def handle_brain3_plan(self, request: web.Request) -> web.Response:
        return await self.handle_llm_chat(request)

    async def handle_dqn_sparring_predict(self, request: web.Request) -> web.Response:
        if self.dqn_opponent is None:
            return web.json_response({"error": "External DQN opponent not loaded"}, status=503)

        data = await request.json()
        state_vec = data.get("state", [])
        if not isinstance(state_vec, list) or len(state_vec) != 55:
            return web.json_response(
                {
                    "error": f"Expected 55-dim state vector, got "
                    f"{len(state_vec) if isinstance(state_vec, list) else type(state_vec).__name__}"
                },
                status=400,
            )

        dqn_actions = ["forward", "back", "left", "right", "jump", "sprint", "attack"]
        with torch.inference_mode():
            t = torch.tensor(state_vec, dtype=torch.float32, device="cpu").unsqueeze(0)
            q_vals = self.dqn_opponent(t).squeeze(0)
            action_idx = int(torch.argmax(q_vals).item())
        self.telemetry["dqn_calls"] += 1
        return web.json_response(
            {
                "action": action_idx,
                "action_name": dqn_actions[action_idx],
                "q_values": [round(float(v), 4) for v in q_vals.tolist()],
            }
        )

    async def handle_pause(self, request: web.Request) -> web.Response:
        """Offloads Brain 3 & Brain 1 off CUDA so offline RL/SFT trainers have exclusive GPU access."""
        self.paused = True
        self.bot_hidden.clear()
        if self.brain3_model is not None:
            # 4-bit bitsandbytes models cannot .to("cpu"), so release cleanly and reload on resume
            del self.brain3_model
            self.brain3_model = None
        if self.motor_policy is not None:
            self.motor_policy = self.motor_policy.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        return web.json_response({"status": "paused", "vram_allocated_mb": round(alloc_mb, 2)})

    async def handle_reload(self, request: web.Request) -> web.Response:
        """Reloads Brain 1 motor weights (if updated) and Brain 3 LLM back onto CUDA."""
        self.bot_hidden.clear()
        self._load_motor_policy()
        if self.brain3_model is None and not self.skip_llm:
            self._load_brain3_model()
        self.paused = False
        alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        slm_dev = "none"
        if self.brain3_model is not None:
            try:
                slm_dev = str(next(self.brain3_model.parameters()).device)
            except StopIteration:
                slm_dev = str(self.device)
        return web.json_response(
            {
                "status": "ok",
                "slm_device": slm_dev,
                "motor_checkpoint": self.motor_checkpoint_path,
                "vram_allocated_mb": round(alloc_mb, 2),
            }
        )

    async def handle_pause_slm(self, request: web.Request) -> web.Response:
        return await self.handle_pause(request)

    async def handle_reload_adapter(self, request: web.Request) -> web.Response:
        return await self.handle_reload(request)

    async def handle_shutdown(self, request: web.Request) -> web.Response:
        print("[NeuralDaemon v3] Shutdown requested. Releasing GPU resources...")
        await self.handle_pause(request)
        loop = asyncio.get_running_loop()
        loop.call_later(0.15, lambda: os._exit(0))
        return web.json_response({"status": "shutting_down"})


def build_app(server: NeuralStackServer) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_get("/health", server.handle_health)
    app.router.add_post("/motor/step", server.handle_motor_step)
    app.router.add_post("/motor/reset", server.handle_motor_reset)
    app.router.add_post("/motor/feasibility", server.handle_motor_feasibility)
    app.router.add_post("/brain3/plan", server.handle_brain3_plan)
    app.router.add_post("/llm/chat", server.handle_llm_chat)
    app.router.add_post("/dqn_sparring/predict", server.handle_dqn_sparring_predict)
    app.router.add_post("/pause_brain3", server.handle_pause)
    app.router.add_post("/pause_slm", server.handle_pause)
    app.router.add_post("/reload_models", server.handle_reload)
    app.router.add_post("/reload_adapter", server.handle_reload)
    app.router.add_post("/shutdown", server.handle_shutdown)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroCraft v3 Unified Neural Daemon")
    parser.add_argument("--port", type=int, default=int(os.environ.get("NEURAL_DAEMON_PORT", "8765")))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    server = NeuralStackServer(skip_llm=args.skip_llm)
    server.load_models()
    app = build_app(server)
    print(f"[NeuralDaemon v3] Listening on http://{args.host}:{args.port}")
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
