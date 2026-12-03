"""
Canonical Minecraft 1.20.4 Vocabulary, Frozen Goal Contract & Action Constants.
Shared 1-to-1 with StateEncoder.java (Lockstep) and src/system2/mcVocab.ts (Mineflayer).
"""

import base64
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VOCAB_PATH = Path(__file__).resolve().parent / "mc_1_20_4_vocab.json"
RECIPES_PATH = Path(__file__).resolve().parent / "mc_recipes_1_20_4.json"

with open(VOCAB_PATH, "r", encoding="utf-8") as _f:
    _VOCAB: Dict[str, Any] = json.load(_f)

BLOCK_VOCAB_SIZE: int = int(_VOCAB["block_vocab_size"])       # 1088
ENTITY_OFFSET: int = int(_VOCAB["entity_offset"])             # 1088
ITEM_OFFSET: int = int(_VOCAB["item_offset"])                 # 1280
TARGET_VOCAB_SIZE: int = int(_VOCAB["target_vocab_size"])     # 2624

PROPRIO_DIM: int = int(_VOCAB["proprio_dim"])                 # 20
NUM_ENTITIES: int = int(_VOCAB["entity_count"])               # 16
ENTITY_FEAT_DIM: int = int(_VOCAB["entity_feat_dim"])         # 12
VOXEL_LEN: int = 15 * 15 * 15                                 # 3375

SKILL_TYPES: List[str] = list(_VOCAB["skill_types"])
SKILL_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SKILL_TYPES)}
NUM_SKILLS: int = len(SKILL_TYPES)                            # 7

YAW_BINS_DEG: List[float] = [float(x) for x in _VOCAB["yaw_bins_deg"]]     # 21 bins
PITCH_BINS_DEG: List[float] = [float(x) for x in _VOCAB["pitch_bins_deg"]] # 15 bins
MOVE_AXIS_VALS: List[float] = [-1.0, 0.0, 1.0]
BUTTON_NAMES: List[str] = [
    "jump",
    "sprint",
    "sneak",
    "attack",
    "use_item",
    "dig_block",
    "drop_item",
]
NUM_BUTTONS: int = len(BUTTON_NAMES)                            # 7
HOTBAR_SLOTS_COUNT: int = 10                                  # 0=keep, 1..9=slot 0..8

BLOCK_TO_ID: Dict[str, int] = dict(_VOCAB["block_to_id"])
ID_TO_BLOCK: List[str] = list(_VOCAB["id_to_block"])
BLOCK_AFFORDANCES: List[List[float]] = list(_VOCAB["block_affordances"])
ENTITY_TO_ID: Dict[str, int] = dict(_VOCAB["entity_to_id"])
ITEM_TO_ID: Dict[str, int] = dict(_VOCAB["item_to_id"])


def clean_mc_name(name: Optional[str]) -> str:
    if not name:
        return ""
    s = str(name).strip().lower()
    if s.startswith("minecraft:"):
        s = s[len("minecraft:"):]
    return s


def map_block_name_to_id(name: Optional[str]) -> int:
    c = clean_mc_name(name)
    if not c:
        return 0
    return int(BLOCK_TO_ID.get(c, 0))


def resolve_target_ids(target_name: Optional[str]) -> Tuple[int, int]:
    """
    Returns (target_block_id, unified_target_id) from canonical MC 1.20.4 registries.
    """
    c = clean_mc_name(target_name)
    if not c or c in ("none", "air"):
        return 0, 0
    if c in BLOCK_TO_ID:
        bid = int(BLOCK_TO_ID[c])
        return bid, bid
    if c in ENTITY_TO_ID:
        eid = int(ENTITY_TO_ID[c])
        return 0, ENTITY_OFFSET + eid if eid > 0 else 0
    if c in ITEM_TO_ID:
        iid = int(ITEM_TO_ID[c])
        return 0, ITEM_OFFSET + iid if iid > 0 else 0
    return 0, 0


def encode_voxels_u16_b64(voxels: List[int]) -> str:
    arr = np.asarray(voxels, dtype="<u2")
    if arr.size != VOXEL_LEN:
        padded = np.zeros(VOXEL_LEN, dtype="<u2")
        n = min(VOXEL_LEN, arr.size)
        padded[:n] = arr[:n]
        arr = padded
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_voxels_u16_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype="<u2", count=VOXEL_LEN)
    return arr.astype(np.int64, copy=False).reshape(15, 15, 15)


def nearest_bin_idx(val_deg: float, bins: List[float]) -> int:
    best_i = 0
    best_d = abs(val_deg - bins[0])
    for i in range(1, len(bins)):
        d = abs(val_deg - bins[i])
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def build_goal_spec(
    skill_type: str = "explore",
    target_name: Optional[str] = None,
    bot_pos: Optional[Tuple[float, float, float]] = None,
    target_pos: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    s_clean = clean_mc_name(skill_type)
    skill_idx = SKILL_TO_IDX.get(s_clean, SKILL_TO_IDX["explore"])
    target_block_id, target_id = resolve_target_ids(target_name)
    rel = [0.0, 0.0, 0.0, 0.0, 0.0]
    if bot_pos is not None and target_pos is not None:
        dx = float(target_pos[0]) - float(bot_pos[0])
        dy = float(target_pos[1]) - float(bot_pos[1])
        dz = float(target_pos[2]) - float(bot_pos[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        rel = [
            max(-1.0, min(1.0, dx / 16.0)),
            max(-1.0, min(1.0, dy / 8.0)),
            max(-1.0, min(1.0, dz / 16.0)),
            max(0.0, min(1.0, dist / 32.0)),
            1.0,
        ]
    return {
        "skill_idx": skill_idx,
        "skill_type": SKILL_TYPES[skill_idx],
        "target_rel_pos": rel,
        "target_block_id": target_block_id,
        "target_id": target_id,
    }


def load_recipes_by_output() -> Dict[str, List[Dict[str, Any]]]:
    with open(RECIPES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return dict(data.get("recipes_by_output", {}))
