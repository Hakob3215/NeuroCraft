"""
NeuroCraft Lightweight Replay Recorder (.json.gz)
=================================================
Records compact, gzipped 3D Minecraft 1.20.4 episode replays from Lockstep Gym
and Lockstep Open-World Survival for the static Three.js Web Demo (`web_demo/`).

Each replay stores:
  - anchor [ax, ay, az]: integer world origin so all coordinates stay near (0,0,0)
  - block_palette + world_blocks: wide surface-culled real Minecraft block snapshot
    (e.g. 49x29x49) with real block names ("grass_block", "oak_log", "stone_bricks", ...)
  - chunks: per-8-tick neural telemetry (actions, reward, Critic V(s), tool gate,
    RLE 15x15x15 semantic voxels for X-Ray overlay, 16x12 entity radar, block_deltas,
    and 8 per-tick 20Hz physics frames with bot + nearby entity poses & creeper fuse)
  - thoughts_log: timestamped System 2 thoughts, subgoals, and slm_toolCall JSON
"""

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ARENA_META: Dict[str, Tuple[str, str, str]] = {
    # arena_type -> (showcase_category, display_title, short_desc)
    "combat_zombie_skirmish": ("combat", "Zombie Skirmish", "1v1 sword & shield melee encounter"),
    "combat_spider_swarm": ("combat", "Spider Swarm", "Multi-target melee combat against spiders"),
    "pvp_duel_melee": ("combat", "PvP Melee Duel", "Armored 1v1 duel with strafing & shield timing"),
    "combat_skeleton_duel": ("combat", "Skeleton Archer Duel", "Closing distance while blocking incoming arrows"),
    "combat_creeper_kiting": ("combat", "Creeper Kiting", "Spacing & melee strikes against an explosive creeper"),
    "agility_sky_parkour": ("parkour", "Sky Parkour", "Sprint-jumping across suspended stone brick islands"),
    "agility_ravine_bridge": ("parkour", "Ravine Bridging", "Sneak-bridging across a chasm to the emerald platform"),
    "open_world_survival": ("survival", "Open-World Survival", "Autonomous Overworld exploration, mining & planning"),
}


def rle_encode_voxels(voxels: List[int]) -> List[List[int]]:
    if not voxels:
        return []
    out: List[List[int]] = []
    cur = int(voxels[0])
    cnt = 1
    for v in voxels[1:]:
        iv = int(v)
        if iv == cur:
            cnt += 1
        else:
            out.append([cur, cnt])
            cur = iv
            cnt = 1
    out.append([cur, cnt])
    return out


def _round_nested(arr: Any, ndigits: int = 3) -> Any:
    if isinstance(arr, float):
        return round(arr, ndigits)
    if isinstance(arr, list):
        return [_round_nested(x, ndigits) for x in arr]
    return arr


def _nice_biome(b: str) -> str:
    return b.replace("minecraft:", "").replace("_", " ").title()


class _EpisodeBuffer:
    def __init__(
        self,
        slot_id: int,
        arena_type: str,
        mode: str,
        prompt: str,
        anchor: Tuple[int, int, int],
        tool_name: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ):
        self.slot_id = slot_id
        self.arena_type = arena_type
        self.mode = mode
        self.prompt = prompt
        self.tool_name = tool_name

        # Prefer snapshot's exact integer anchor if provided
        self.block_palette: List[str] = ["air"]
        self.block_palette_map: Dict[str, int] = {"air": 0}
        self.world_blocks_map: Dict[Tuple[int, int, int], int] = {}
        self.last_snapshot_pos: Tuple[int, int, int] = anchor

        if snapshot and isinstance(snapshot.get("anchor"), list) and len(snapshot["anchor"]) == 3:
            self.anchor = (int(snapshot["anchor"][0]), int(snapshot["anchor"][1]), int(snapshot["anchor"][2]))
            self.merge_world_snapshot(snapshot)
        else:
            self.anchor = anchor

        # Track semantic blocks for per-chunk deltas
        self.initial_blocks: Dict[Tuple[int, int, int], int] = {}
        self.current_blocks: Dict[Tuple[int, int, int], int] = {}

        self.chunks: List[Dict[str, Any]] = []
        self.thoughts_log: List[Dict[str, Any]] = []
        self.total_reward: float = 0.0
        self.total_damage: float = 0.0
        self.total_blocks_placed: int = 0
        self.total_blocks_mined: int = 0
        self.passed: bool = False
        self.tick_cursor: int = 0
        self.items_discovered: List[str] = []
        self.biomes_visited: List[str] = []

        self.add_thought(
            tick=0,
            source="system2",
            subgoal=prompt,
            thought=prompt,
            tool_call={"name": tool_name, "arguments": {"goal": arena_type}},
        )

    def merge_world_snapshot(self, snapshot: Dict[str, Any]) -> None:
        """Stitches a new surface-culled Minecraft block snapshot into the episode's world map."""
        snap_anc = snapshot.get("anchor")
        snap_pal = snapshot.get("palette") or []
        snap_blocks = snapshot.get("blocks") or []
        if not snap_anc or len(snap_anc) != 3:
            return
        sx, sy, sz = int(snap_anc[0]), int(snap_anc[1]), int(snap_anc[2])
        ax, ay, az = self.anchor
        ox, oy, oz = sx - ax, sy - ay, sz - az
        self.last_snapshot_pos = (sx, sy, sz)

        # Map snapshot local palette IDs -> unified episode palette IDs
        local_to_global: List[int] = [0] * len(snap_pal)
        for idx, bname in enumerate(snap_pal):
            gid = self.block_palette_map.get(bname)
            if gid is None:
                gid = len(self.block_palette)
                self.block_palette_map[bname] = gid
                self.block_palette.append(bname)
            local_to_global[idx] = gid

        for dx, dy, dz, pid in snap_blocks:
            if 0 < pid < len(local_to_global):
                key = (int(dx) + ox, int(dy) + oy, int(dz) + oz)
                if key not in self.world_blocks_map:
                    self.world_blocks_map[key] = local_to_global[pid]

    def needs_snapshot(self, bot_pos: List[float], dist_thresh: float = 12.0) -> bool:
        sx, sy, sz = self.last_snapshot_pos
        dx = float(bot_pos[0]) - sx
        dy = float(bot_pos[1]) - sy
        dz = float(bot_pos[2]) - sz
        return (dx * dx + dy * dy + dz * dz) >= (dist_thresh * dist_thresh)

    def add_thought(
        self,
        tick: int,
        source: str,
        subgoal: str,
        thought: str,
        tool_call: Optional[Dict[str, Any]] = None,
        result: str = "",
    ) -> None:
        entry: Dict[str, Any] = {
            "tick": int(tick),
            "source": source,
            "subgoal": subgoal,
            "thought": thought,
        }
        if tool_call is not None:
            entry["toolCall"] = tool_call
        if result:
            entry["result"] = result
        if self.thoughts_log:
            prev = self.thoughts_log[-1]
            if (
                prev.get("thought") == thought
                and prev.get("subgoal") == subgoal
                and prev.get("toolCall") == tool_call
                and prev.get("result", "") == result
            ):
                return
        self.thoughts_log.append(entry)

    def ingest_voxels(self, bot_pos: List[float], voxels: List[int]) -> List[List[int]]:
        ax, ay, az = self.anchor
        bx = math.floor(bot_pos[0])
        by = math.floor(bot_pos[1])
        bz = math.floor(bot_pos[2])

        deltas: List[List[int]] = []
        if len(voxels) != 3375:
            return deltas

        idx = 0
        # Exact StateEncoder.extractLocalVoxels order: dx=-7..7, dy=-3..11, dz=-7..7
        for dx in range(-7, 8):
            rx = (bx + dx) - ax
            for dy in range(-3, 12):
                ry = (by + dy) - ay
                for dz in range(-7, 8):
                    bid = int(voxels[idx])
                    idx += 1
                    rz = (bz + dz) - az
                    key = (rx, ry, rz)
                    if key not in self.current_blocks:
                        self.current_blocks[key] = bid
                        if bid != 0:
                            self.initial_blocks[key] = bid
                    elif self.current_blocks[key] != bid:
                        self.current_blocks[key] = bid
                        deltas.append([rx, ry, rz, bid])
        return deltas

    def record_chunk(
        self,
        obs_after: Dict[str, Any],
        actions_chunk: List[List[float]],
        value_v: float,
        tool_gate_prob: float,
        top_tool: str,
        thought: str = "",
        slm_tool_call: Optional[Dict[str, Any]] = None,
    ) -> None:
        ax, ay, az = self.anchor
        bot_pos = obs_after.get("bot_pos", [float(ax), float(ay), float(az)])
        voxels = obs_after.get("voxels", [])
        deltas = self.ingest_voxels(bot_pos, voxels)

        rew = float(obs_after.get("reward", 0.0))
        self.total_reward += rew
        self.total_damage += float(obs_after.get("damage_dealt", 0.0))
        self.total_blocks_placed += int(obs_after.get("blocks_placed", 0))
        self.total_blocks_mined += int(obs_after.get("blocks_mined", 0))
        if bool(obs_after.get("passed", False)):
            self.passed = True

        surv = obs_after.get("survival")
        if isinstance(surv, dict):
            for it in surv.get("new_items", []) or []:
                if it not in self.items_discovered:
                    self.items_discovered.append(it)
            bname = surv.get("biome")
            if bname and bname not in self.biomes_visited:
                self.biomes_visited.append(bname)

        raw_frames = obs_after.get("tick_frames") or []
        rel_frames: List[Dict[str, Any]] = []
        for fr in raw_frames:
            b = list(fr["b"])
            b[0] = round(float(b[0]) - ax, 3)
            b[1] = round(float(b[1]) - ay, 3)
            b[2] = round(float(b[2]) - az, 3)
            rel_ents = []
            for e in fr.get("e", []):
                row = list(e)
                row[2] = round(float(row[2]) - ax, 3)
                row[3] = round(float(row[3]) - ay, 3)
                row[4] = round(float(row[4]) - az, 3)
                rel_ents.append(row)
            rel_frames.append({"b": b, "e": rel_ents})

        if not rel_frames:
            prop = obs_after.get("proprio24", [0.0] * 24)
            rel_frames.append(
                {
                    "b": [
                        round(float(bot_pos[0]) - ax, 3),
                        round(float(bot_pos[1]) - ay, 3),
                        round(float(bot_pos[2]) - az, 3),
                        round(float(prop[2]) * 180.0, 2),
                        round(float(prop[3]) * 90.0, 2),
                        round(float(prop[0]) * 20.0, 1),
                        int(round(float(prop[1]) * 20.0)),
                        0,
                        "",
                    ],
                    "e": [],
                }
            )

        radar_compact = []
        for row in obs_after.get("entities", []):
            if any(abs(float(v)) > 1e-4 for v in row):
                radar_compact.append([round(float(v), 3) for v in row])

        chunk_entry: Dict[str, Any] = {
            "t0": self.tick_cursor,
            "reward": round(rew, 4),
            "cum_reward": round(self.total_reward, 4),
            "value_v": round(float(value_v), 4),
            "tool_gate_prob": round(float(tool_gate_prob), 4),
            "top_tool": top_tool,
            "actions": _round_nested(actions_chunk, 3),
            "block_deltas": deltas,
            "voxels_rle": rle_encode_voxels(voxels),
            "radar": radar_compact,
            "ticks": rel_frames,
        }
        if thought:
            chunk_entry["thought"] = thought
        if slm_tool_call is not None:
            chunk_entry["slm_toolCall"] = slm_tool_call

        self.chunks.append(chunk_entry)
        self.tick_cursor += max(1, len(rel_frames))

    def to_payload(self, replay_id: str, category: str, outcome: str, title: str, summary: str) -> Dict[str, Any]:
        init_blocks_list = [
            [k[0], k[1], k[2], v]
            for k, v in sorted(self.initial_blocks.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0]))
        ]
        world_blocks_list = [
            [k[0], k[1], k[2], v]
            for k, v in sorted(self.world_blocks_map.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0]))
        ]
        return {
            "version": 2,
            "id": replay_id,
            "category": category,
            "outcome": outcome,
            "title": title,
            "summary": summary,
            "arena_type": self.arena_type,
            "mode": self.mode,
            "prompt": self.prompt,
            "passed": self.passed,
            "total_reward": round(self.total_reward, 4),
            "total_damage": round(self.total_damage, 2),
            "total_blocks_placed": self.total_blocks_placed,
            "total_blocks_mined": self.total_blocks_mined,
            "duration_ticks": self.tick_cursor,
            "chunk_size": 8,
            "anchor": list(self.anchor),
            "items_discovered": self.items_discovered,
            "biomes_visited": self.biomes_visited,
            "block_palette": self.block_palette,
            "world_blocks": world_blocks_list,
            "initial_blocks": init_blocks_list,
            "chunks": self.chunks,
            "thoughts_log": self.thoughts_log,
        }


class ReplayRecorder:
    """
    Collects episodes from Lockstep Gym or Survival and exports a clean,
    visitor-friendly showcase playlist (combat, parkour, survival) as .json.gz files.
    """

    def __init__(self, output_dir: Path, mode: str = "gym", max_chunks_per_episode: int = 120, policy_mode: str = "stochastic"):
        self.output_dir = Path(output_dir)
        self.mode = mode
        self.policy_mode = policy_mode
        self.max_chunks_per_episode = max_chunks_per_episode
        self.active: Dict[int, _EpisodeBuffer] = {}
        self.completed: List[_EpisodeBuffer] = []

    def start_episode(
        self,
        slot_id: int,
        obs: Dict[str, Any],
        prompt: str,
        tool_name: str = "engage_combat",
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> None:
        pos = obs.get("bot_pos", [0.0, 64.0, 0.0])
        anchor = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        buf = _EpisodeBuffer(
            slot_id=slot_id,
            arena_type=obs.get("arena_type", "open_world_survival" if self.mode == "survival" else "unknown"),
            mode=self.mode,
            prompt=prompt,
            anchor=anchor,
            tool_name=tool_name,
            snapshot=snapshot,
        )
        buf.ingest_voxels(pos, obs.get("voxels", []))
        self.active[slot_id] = buf

    def log_thought(
        self,
        slot_id: int,
        source: str,
        subgoal: str,
        thought: str,
        tool_call: Optional[Dict[str, Any]] = None,
        result: str = "",
    ) -> None:
        buf = self.active.get(slot_id)
        if buf is not None:
            buf.add_thought(
                tick=buf.tick_cursor,
                source=source,
                subgoal=subgoal,
                thought=thought,
                tool_call=tool_call,
                result=result,
            )

    def record_step(
        self,
        slot_id: int,
        obs_after: Dict[str, Any],
        actions_chunk: List[List[float]],
        value_v: float,
        tool_gate_prob: float,
        top_tool: str,
        thought: str = "",
        slm_tool_call: Optional[Dict[str, Any]] = None,
    ) -> None:
        buf = self.active.get(slot_id)
        if buf is None:
            return
        if len(buf.chunks) < self.max_chunks_per_episode:
            buf.record_chunk(
                obs_after=obs_after,
                actions_chunk=actions_chunk,
                value_v=value_v,
                tool_gate_prob=tool_gate_prob,
                top_tool=top_tool,
                thought=thought,
                slm_tool_call=slm_tool_call,
            )

    def needs_world_snapshot(self, slot_id: int, bot_pos: List[float], dist_thresh: float = 12.0) -> bool:
        buf = self.active.get(slot_id)
        return buf is not None and buf.needs_snapshot(bot_pos, dist_thresh=dist_thresh)

    def merge_world_snapshot(self, slot_id: int, snapshot: Dict[str, Any]) -> None:
        buf = self.active.get(slot_id)
        if buf is not None:
            buf.merge_world_snapshot(snapshot)

    def finish_episode(self, slot_id: int) -> None:
        buf = self.active.pop(slot_id, None)
        if buf is not None and len(buf.chunks) >= 3:
            self.completed.append(buf)

    def flush_active_as_completed(self) -> None:
        for slot_id in list(self.active.keys()):
            self.finish_episode(slot_id)

    def save_curated_playlist(self, max_per_category: int = 4) -> List[Dict[str, Any]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        selected: List[Tuple[str, _EpisodeBuffer]] = []

        if self.mode == "survival":
            # Prefer surface-biome episodes (not underwater ocean) with richer scenery & mining
            def _surv_rank(b: _EpisodeBuffer) -> float:
                land_bonus = 10.0 if any("ocean" not in bm and "river" not in bm for bm in b.biomes_visited) else 0.0
                tree_bonus = 8.0 if any("log" in p or "leaves" in p for p in b.block_palette) else 0.0
                return land_bonus + tree_bonus + b.total_blocks_mined * 1.5 + len(b.biomes_visited) * 2.0 + len(b.world_blocks_map) * 0.001

            ranked = sorted(self.completed, key=_surv_rank, reverse=True)
            for buf in ranked[: min(3, max_per_category)]:
                selected.append(("survival", buf))
        else:
            # Pick the best representative episode for each distinct arena (preferring wins!)
            arena_order = [
                "combat_zombie_skirmish",
                "combat_spider_swarm",
                "pvp_duel_melee",
                "combat_skeleton_duel",
                "combat_creeper_kiting",
                "agility_sky_parkour",
                "agility_ravine_bridge",
            ]
            for atype in arena_order:
                cands = [b for b in self.completed if b.arena_type == atype]
                if not cands:
                    continue
                wins = [b for b in cands if b.passed]
                cat = ARENA_META.get(atype, ("combat", atype, ""))[0]
                if wins:
                    best = max(wins, key=lambda b: (b.total_reward, b.total_damage))
                    selected.append((cat, best))
                else:
                    best = max(
                        cands,
                        key=lambda b: (b.total_blocks_placed * 5.0 + b.total_damage * 2.0 + b.total_reward + len(b.chunks) * 0.05),
                    )
                    selected.append((cat, best))

        manifest_path = self.output_dir / "manifest.json"
        existing_entries: List[Dict[str, Any]] = []
        if manifest_path.exists():
            try:
                old = json.loads(manifest_path.read_text(encoding="utf-8"))
                # Remove old files matching BOTH this mode AND this policy_mode so stochastic & deterministic coexist!
                for e in old.get("replays", []):
                    if e.get("mode") == self.mode and e.get("policy_mode", "stochastic") == self.policy_mode:
                        old_f = self.output_dir.parent / e.get("file", "")
                        if old_f.exists():
                            old_f.unlink(missing_ok=True)
                    else:
                        existing_entries.append(e)
            except Exception:
                existing_entries = []

        new_entries: List[Dict[str, Any]] = []
        surv_idx = 0
        pm_prefix = "det_" if self.policy_mode == "deterministic" else ""
        for cat, buf in selected:
            meta_cat, nice_name, short_desc = ARENA_META.get(buf.arena_type, (cat, buf.arena_type, ""))
            if cat == "survival":
                surv_idx += 1
                replay_id = f"{pm_prefix}survival_{surv_idx:02d}"
                biome_label = " & ".join(_nice_biome(b) for b in buf.biomes_visited[:2]) if buf.biomes_visited else "Overworld"
                title = f"{biome_label} Survival"
                outcome = "survival"
                summary = f"Autonomous exploration & mining ({buf.tick_cursor / 20.0:.0f}s) · {buf.total_blocks_mined} blocks mined"
            else:
                replay_id = f"{pm_prefix}{meta_cat}_{buf.arena_type}"
                title = nice_name
                outcome = "victory" if buf.passed else "attempt"
                if buf.passed:
                    summary = f"{short_desc} · Cleared in {buf.tick_cursor / 20.0:.1f}s"
                else:
                    summary = f"{short_desc} · {buf.tick_cursor / 20.0:.1f}s live run"

            fname = f"{replay_id}.json.gz"
            payload = buf.to_payload(replay_id, meta_cat, outcome, title, summary)
            payload["policy_mode"] = self.policy_mode
            gz_path = self.output_dir / fname
            raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            with gzip.open(gz_path, "wb", compresslevel=9) as gz:
                gz.write(raw_bytes)
            size_kb = round(gz_path.stat().st_size / 1024.0, 1)

            new_entries.append(
                {
                    "id": replay_id,
                    "category": meta_cat,
                    "outcome": outcome,
                    "mode": buf.mode,
                    "policy_mode": self.policy_mode,
                    "arena_type": buf.arena_type,
                    "title": title,
                    "summary": summary,
                    "passed": buf.passed,
                    "total_reward": round(buf.total_reward, 3),
                    "total_damage": round(buf.total_damage, 1),
                    "total_blocks_mined": buf.total_blocks_mined,
                    "total_blocks_placed": buf.total_blocks_placed,
                    "duration_ticks": buf.tick_cursor,
                    "thoughts_count": len(buf.thoughts_log),
                    "file": f"replays/{fname}",
                    "size_kb": size_kb,
                }
            )
            print(f"  [Replay] Saved {fname} ({size_kb:.1f} KB | {len(buf.world_blocks_map)} blocks | {buf.tick_cursor} ticks | {meta_cat}/{outcome})")

        # Order nicely: combat -> parkour -> survival
        cat_order = {"combat": 0, "parkour": 1, "survival": 2}
        all_entries = sorted(existing_entries + new_entries, key=lambda e: (cat_order.get(e.get("category", ""), 9), 0 if e.get("passed") else 1, e.get("title", "")))
        manifest = {
            "version": 2,
            "replays": all_entries,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[Replay] Wrote {manifest_path} ({len(all_entries)} total replays)")
        return new_entries
