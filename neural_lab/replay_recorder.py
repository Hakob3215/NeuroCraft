"""
NeuroCraft Lightweight Replay Recorder (.json.gz)
=================================================
Records compact, gzipped 3D episode replays from Lockstep Gym & Lockstep Survival
for the static Three.js Web Demo & Audit Viewer (`web_demo/`).

Each replay stores:
  - anchor [ax, ay, az]: integer world origin so all coordinates stay near (0,0,0)
  - initial_blocks: [[x, y, z, semantic_id], ...] stitched from 15x15x15 observations
  - chunks: per-8-tick neural telemetry (actions, reward, Critic V(s), tool gate,
    RLE semantic voxels for X-Ray overlay, 16x12 entity radar, block_deltas,
    and 8 per-tick 20Hz physics frames with bot + nearby entity poses & creeper fuse)
  - thoughts_log: timestamped System 2 thoughts, subgoals, and slm_toolCall JSON
"""

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ARENA_TITLES: Dict[str, str] = {
    "combat_zombie_skirmish": "Zombie Skirmish",
    "combat_skeleton_duel": "Skeleton Duel",
    "combat_creeper_kiting": "Creeper Kiting",
    "combat_spider_swarm": "Spider Swarm",
    "pvp_duel_melee": "PvP Melee Duel",
    "agility_sky_parkour": "Sky Parkour",
    "agility_ravine_bridge": "Ravine Bridge",
    "open_world_survival": "Open-World Survival",
}

ZERO_PCT_AUDIT_ARENAS = {
    "combat_creeper_kiting",
    "agility_ravine_bridge",
    "combat_skeleton_duel",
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


class _EpisodeBuffer:
    def __init__(
        self,
        slot_id: int,
        arena_type: str,
        mode: str,
        prompt: str,
        anchor: Tuple[int, int, int],
        tool_name: str,
    ):
        self.slot_id = slot_id
        self.arena_type = arena_type
        self.mode = mode
        self.prompt = prompt
        self.anchor = anchor
        self.tool_name = tool_name

        # World-space (relative to anchor) block tracking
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

        # Seed initial System 2 thought at tick 0
        self.add_thought(
            tick=0,
            source="system2",
            subgoal=prompt,
            thought=f"Objective received: {prompt}",
            tool_call={"name": tool_name, "arguments": {"goal": arena_type}},
        )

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
        # Avoid back-to-back exact duplicate thoughts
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
        """
        Stitches 15x15x15 semantic voxels (dx=-7..7, dy=-3..11, dz=-7..7 around floor(bot_pos))
        into initial_blocks (first seen) and returns per-chunk block_deltas.
        """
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

        # Convert tick_frames to anchor-relative coordinates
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

        # Fallback if tick_frames wasn't sent: synthesize 1 keyframe from bot_pos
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

        # Compact non-zero entity radar rows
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

    def to_payload(self, replay_id: str, category: str, title: str, summary: str) -> Dict[str, Any]:
        init_blocks_list = [
            [k[0], k[1], k[2], v]
            for k, v in sorted(self.initial_blocks.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0]))
        ]
        return {
            "version": 1,
            "id": replay_id,
            "category": category,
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
            "initial_blocks": init_blocks_list,
            "chunks": self.chunks,
            "thoughts_log": self.thoughts_log,
        }


class ReplayRecorder:
    """
    Collects episodes from Lockstep Gym or Survival and curates a balanced
    Audit Playlist (top_wins, near_misses, failure_cases, survival) as .json.gz files.
    """

    def __init__(self, output_dir: Path, mode: str = "gym", max_chunks_per_episode: int = 120):
        self.output_dir = Path(output_dir)
        self.mode = mode
        self.max_chunks_per_episode = max_chunks_per_episode
        self.active: Dict[int, _EpisodeBuffer] = {}
        self.completed: List[_EpisodeBuffer] = []

    def start_episode(
        self,
        slot_id: int,
        obs: Dict[str, Any],
        prompt: str,
        tool_name: str = "engage_combat",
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

    def finish_episode(self, slot_id: int) -> None:
        buf = self.active.pop(slot_id, None)
        if buf is not None and len(buf.chunks) >= 3:
            self.completed.append(buf)

    def flush_active_as_completed(self) -> None:
        for slot_id in list(self.active.keys()):
            self.finish_episode(slot_id)

    def save_curated_playlist(self, max_per_category: int = 4) -> List[Dict[str, Any]]:
        """
        Selects the most informative episodes for each Audit Playlist category,
        writes compact .json.gz files, and merges into manifest.json.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        selected: List[Tuple[str, _EpisodeBuffer]] = []

        if self.mode == "survival":
            # Rank survival episodes by (items_discovered + blocks_mined/20 + total_reward)
            ranked = sorted(
                self.completed,
                key=lambda b: (len(b.items_discovered) * 3.0 + b.total_blocks_mined * 0.2 + b.total_reward),
                reverse=True,
            )
            for buf in ranked[: min(3, max_per_category)]:
                selected.append(("survival", buf))
        else:
            wins = [b for b in self.completed if b.passed]
            losses = [b for b in self.completed if not b.passed]

            # 1. Top Wins — prioritize diverse arenas, highest reward
            wins_sorted = sorted(wins, key=lambda b: (b.total_reward, b.total_damage), reverse=True)
            seen_win_arenas = set()
            win_picks: List[_EpisodeBuffer] = []
            for b in wins_sorted:
                if b.arena_type not in seen_win_arenas:
                    win_picks.append(b)
                    seen_win_arenas.add(b.arena_type)
                    if len(win_picks) >= max_per_category:
                        break
            for b in wins_sorted:
                if len(win_picks) >= max_per_category:
                    break
                if b not in win_picks:
                    win_picks.append(b)
            for b in win_picks:
                selected.append(("top_wins", b))

            # 2. 0% Failure Cases — audit creeper, ravine_bridge, skeleton
            audit_picks: List[_EpisodeBuffer] = []
            for target_arena in ("combat_creeper_kiting", "agility_ravine_bridge", "combat_skeleton_duel"):
                cands = [b for b in losses if b.arena_type == target_arena]
                if cands:
                    # Pick the most interesting (most blocks placed / damage / duration)
                    best = max(cands, key=lambda b: (b.total_blocks_placed * 5.0 + b.total_damage + b.total_reward + len(b.chunks) * 0.05))
                    audit_picks.append(best)
            for b in audit_picks[:max_per_category]:
                selected.append(("failure_cases", b))

            # 3. Near Misses — non-audit losses with highest damage/progress
            picked_set = set(win_picks) | set(audit_picks)
            near_cands = [b for b in losses if b not in picked_set]
            near_sorted = sorted(
                near_cands,
                key=lambda b: (b.total_damage * 2.0 + b.total_blocks_placed * 3.0 + b.total_reward),
                reverse=True,
            )
            seen_near_arenas = set()
            near_picks: List[_EpisodeBuffer] = []
            for b in near_sorted:
                if b.arena_type not in seen_near_arenas:
                    near_picks.append(b)
                    seen_near_arenas.add(b.arena_type)
                    if len(near_picks) >= min(3, max_per_category):
                        break
            for b in near_picks:
                selected.append(("near_misses", b))

        # Load existing manifest to preserve other mode's entries
        manifest_path = self.output_dir / "manifest.json"
        existing_entries: List[Dict[str, Any]] = []
        if manifest_path.exists():
            try:
                old = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing_entries = [e for e in old.get("replays", []) if e.get("mode") != self.mode]
            except Exception:
                existing_entries = []

        new_entries: List[Dict[str, Any]] = []
        cat_counts: Dict[str, int] = {}
        for cat, buf in selected:
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            idx = cat_counts[cat]
            replay_id = f"{cat}_{buf.arena_type}_{idx:02d}"
            fname = f"{replay_id}.json.gz"
            nice_arena = ARENA_TITLES.get(buf.arena_type, buf.arena_type)
            if cat == "top_wins":
                title = f"{nice_arena} — Win #{idx}"
                summary = f"Passed in {buf.tick_cursor} ticks ({buf.tick_cursor/20.0:.1f}s) | Reward {buf.total_reward:+.2f} | Dmg {buf.total_damage:.1f}"
            elif cat == "failure_cases":
                title = f"{nice_arena} — 0% Audit"
                summary = f"Audit failure ({buf.tick_cursor} ticks) | Reward {buf.total_reward:+.2f} | Dmg {buf.total_damage:.1f} | Placed {buf.total_blocks_placed}"
            elif cat == "near_misses":
                title = f"{nice_arena} — Near Miss"
                summary = f"Close attempt ({buf.tick_cursor} ticks) | Reward {buf.total_reward:+.2f} | Dmg {buf.total_damage:.1f}"
            else:
                items_str = ", ".join(buf.items_discovered[:4]) if buf.items_discovered else "exploring"
                title = f"Open-World Survival #{idx}"
                summary = f"{buf.tick_cursor} ticks ({buf.tick_cursor/20.0:.1f}s) | Mined {buf.total_blocks_mined} | Items: {items_str}"

            payload = buf.to_payload(replay_id, cat, title, summary)
            gz_path = self.output_dir / fname
            raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            with gzip.open(gz_path, "wb", compresslevel=9) as gz:
                gz.write(raw_bytes)
            size_kb = round(gz_path.stat().st_size / 1024.0, 1)

            new_entries.append(
                {
                    "id": replay_id,
                    "category": cat,
                    "mode": buf.mode,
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
            print(f"  [Replay] Saved {fname} ({size_kb:.1f} KB | {buf.tick_cursor} ticks | {cat})")

        all_entries = existing_entries + new_entries
        manifest = {
            "version": 1,
            "replays": all_entries,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[Replay] Wrote {manifest_path} ({len(all_entries)} total replays)")
        return new_entries
