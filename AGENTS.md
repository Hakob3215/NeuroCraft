# NeuroCraft Autonomous Agent Workspace Rules & Execution Standards

This file defines the mandatory operational directives, benchmark standards, architecture specifications, and runtime protocols for the **NeuroCraft** Minecraft AI agent project. All agents operating in this workspace must adhere to these rules without exception.

---

## 1. Foundational Philosophy: The Bitter Lesson

All development, training, and benchmarking in NeuroCraft are governed by Richard Sutton's principle **The Bitter Lesson**:
> *"The biggest lesson that can be read from 70 years of AI research is that general methods that leverage computation are ultimately the most effective, by a large margin... Human knowledge and procedural shortcuts always get washed away by compute."*

### Core Directives:
1. **Never "Solve It for the Model"**: If training results or benchmark scores drop, never inject procedural shortcuts, regex pattern routers, synthetic state machines, or hand-coded safety nets to artificially boost scores.
2. **Embrace Exploratory Failure**: If something *can* be learned through more training iterations, cleaner loss functions, and grounded reinforcement learning, it *must* be learned that way.
3. **The 500-Iteration Maturation Curve**:
   - **Iterations 1–50 (Exploratory Fumbling & Grounding Phase)**: Raw unassisted exploration (`SLM_TEMPERATURE=0.7`, `SLM_TOP_P=0.9`, `SLM_DO_SAMPLE=true`, `allowAutoPrereqs=false`). Expect low pass rates (~15–30%), prerequisite DAG misses, and clumsy motor attempts while the agent discovers basic affordances, gathers early successes into the Stratified Task Gold Bank, and fills 3D transition buffers. This fumbling phase is the natural progression of reinforcement learning, **not a system defect**.
   - **Iterations 51–200 (Getting Its Footing — "Kinda Good" Ramp)**: As verified trajectories and real 3D semantic voxel/entity transitions accumulate, QLoRA adapters, the 211.4M Multi-Modal Action Transformer, and PPO reflex gradients gain traction. The agent reliably chains multi-step crafting DAGs (`oak_log` $\to$ `oak_planks` $\to$ `crafting_table` $\to$ `stick` $\to$ `pickaxe`), wins standard combat encounters, and unlocks early open-world survival advancements.
   - **Iterations 201–400 (Accelerated Multi-Domain Competence — "Wow" Phase)**: Strong multi-step error recovery, tool durability preservation, smooth 20Hz motor kiting/parkour, and deep tech-tree progression (Iron & Diamond tiers) across both the standardized testbench and the persistent open-world survival campaign.
   - **Iterations 401–500+ (Emergent Generalist Mastery)**: High, well-rounded competence across all gameplay domains, long-horizon survival campaign goals (Nether fortress, Stronghold triangulation, Wither, Beacon, Ender Dragon), and tight neural coordination between System 2 and the 211.4M Multi-Modal Motor Head.

---

## 2. The Unified v3 Three-Brain Architecture: Grounded Brain 3, Brain 2 Executive & ~9.72M Brain 1 Motor Policy

NeuroCraft v3 strictly separates cognitive, tactical, and sensorimotor timescales behind a **frozen, stationary goal interface** inside an RTX 5060 `<= 6.0 GB` VRAM envelope (~2.0 GB actual active footprint):

```
Macro Goal + Non-Blind World State + Structured Spatial Memory + Recipe Book (MC 1.20.4)
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  BRAIN 3: Strategic Planner (Event-Driven, ~0.05–0.2 Hz)                               │
│   • Qwen/Qwen2.5-3B-Instruct 4-bit NF4 (auto fallback: Qwen2.5-Coder-1.5B BF16)        │
│   • Frozen in Stage 1; Stage-2 offline GRPO/DPO QLoRA gated (--min-trajectories 500)   │
│   • Emits structured SubGoalSpec + optional MCP toolCall (no raw latent_h vectors!)    │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ SubGoalSpec + Combinatorial GUI Checks
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  BRAIN 2: Tactical Executive (`src/system2/tacticalExecutive.ts`, ~1–2 Hz)             │
│   • Compiles SubGoalSpec -> Frozen GoalSpec + `matches_target_block` channel           │
│   • Executes atomic GUI MCP tools (`craft_item`, `smelt_item`, `equip`, `manage_chest`,│
│     read-only `lookup_recipe`) strictly with `allowAutoPrereqs = false`                │
│   • Queries Brain 1 SayCan feasibility V(s, g) / P(success); tracks stalls & hazards   │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ Frozen Goal Conditioning [28] (Stationary)
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  BRAIN 1: Unified Recurrent 20Hz Motor Policy (`neural_lab/motor_policy.py`, ~9.72M)   │
│   • Replaces legacy 211.4M ActionHead + 1.1M VoxelReflexPolicy + ReflexEngine overrides│
│   • 15×15×15 full MC 1.20.4 Registry (1,088 vocab -> 16-d emb + 6 affordance channels) │
│   • Top-16 360° Entity Radar [16, 12] + 20-dim Egocentric Proprioception               │
│   • 2-layer Cross-Attention + 2-layer GRU (hidden=512) -> 1-Tick (50ms) Closed-Loop    │
│   • Mu-law yaw (21 bins) / pitch (15 bins) + factorized actions + Critic V & Feas head │
└───────────────────┬───────────────────────────────────────────┬────────────────────────┘
                    │ Combinatorial GUI / Recipe Math           │ Pure 20Hz Control
                    ▼                                           ▼
        ┌──────────────────────────┐                ┌──────────────────────────┐
        │     MCP TOOL LAYER       │                │   HEADLESS / LIVE SIM    │
        │  - Recipe Book Lookup    │                │  - 1-Tick BPTT PPO + BC  │
        │  - 3x3 Crafting & Smelt  │                │  - Lockstep Gym/Survival │
        │  - Chest & Slot Swaps    │                │  - Mineflayer 1.20.4     │
        └──────────────────────────┘                └──────────────────────────┘
```

### 1. Non-Blind Grounded Presence & Frozen Interface
- **Brain 3 Grounded Presence (`llmClient.ts`, `metaAgent.ts`, `memoryStore.ts`, `recipeBook.ts`, `botController.ts`)**: Excludes only bulk terrain (`stone`, `dirt`, `sand`, `deepslate`, `netherrack`, leaves) while always surfacing the active target block so pumpkins, spawners, chests, portals, ores, and entities are never hidden. `EpisodicMemoryStore` persists structured spatial POIs (`chests`, `workstations`, `oreVeins`, `homeOrPortals`, `deathLocations`, `recentFailedSubGoals`), and `lookup_recipe` grounds exact MC 1.20.4 crafting/smelting formulas (`mc_recipes_1_20_4.json`).
- **Parity Across Lockstep & Live Server (`StateEncoder.java` <-> `vlaClient.ts`)**: Both encoders emit identical base64 `uint16[3375]` canonical block IDs (`mc_1_20_4_vocab.json`, 1,058 MC 1.20.4 blocks), `proprio20`, 16-slot `entities`, and stationary frozen `goal_spec` (`skill_type`, `target_rel_pos`, `target_id`, `target_block_id`). On GPU, 5 static physical affordance channels + dynamic `matches_target_block` (`voxel_ids == target_block_id`) give Brain 1 zero-shot awareness of any target block.
- **No Procedural Crutches (`allowAutoPrereqs = false`)**: The execution layer must never silently auto-craft sub-ingredients (planks, sticks, crafting tables) or inject runtime heuristic steering overrides solving gameplay for Brain 1. `ReflexEngine` is strictly read-only hazard telemetry.

### 2. Closed-Loop 1-Tick Control, Offline BC & Curriculum RL
- **Single Motor Brain**: `RecurrentMotorPolicy` (~9.72M parameters) owns 100% of 20Hz physical control at 1-tick closed-loop resolution with GRU episodic working memory, mu-law categorical camera bins, SayCan feasibility estimation, and truncated BPTT PPO (`seq_len=16`, `pretrain_motor_bc.py` offline cold-start BC, and per-arena `0->3` curriculum).

---

## 3. Mandatory Benchmark & Runtime Flags

To guarantee that benchmarks measure genuine neural capabilities and explore multi-step trajectories natively rather than hitting deterministic greedy traps, the following environment flags must remain active:

```cmd
set DISABLE_FAST_INTENT=true
set STRICT_LLM_BENCHMARK=true
set NEURAL_FORCE_LOCAL_SLM=true
set LLM_PROVIDER=local_gpu
set SLM_TEMPERATURE=0.7
set SLM_TOP_P=0.9
set SLM_DO_SAMPLE=true
```

- `DISABLE_FAST_INTENT=true`: Completely disables regex intent interception so the SLM parses all prompts.
- `STRICT_LLM_BENCHMARK=true`: Disables heuristic fallback state machines on JSON parse failures.
- `NEURAL_FORCE_LOCAL_SLM=true`: Routes System 2 inference to the local RTX 5060 GPU daemon.
- `SLM_TEMPERATURE=0.7`, `SLM_TOP_P=0.9`, `SLM_DO_SAMPLE=true`: Enables stochastic RL policy exploration rather than argmax mode collapse.

---

## 4. Definition & Requirements for a "Full Run" (Dual-Track Training & Telemetry)

Whenever the user instructs to perform a **"full run"**, **"full benchmark"**, or **"full training run"**:

### Mandatory Dual-Tier & Dual-Track Execution
Never substitute a single-step policy probe or abbreviated shortcut for a full run unless the user explicitly asks for a "smoke test" or "quick check". Every full run must execute both brain tiers against real Mojang `server.jar` 1.20.4 physics across **both training tracks**:

1. **Track A — Standardized MINEbench Sharded Workers (`NeuroAgent_1..3`, $\Delta X = 4,000$)**:
   - Executes curated + Omniscience tasks across Agility/Parkour, Architecture/3D, Tactical Combat, Homesteading/Affordances, Crafting & Tech DAGs, Puzzles/Tooling, and Multiplayer Sparring.
2. **Track B — Persistent Open-World Survival Worker (`NeuroAgent_Surv` at `(20000, 100, 20000)`)**:
   - Runs persistently alongside Track A without resetting world state between iterations, pursuing long-horizon `SURVIVAL_CAMPAIGN_GOALS` (Ender Dragon, Wither, Beacon, Ocean Monument Sponges, Trail Ruins/Ancient City, Iron/Diamond progression) anchored by Vanilla Minecraft Advancements.
3. **Decomposed 4-Panel Dashboard (`generate_training_graphs.ts`)**:
   - Reports outcomes cleanly without muddying metrics: (1) Standardized Exam Over Time, (2) Per-Domain Pass Rate Grouped Bars at Time Increments $t$, (3) Open-World Survival Tech Tier & Advancements, and (4) System 2 SLM Loss + System 1 ACT Aim Error.

---

## 5. Autonomous Runner & Graceful Shutdown Protocol

### Command
```cmd
train_agent.bat
```
or
```bash
node .runtime/node/node.exe minebench/dist/minebench/train_loop.js
```

To reset all replay buffers, checkpoints, and metrics cleanly back to Loop 0:
```cmd
reset_agent.bat
```

### Mandatory Graceful Shutdown Standards (`Ctrl+C` / `SIGINT` / `SIGTERM`)
Any script running continuous loops must handle interruption cleanly and without data loss:
1. **Atomic State Flushing**: Flush `training_state.json`, `grpo_verified_trajectories.jsonl`, and scorecard/dashboard artifacts immediately without truncation.
2. **Clean Bot Disconnect**: Send `disconnect.quitting` packets for all connected worker bots.
3. **Headless Server Teardown**: Issue `/stop` to `server.jar` and wait for clean exit.
4. **VRAM & Port Safety**: Release CUDA memory, ensure ports `25575` (Minecraft) and `8765` (VLA Daemon) are completely free, and leave zero orphaned `node.exe`, `python.exe`, or `java.exe` processes.

---

## 6. Hardware & Memory Envelope (RTX 5060 Laptop GPU, 8GB)

- **VRAM Ceiling**: Strictly never allocate more than **6.0 GB (6,144 MiB)** of VRAM. Active inference keeps at least **4.0 GB of headroom** (`Qwen/Qwen2.5-3B-Instruct` 4-bit NF4 + `RecurrentMotorPolicy` ~9.72M FP32 = **~2.01–2.06 GB** total allocated/peak VRAM).
- **Clean Training Offload & Hot-Reload**: During offline BPTT PPO or Stage-2 gated QLoRA backpropagation (`--min-trajectories 500`), send `POST /pause_brain3` (alias `/pause_slm`) to free Brain 3 & offload Brain 1 off CUDA, then reload updated `motor_policy` + Brain 3 cleanly with `POST /reload_models` (alias `/reload_adapter`).
- **Zero-Disk-Bloat Checkpoints**: Keep only `motor_policy_latest.pt`, `motor_policy_best.pt`, `motor_policy_bc.pt`, and optional Stage-2 LoRA adapters.

---

## 7. Official Minecraft Server Scoreboard Telemetry Standards

The following 12 vanilla scoreboard objectives must remain registered during live testing so `train_loop.ts` logs verifiable server ground truth chronologically to `latest.log`:

1. `deaths` (`deathCount`)
2. `mob_kills` (`totalKillCount`, displayed on sidebar)
3. `dmg_dealt` (`minecraft.custom:minecraft.damage_dealt`)
4. `dmg_taken` (`minecraft.custom:minecraft.damage_taken`)
5. `dmg_blocked` (`minecraft.custom:minecraft.damage_blocked_by_shield`)
6. `sprint_cm` (`minecraft.custom:minecraft.sprint_one_cm`)
7. `jump_cnt` (`minecraft.custom:minecraft.jump`)
8. `mine_log` (`minecraft.mined:minecraft.oak_log`)
9. `mine_stone` (`minecraft.mined:minecraft.stone`)
10. `mine_iron` (`minecraft.mined:minecraft.iron_ore`)
11. `craft_bench` (`minecraft.crafted:minecraft.crafting_table`)
12. `craft_pick` (`minecraft.crafted:minecraft.stone_pickaxe`)

---

## 8. Two-Phase Operational Lifecycle: Testing Mode vs. Long-Term Training Mode

### Phase 1: Testing Mode (Iterative Architectural Audit & Wipe Loop)
1. Execute 1–2 iterations (`--iterations 1` or `--iterations 2`).
2. Launch a dedicated Architecture Auditor subagent to inspect **ARCHITECTURE and BENCHMARK SUITE** defects across `src/`, `minebench/`, `neural_lab/`, and `minebench/server/logs/latest.log`.
   - **Mandatory Directive**: The auditor must NOT complain about low early scores (expected during Iterations 1–50 of the 500-Iteration Maturation Curve). Focus solely on systemic perception blind spots, entity filter bugs, server/packet failures, broken DAG prerequisites, or invalid evaluator conditions.
3. Filter recommendations against **The Bitter Lesson** (never add auto-crafting crutches or regex routers), implement verified fixes, compile cleanly, wipe probe logs via `reset_agent.bat`, and re-probe until clean.

### Phase 2: Long-Term Training Mode (Sustained Maturation Toward 500+ Iterations)
- Once the architecture is certified sound, transition to continuous multi-hour or overnight runs across the **500-Iteration Maturation Curve**, landing atomically on completion or deadline with synchronized dashboard visuals.
