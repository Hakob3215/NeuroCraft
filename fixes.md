# NeuroCraft v3 Train-Audit-Fix Log (`2026-12-03`)

This log records every systemic defect, architectural fix, and verification run performed during Testing Mode before launching the bulk training run until `07:30 AM`.

---

## Baseline State
- Branch: `feat/v3-three-brain-refactor` (head `c159dea`)
- Workspace reset cleanly to v3 Loop 0 (`reset_agent.bat --no-pause`), old v2 checkpoints/results archived in `archive_v2_final/`.
- Hardware envelope: RTX 5060 Laptop GPU (`<= 6,144 MiB` VRAM ceiling).

---

## Probe 1A Audit & Fixes (Lockstep BC + Gym + Survival + Transfer)
1. **Offline BC Teacher `proprio20` & `target_rel_pos` Decoding Bug (`neural_lab/pretrain_motor_bc.py`)**
   - **Symptom:** Offline BC recorder completed 13/13 episodes with `episodes_passed: 0` even at `difficulty=0`.
   - **Root Cause:** `_teacher_policy_step` decoded yaw/pitch using `atan2(proprio20[2], proprio20[3])` and read `onGround` from `proprio20[6]` and `target_rel_pos` with `* 32.0`/`* 48.0` scales. In `StateEncoder.java` (`v3`), `proprio20[3]` is `mfYaw / PI`, `proprio20[4]` is `mfPitch / (PI/2)`, `proprio20[8]` is `onGround`, `target_rel_pos` uses `(16, 8, 16, 32)`, and `entities` uses `(32, 16, 32, 32)`.
   - **Fix:** Updated `_teacher_policy_step` in `neural_lab/pretrain_motor_bc.py` to decode `cur_yrot = 180.0 - prop[3] * 180.0`, `cur_xrot = -prop[4] * 90.0`, `on_ground = prop[8] > 0.5`, and exact `StateEncoder.java` scales.
2. **BPTT PPO Clip Fraction (`neural_lab/train_lockstep_motor.py`)**
   - **Symptom:** `clip_frac` reached `0.3177` at `lr=3e-4` during 1-tick BPTT PPO updates.
   - **Fix:** Reduced default `lr` from `3e-4` to `1.5e-4` for smoother policy ratio updates.

## Probe 1B Audit & Fixes (`server.jar` Iteration #1)
- **Telemetry:** Daemon booted at `2,049.9 MiB` VRAM (`Qwen/Qwen2.5-3B-Instruct` 4-bit NF4 + `RecurrentMotorPolicy`), 3 sharded workers + 3 DQN opponents + `NeuroAgent_Surv` completed 84/84 tasks in 24.3m (`20/84 = 23.8%` pass rate, `33.6/100` mean score, `2/12 = 16.7%` held-out), zero daemon or server gameplay errors.
3. **Stage-2 QLoRA Gate Non-JSON Stdout (`minebench/slm_trainer.py`, `minebench/train_loop.ts`)**
   - **Symptom:** `train_loop.ts` logged `SLM note: Unexpected token 'S', "[SLM Traine"... is not valid JSON` when `slm_trainer.py` exited early at the `< 500` Stage-2 trajectory gate.
   - **Fix:** Emitted `print(json.dumps(res))` on the final line of `slm_trainer.py` for `skipped_stage2_gate` / `skipped`, and updated `train_loop.ts` to parse it cleanly without marking `slmUpdated = true`.
4. **Checkpoint Log Label Mismatch (`minebench/train_loop.ts`)**
   - **Symptom:** Console summary printed `motor_policy_v3_latest.pt` / `motor_policy_v3_best.pt` instead of the canonical v3 filenames `motor_policy_latest.pt` / `motor_policy_best.pt`.
   - **Fix:** Updated log labels in `minebench/train_loop.ts` to match `motor_policy_latest.pt` and `motor_policy_best.pt`.

## Cycle 1 Lockstep Entropy & LR Tuning (`01:17 AM`)
5. **6-Head Summed Entropy Scaling & PPO LR (`neural_lab/train_lockstep_motor.py`)**
   - **Symptom:** Summed 6-head entropy drifted upward toward ~14.0–15.1 (uniform random) under `ent_coef=0.015`, while `lr=1.5e-4` kept `clip_frac` elevated.
   - **Fix:** Lowered `ent_coef` from `0.015` to `0.0025` and lowered default `lr` from `1.5e-4` to `7.5e-5` (function default and `--lr` CLI default) to keep entropy in the ~5–8 range and `clip_frac < 0.20`.

## Cycle 1 Survival Recipe Format Fix (`01:48 AM`)
6. **Recipe Ingredients List Parsing (`neural_lab/train_lockstep_survival.py`)**
   - **Symptom:** Cycle 1 `lockstep_survival` (`--live-slm`) crashed immediately with `AttributeError: 'list' object has no attribute 'items'` in `_compute_survival_affordances()` because `mc_recipes_1_20_4.json` stores `ingredients` as `[{"item": ..., "count": ...}]` rather than a `dict`.
   - **Fix:** Updated `_compute_survival_affordances()` to parse both `list[{item, count}]` and `dict` ingredient formats cleanly, so Cycle 2+ `lockstep_survival --live-slm` executes cleanly without interrupting Cycle 1 `server_agent`.

---

## Post-Run Demo & Combat Physics Audit Fixes (`11:15 AM`)
7. **Dashboard Cumulative Lockstep X-Axis & History Limit (`minebench/generate_training_graphs.ts`)**
   - **Symptom:** Panels 2A/2B snapped backwards diagonally at every per-run `total_steps` reset and `analyzeTrend` reported a fake negative slope while truncating at 2,000 rows.
   - **Fix:** Added `accumulateMonotonicSteps()` across appended JSONL runs (`cum_steps`) and raised the JSONL read limit to `20000`.
8. **Authentic Vanilla Single-Raycast Melee & Cooldown Reset (`LockstepBotActor.java`, `src/system2/vlaClient.ts`)**
   - **Symptom:** Legacy `dot > 0.65` (`99°`-wide cone, `3.4m` reach) + `target != null && scale >= 0.7f` gating allowed a `+50°/tick` helicopter spin-bot triggerbot in Lockstep that scored `30/30` on melee mobs while scoring `0/3` in real `server.jar` transfer eval.
   - **Fix:** Replaced `findMeleeTarget` / `findCrosshairMeleeTarget` with a single crosshair raycast clipped by solid blocks (`3.0m` vanilla survival reach + `+0.1m` entity pick radius) using `ProjectileUtil.getEntityHitResult` in Java and slab ray-AABB intersection in TS. Clicking `attack` now always swings and resets attack cooldown even on air whiffs or premature clicks.
9. **Replay Frame/Metric Accumulation & Turntable Budgets (`neural_lab/train_lockstep_motor.py`, `neural_lab/train_all.py`)**
   - **Symptom:** Videos were capped at `<= 0.8s` and missed mid-fight damage because `Replay8TickPacker` discarded ticks `0–6` of each 8-tick window and `_run_periodic_turntable_capture()` used v2 8-tick chunk step counts (`1024`/`512`) and Difficulty 0.
   - **Fix:** Accumulated all 8 `tick_frames`, `damage_dealt`, `blocks_placed`, `blocks_mined`, and `passed` flags in `Replay8TickPacker`; updated `_run_periodic_turntable_capture()` to clear stale staging replays, run `--total-steps 32768 / 8192 / 4096` at `--init-difficulty 2`.
10. **v3 Canonical Block Deltas & Telemetry Action Labels (`StateEncoder.java`, `LockstepBridge.java`, `TurntableRecorder.java`)**
    - **Symptom:** `TurntableRecorder.java` decoded block deltas using a legacy 0..24 semantic switch (turning unknown blocks into cobblestone), mislabeled `dig_block`/`drop_item`/`hotbar_slot`, and `LockstepBridge.captureTickFrame` checked `action[10]` instead of `action[9]` for mining flags.
    - **Fix:** Added `StateEncoder.mapCanonicalIdToBlockState()`, aligned `TurntableRecorder.actLabels` to v3's 12-action tuple, and corrected `action[9]` mining flag encoding.
11. **Lockstep Curriculum Persistence & `--bench-only` Guard (`neural_lab/train_lockstep_motor.py`)**
    - **Symptom:** Every `train_all.py` cycle reset curriculum difficulty to `0`, and `--bench-only` turntable captures overwrote `lockstep_motor_summary.json` / appended to `lockstep_history.jsonl`.
    - **Fix:** Defaulted `--init-difficulty -1` to resume per-arena difficulties from `lockstep_motor_summary.json` when loading `motor_policy_latest.pt`, guarded history/summary writes behind `if not bench_only:`, and reset exploited PPO artifacts back to `motor_policy_bc.pt`.
12. **Survival Sawtooth Reset, `Blocks Mined` Rate & `--bench-only` Guard (`neural_lab/train_lockstep_survival.py`, `minebench/generate_training_graphs.ts`)**
    - **Symptom:** Panel 3B showed repeated sawtooth drops to `0` across cycles and ended at `Blocks Mined: 12` because `train_lockstep_survival.py` logged per-process cumulative `blocks_mined_total` and `--bench-only` turntable captures appended to `lockstep_survival_history.jsonl` and overwrote `lockstep_survival_summary.json`.
    - **Fix:** Guarded `SURVIVAL_HISTORY_PATH`, `SURVIVAL_METRICS_PATH`, and `refresh_training_dashboard()` behind `if not bench_only:`; added `enrichSurvivalHistory()` in `generate_training_graphs.ts` to compute per-run trailing mining rate (`mined_per_10k` blocks / 10k ticks) and monotonic `cum_blocks_mined` / `cum_advancements` KPIs.
13. **Offline BC Teacher Yaw/Pitch Sign Inversion & Eye-Height Raycast Aim (`neural_lab/pretrain_motor_bc.py`)**
    - **Symptom:** `_teacher_policy_step` computed `desired_yrot - cur_yrot` and `desired_xrot - cur_xrot`, which are sign-inverted relative to `LockstepBotActor.applyMotorStepAndTick` (`newYRot = curYRot - dyaw`, `newXRot = curXRot - dpitch`), and aimed at target feet (`ey`) from `3.1m` without crosshair alignment gating.
    - **Fix:** Fixed delta signs to `cur_yrot - desired_yrot` and `cur_xrot - desired_xrot`, adjusted pitch target to `(ey + target_half_h) - 1.62`, tightened melee approach to `2.6m`, and gated teacher swings on `yaw_err <= 12°` & `pitch_err <= 12°`, raising BC teacher pass rate to **37/48 (77.1%)** under authentic single-raycast melee physics.
14. **Mod JAR Server Auto-Sync, ffmpeg Streaming Profile & Web Player Lazy Preloading (`build.gradle`, `train_lockstep_motor.py`, `TurntableRecorder.java`, `web_demo/index.html`, `web_demo/app.js`)**
    - **Symptom:** `gradle build` left `lockstep_sim/server/mods/neurocraft-lockstep-1.0.0.jar` stale (causing Lockstep to still run the legacy `99°` cone melee JAR), while the showcase `<video>` player loaded all 3 `1080p` `-maxrate 8M -g 40` streams concurrently and stalled mid-playback over GitHub Pages.
    - **Fix:** Added `syncModJarToServer` in `build.gradle` and `FabricLockstepEnv._sync_mod_jar()` in `train_lockstep_motor.py`; switched `TurntableRecorder.spawnEncoder` to `-crf 23 -maxrate 3M -bufsize 6M -g 20` (~3× smaller files, 1s keyframes); updated `web_demo/index.html` + `web_demo/app.js` to load only the active camera angle first, defer inactive angles until `canplaythrough`, and show `Buffering...` / `Switching view...` states cleanly.
15. **Spider-Proof Arena Wall Overhang & Full-Kill Win Guard (`ArenaManager.java`)**
    - **Symptom:** Spiders climbed the 4-block outer stone brick walls (`buildArenaWalls`), fell outside the `±14` arena box alive, and triggered false wins because `evaluateChunkAndUpdateDone` only checked `s.episodeKills > 0`.
    - **Fix:** Raised arena walls to `oy + 4` with a 1-block inward overhang lip at `oy + 4`, tracked `s.initialMobCount` across all combat arenas, and required `s.episodeKills >= s.initialMobCount` for `genuineWin`.
