@echo off
setlocal EnableDelayedExpansion
title NeuroCraft v3 - Full Agent ^& Training Loop Reset (Factory Loop 0)

cd /d "%~dp0"

echo ======================================================================
echo   NEUROCRAFT v3: Full Agent, Replay Buffer ^& Checkpoint Reset (Loop 0)
echo ======================================================================
echo.

if exist "data\synthesized_skills\*.js" (
    echo [Reset] Deleting synthesized MCP skills in data\synthesized_skills\...
    del /q "data\synthesized_skills\*.js"
)
if exist "data\synthesized_registry.json" del /q "data\synthesized_registry.json"
if exist "data\episodic_memory.json" del /q "data\episodic_memory.json"
if exist "data\episodic_memory.json.spatial.json" del /q "data\episodic_memory.json.spatial.json"
if exist "logs\*.log" del /q "logs\*.log"

echo [Reset] Clearing replay buffers and metrics in minebench\results\ ^& neural_lab\results\...
if exist "minebench\results\rl_replay_buffer.jsonl" del /q "minebench\results\rl_replay_buffer.jsonl"
if exist "minebench\results\real_rl_transitions.jsonl" del /q "minebench\results\real_rl_transitions.jsonl"
if exist "minebench\results\real_motor_chunks.jsonl" del /q "minebench\results\real_motor_chunks.jsonl"
if exist "minebench\results\dpo_pairs.jsonl" del /q "minebench\results\dpo_pairs.jsonl"
if exist "minebench\results\dragon_survival_telemetry.json" del /q "minebench\results\dragon_survival_telemetry.json"
if exist "minebench\results\slm_training_metrics.json" del /q "minebench\results\slm_training_metrics.json"
if exist "minebench\results\rl_training_metrics.json" del /q "minebench\results\rl_training_metrics.json"
if exist "neural_lab\results\lockstep_motor_summary.json" del /q "neural_lab\results\lockstep_motor_summary.json"
if exist "neural_lab\results\lockstep_survival_summary.json" del /q "neural_lab\results\lockstep_survival_summary.json"
if exist "neural_lab\results\lockstep_history.jsonl" del /q "neural_lab\results\lockstep_history.jsonl"
if exist "neural_lab\results\lockstep_survival_history.jsonl" del /q "neural_lab\results\lockstep_survival_history.jsonl"
if exist "neural_lab\results\motor_gold_v3.pt" del /q "neural_lab\results\motor_gold_v3.pt"

echo [Reset] Clearing stale Open-World Survival chunks in minebench\server\world\...
if exist "minebench\server\world" rmdir /s /q "minebench\server\world"

echo [Reset] Clearing v3/legacy checkpoints in neural_lab\checkpoints\...
if exist "neural_lab\checkpoints\motor_policy_latest.pt" del /q "neural_lab\checkpoints\motor_policy_latest.pt"
if exist "neural_lab\checkpoints\motor_policy_best.pt" del /q "neural_lab\checkpoints\motor_policy_best.pt"
if exist "neural_lab\checkpoints\motor_policy_bc.pt" del /q "neural_lab\checkpoints\motor_policy_bc.pt"
if exist "neural_lab\checkpoints\slm_minecraft_savant_latest" rmdir /s /q "neural_lab\checkpoints\slm_minecraft_savant_latest"
if exist "neural_lab\checkpoints\slm_minecraft_savant_best" rmdir /s /q "neural_lab\checkpoints\slm_minecraft_savant_best"
for /d %%D in ("neural_lab\checkpoints\slm_minecraft_savant_loop*") do rmdir /s /q "%%D"

echo [Reset] Resetting minebench\results\training_state.json to Loop 0...
set "PYTHON_EXE=python"
if exist "neural_lab\.venv\Scripts\python.exe" set "PYTHON_EXE=neural_lab\.venv\Scripts\python.exe"
"%PYTHON_EXE%" -c "import json, datetime; json.dump({'sessionCount': 0, 'currentIteration': 0, 'totalEpisodesPlayed': 0, 'bestPassRate': 0.0, 'bestMeanScore': 0.0, 'bestIteration': 0, 'latestMeanScore': 0.0, 'latestPassRate': 0.0, 'latestReward': 0.0, 'lastSavedAt': datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z'), 'latestCheckpoint': 'motor_policy_latest.pt', 'bestCheckpoint': 'motor_policy_best.pt', 'history': []}, open('minebench/results/training_state.json', 'w', encoding='utf-8'), indent=2)"

echo [Reset] Regenerating clean DAG-aligned gold curriculum into grpo_verified_trajectories.jsonl...
"%PYTHON_EXE%" "minebench\generate_gold_dataset.py"

if exist ".runtime\node\node.exe" (
    echo [Reset] Rebuilding root and minebench TypeScript source...
    ".runtime\node\node.exe" "node_modules\typescript\bin\tsc" -p "tsconfig.json"
    ".runtime\node\node.exe" "node_modules\typescript\bin\tsc" -p "minebench\tsconfig.json"
    echo [Reset] Refreshing Loop 0 telemetry dashboard...
    ".runtime\node\node.exe" "minebench\dist\minebench\generate_training_graphs.js"
)

echo.
echo ======================================================================
echo  [DONE] NeuroCraft v3 has been wiped clean to Loop 0 factory defaults!
echo ======================================================================
echo.
if "%1"=="--no-pause" goto :eof
pause
