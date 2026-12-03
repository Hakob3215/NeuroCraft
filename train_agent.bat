@echo off
title NEUROCRAFT v3: Continuous 3-Brain RL & Model Training Studio (RTX 5060)
cls
echo ===========================================================================
echo   NEUROCRAFT v3: 3-BRAIN REINFORCEMENT LEARNING ^& EVALUATION STUDIO
echo   - Brain 1: ~9.72M RecurrentMotorPolicy (20Hz Closed-Loop 1-Tick Control)
echo   - Brain 2: TacticalExecutive (Goal Compiler, Feasibility Gate, GUI Tools)
echo   - Brain 3: Qwen2.5-3B-Instruct 4-bit NF4 (Grounded Strategic Planner)
echo   - World  : Official Mojang Minecraft 1.20.4 server.jar (Real Physics)
echo ===========================================================================
echo.

set DISABLE_FAST_INTENT=true
set STRICT_LLM_BENCHMARK=true
set NEURAL_FORCE_LOCAL_SLM=true
set LLM_PROVIDER=local_gpu
set PYTHONUNBUFFERED=1

if not defined SLM_TEMPERATURE set SLM_TEMPERATURE=0.7
if not defined SLM_TOP_P set SLM_TOP_P=0.9
if not defined SLM_DO_SAMPLE set SLM_DO_SAMPLE=true
if not defined NEURAL_MOTOR_CONTROL set NEURAL_MOTOR_CONTROL=true
if not defined NEURAL_MOTOR_EXPLORE set NEURAL_MOTOR_EXPLORE=true

set "CONCURRENCY_ARG="
if defined CONCURRENCY (
    set "CONCURRENCY_ARG=--concurrency %CONCURRENCY%"
    echo [Config] Multi-Bot Concurrency configured via %%CONCURRENCY%%: %CONCURRENCY%
)

echo [1/3] Compiling TypeScript suite...
.\.runtime\node\node.exe .\node_modules\typescript\bin\tsc -p .\tsconfig.json
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Root TypeScript compilation failed!
    exit /b 1
)
.\.runtime\node\node.exe .\node_modules\typescript\bin\tsc -p .\minebench\tsconfig.json
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Minebench TypeScript compilation failed!
    exit /b 1
)

echo [2/3] Checking RTX 5060 Neural Daemon status (http://127.0.0.1:8765)...
curl.exe -s http://127.0.0.1:8765/health >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [Daemon] Starting RTX 5060 v3 Neural Daemon in background...
    start /B "" ".\neural_lab\.venv\Scripts\python.exe" ".\neural_lab\neural_daemon.py"
    echo [Daemon] Waiting for Brain 1 + Brain 3 to load into VRAM...
    for /L %%i in (1,1,45) do (
        curl.exe -s http://127.0.0.1:8765/health >nul 2>&1 && goto :daemon_ready
        ping 127.0.0.1 -n 2 >nul
    )
) else (
    echo [Daemon] RTX 5060 Neural Daemon is already resident in VRAM!
)
:daemon_ready

if "%1"=="--dragon-run" (
    echo [3/3] Launching Tier 3 Autonomous Vanilla Dragon Survival Run...
    echo.
    .\.runtime\node\node.exe .\minebench\dist\minebench\dragon_survival_run.js %*
) else (
    echo [3/3] Launching Continuous v3 MINEbench Training Loop...
    echo.
    .\.runtime\node\node.exe .\minebench\dist\minebench\train_loop.js %CONCURRENCY_ARG% %*
)

echo.
echo ===========================================================================
echo   Training Session Ended. Checkpoints saved to:
echo     - Brain 1 Motor: neural_lab\checkpoints\motor_policy_latest.pt
echo     - State Telemetry: minebench\results\training_state.json
echo ===========================================================================
exit /b 0
