@echo off
title NeuroCraft v3: Unified Cyclical Training Orchestrator
echo ===========================================================================
echo   NEUROCRAFT v3: UNIFIED 3-BRAIN CYCLICAL TRAINER
echo   - Lockstep Gym      : High-speed 1-tick BPTT PPO + Curriculum
echo   - Lockstep Survival : Open-world biomes, mining ^& advancement BPTT PPO
echo   - Server Agent      : Discrete full server.jar MINEbench + Brain 3 (NF4)
echo   - Examples:
echo       train_all.bat --agent-iters 1 --lockstep 2 --survival 3 --hours 6
echo       train_all.bat --agent-iters 0 --lockstep 2 --survival 3 --minutes 10
echo ===========================================================================
neural_lab\.venv\Scripts\python.exe neural_lab\train_all.py %*
