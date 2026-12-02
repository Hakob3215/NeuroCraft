@echo off
title NeuroCraft: Unified Cyclical Training Orchestrator
echo ===========================================================================
echo   NEUROCRAFT: UNIFIED CYCLICAL MULTI-TRACK TRAINER
echo   - Lockstep Gym      : High-speed combat, PvP ^& agility PPO
echo   - Lockstep Survival : Normal-terrain biomes, mining ^& advancement PPO
echo   - Server Agent      : Discrete full server.jar MINEbench + SLM QLoRA
echo   - Examples:
echo       train_all.bat --agent-iters 1 --lockstep 2 --survival 3 --hours 6
echo       train_all.bat --agent-iters 1 --lockstep 2 --survival 3 --until 08:00
echo ===========================================================================
neural_lab\.venv\Scripts\python.exe neural_lab\train_all.py %*
