@echo off
title NeuroCraft: Headless Fabric 1.20.4 Lockstep Open-World Survival Trainer
echo ===========================================================================
echo   NEUROCRAFT: FABRIC 1.20.4 LOCKSTEP OPEN-WORLD SURVIVAL TRAINER
echo   - World   : Real Normal Terrain (Nether, Structures, Biomes, Advancements)
echo   - Horizon : Progress-based (Death / Dragon / 4000-chunk Stall Guard)
echo   - Policy  : 211.4M Multi-Modal ActionHead + Optional 4-bit System 2 SLM
echo   - Example : train_lockstep_survival.bat --bots 8 --minutes 5
echo ===========================================================================
neural_lab\.venv\Scripts\python.exe neural_lab\train_lockstep_survival.py %*
