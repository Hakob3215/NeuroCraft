@echo off
title NeuroCraft: Headless Fabric 1.20.4 Lockstep v3 Open-World Survival Trainer
echo ===========================================================================
echo   NEUROCRAFT v3: FABRIC 1.20.4 LOCKSTEP OPEN-WORLD SURVIVAL TRAINER
echo   - World   : Real Normal Terrain (Nether, Structures, Biomes, Advancements)
echo   - Policy  : ~9.72M RecurrentMotorPolicy + Optional Frozen Brain 3 (NF4)
echo   - Example : train_lockstep_survival.bat --bots 8 --minutes 5 --live-brain3
echo ===========================================================================
neural_lab\.venv\Scripts\python.exe neural_lab\train_lockstep_survival.py %*
