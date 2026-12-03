@echo off
title NeuroCraft: Headless Fabric 1.20.4 Lockstep v3 Motor Trainer
echo ===========================================================================
echo   NEUROCRAFT v3: HEADLESS FABRIC 1.20.4 LOCKSTEP MOTOR TRAINER
echo   - Physics : Real Mojang 1.20.4 Server (Zero-Sleep Lockstep Mixin)
echo   - Policy  : ~9.72M RecurrentMotorPolicy (1-Tick BPTT PPO + Curriculum)
echo   - Examples:
echo       train_lockstep.bat --minutes 30
echo       train_lockstep.bat --arenas 16 --total-steps 16384 --rollout-steps 512
echo ===========================================================================
neural_lab\.venv\Scripts\python.exe neural_lab\train_lockstep_motor.py %*
