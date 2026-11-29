@echo off
title NeuroCraft: Headless Fabric 1.20.4 Lockstep Bulk Motor Trainer
echo ===========================================================================
echo   NEUROCRAFT: HEADLESS FABRIC 1.20.4 LOCKSTEP BULK MOTOR TRAINER
echo   - Physics : Real Mojang 1.20.4 Server (Zero-Sleep Lockstep Mixin)
echo   - Policy  : 211.4M Multi-Modal ActionHead (Batched RTX 5060 Clipped PPO)
echo ===========================================================================
neural_lab\.venv\Scripts\python.exe neural_lab\train_lockstep_motor.py %*
