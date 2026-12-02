# NeuroCraft — Static 3D Replay & Audit Viewer (`web_demo/`)

**Live Demo:** https://hakob3215.github.io/NeuroCraft/

Zero-backend Three.js replay viewer for inspecting NeuroCraft's System 2 (`Qwen2.5-Coder-1.5B`) thoughts and System 1 (`211.4M` Multi-Modal Action Transformer) 20Hz motor trajectories directly in the browser or on GitHub Pages.

## Features
- **Audit Playlist**: Curated `.json.gz` episodes grouped into **Top Wins**, **Near Misses**, **0% Failure Audits** (`creeper_kiting`, `ravine_bridge`, `skeleton_duel`), and **Open-World Survival**.
- **Bot "Thoughts" Timeline**: Synchronized System 2 subgoal, reasoning, `slm_toolCall` JSON, and System 1 event stream (click any thought to jump to that tick).
- **Camera Modes**: **Free-Cam** (OrbitControls), **Follow**, and first-person **Bot POV** with crosshair.
- **X-Ray Overlay**: Toggle **Aim Vector**, **15×15×15 Semantic Voxel Grid** (exact 32-class blocks seen by System 1), and **Entity Radar** lock-on lines.
- **Playback Controls**: Timeline scrubbing, `Space` play/pause, `←`/`→` single-tick stepping, and slow-mo (`0.1×` – `2×`).

## View Locally
```bash
python -m http.server -d web_demo 8080
```
Then open `http://localhost:8080`.

## Record Fresh Replays (`--record-replays`)
```bash
# Lockstep 7-Arena Gym (Top Wins, Near Misses, 0% Failure Audits)
.\neural_lab\.venv\Scripts\python.exe neural_lab\train_lockstep_motor.py --arenas 14 --total-chunks 3072 --bench-only --record-replays web_demo\replays

# Lockstep Open-World Survival (with live System 2 thoughts & toolCalls)
.\neural_lab\.venv\Scripts\python.exe neural_lab\train_lockstep_survival.py --bots 4 --total-chunks 256 --slm-interval 16 --live-slm --bench-only --record-replays web_demo\replays
```
