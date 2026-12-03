# NeuroCraft — Real Minecraft 1.20.4 Multi-View Showcase

Portfolio web showcase playing real **Minecraft 1.20.4** footage recorded directly from the Mojang client (`TurntableRecorder` Fabric client mod):

- **3 Native `1080p` Full HD Camera Views** (all `1920×1080` at 20 FPS, synced to the exact same timestamp):
  - **3rd-Person Back (`*_back.mp4`, `1` / `B`)**: Minecraft F5-style behind-and-above follow camera.
  - **Front Isometric (`*_front.mp4`, `2` / `I`)**: Elevated front-isometric camera facing the agent and action.
  - **1st-Person Agent POV (`*_pov.mp4`, `3` / `V`)**: Eye-level first-person gameplay with held items.
- **9 Curated Runs Across Tiers**: Filter across **4 Passing (Wins)**, **3 In-Between (Partial Progress)**, and **2 Fails (Exploratory)** spanning Combat Arenas, Sky Parkour, Ravine Bridging, and Open-World Survival.
- **Neural Inspector**: Collapsed by default; toggles live System 2 planner thoughts/`toolCall` and System 1 `V(s)`, `tool_gate`, `aim Δ`, and live inputs synced to playback time.

## Re-Rendering Showcase Videos

```bash
neural_lab\.venv\Scripts\python.exe neural_lab\render_turntable_videos.py ^
  --input-dirs scratch\turntable_raw\exp scratch\turntable_raw\exp2 scratch\turntable_raw\det scratch\turntable_raw\surv ^
  --pass-count 4 --partial-count 3 --fail-count 2
```
