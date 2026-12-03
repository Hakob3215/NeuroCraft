# NeuroCraft — Real Minecraft 1.20.4 360° Showcase

Portfolio web showcase playing real **Minecraft 1.20.4** footage recorded directly from the Mojang client (`TurntableRecorder` Fabric client mod):

- **16-Angle 360° Drag-to-Orbit (`*_orbit.mp4`)**: All 16 angles (every 22.5°) packed into a single hardware-decoded `2560×1440` (4×4 grid) 30 FPS MP4 — drag horizontally or use `← / →` / `⟲ / ⟳` to orbit seamlessly with 0 ms latency.
- **1st-Person Agent POV (`*_pov.mp4`)**: Toggle `Agent POV` (`V`) to switch to full `1280×720` first-person gameplay synced at the exact same timestamp.
- **15 Curated Runs Across Tiers**: Filter across **5 Passing (Wins)**, **5 In-Between (Partial Progress)**, and **5 Fails (Exploratory)** spanning Combat Arenas, Sky Parkour, Ravine Bridging, and Open-World Survival.
- **Neural Inspector**: Collapsed by default; toggles live System 2 planner thoughts/`toolCall` and System 1 `V(s)`, `tool_gate`, `aim Δ`, and live inputs synced to playback time.

## Re-Rendering Showcase Videos

```bash
neural_lab\.venv\Scripts\python.exe neural_lab\render_turntable_videos.py ^
  --input-dirs scratch\turntable_raw\exp scratch\turntable_raw\det scratch\turntable_raw\surv ^
  --pass-count 5 --partial-count 5 --fail-count 5 --limit 15
```

Or automatically once every 4 hours during long training runs via:
```bash
neural_lab\.venv\Scripts\python.exe neural_lab\train_all.py --hours 8 --record-turntable-every-hours 4.0
```
