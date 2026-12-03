# NeuroCraft — Real Minecraft 1.20.4 360° Showcase

Portfolio web showcase playing real **Minecraft 1.20.4** footage recorded directly from the Mojang client (`TurntableRecorder` Fabric client mod):

- **4-Angle Native 1080p HD 360° Orbit (`*_orbit.mp4`)**: Four diagonal isometric camera angles (`45°`, `135°`, `225°`, `315°`) packed into a single hardware-decoded `3840×2160` 4K (2×2 grid of `1920×1080` tiles) 20 FPS MP4 — drag horizontally or use `← / →` / `⟲ / ⟳` to switch camera views with 0 ms latency and crisp 1:1 1080p clarity.
- **1st-Person Agent POV (`*_pov.mp4`)**: Toggle `Agent POV` (`V`) to switch to full `1920×1080` first-person gameplay synced at the exact same timestamp.
- **9 Curated Runs Across Tiers**: Filter across **4 Passing (Wins)**, **3 In-Between (Partial Progress)**, and **2 Fails (Exploratory)** spanning Combat Arenas, Sky Parkour, Ravine Bridging, and Open-World Survival.
- **Neural Inspector**: Collapsed by default; toggles live System 2 planner thoughts/`toolCall` and System 1 `V(s)`, `tool_gate`, `aim Δ`, and live inputs synced to playback time.

## Re-Rendering Showcase Videos

```bash
neural_lab\.venv\Scripts\python.exe neural_lab\render_turntable_videos.py ^
  --input-dirs scratch\turntable_raw\exp scratch\turntable_raw\exp2 scratch\turntable_raw\det scratch\turntable_raw\surv ^
  --pass-count 4 --partial-count 3 --fail-count 2
```

Or automatically once every 4 hours during long training runs via:
```bash
neural_lab\.venv\Scripts\python.exe neural_lab\train_all.py --hours 8 --record-turntable-every-hours 4.0
```
