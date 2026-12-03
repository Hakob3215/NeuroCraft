# NeuroCraft — Minecraft 1.20.4 `.mcpr` Web Replay Player

Static, browser-native 3D player for standard **Minecraft 1.20.4 ReplayMod (`.mcpr`)** recordings, bundled with Vite for GitHub Pages and powered strictly by off-the-shelf PrismarineJS libraries:

- **`jszip`**: Unpacks `.mcpr` archives (`metaData.json` + `recording.tmcpr`).
- **`minecraft-protocol` (1.20.4)** + **`prismarine-chunk` (1.20.4)**: Decodes raw timestamped Minecraft PLAY clientbound packets (`map_chunk`, `block_change`, `multi_block_change`, `spawn_entity`, `rel_entity_move`, `entity_move_look`, `entity_look`, `entity_teleport`, `entity_head_rotation`, `entity_equipment`, `animation`, `entity_status`, `entity_destroy`).
- **`prismarine-viewer`**: Authentic Three.js `WorldRenderer` (Web Worker chunk meshing + 1.20.x block atlas/states) and `Entities` (mobs & player models/textures).
- **Optional Neural Inspector / X-Ray**: Collapsed by default; pairs any `.mcpr` with an optional `<name>.telemetry.json.gz` sidecar synced by timestamp/tick for System 2 thoughts/`toolCall` and System 1 `V(s)`, `tool_gate`, `aim Δ`, and 3D X-Ray overlays. Plain `.mcpr` files without a sidecar play cleanly.

## Local Development

```bash
cd web_demo
npm install
npm run prepare-assets
npm run dev
```

## Production Build & Preview

```bash
cd web_demo
npm run build
npm run preview
```

## Regenerating Bundled 1.20.4 `.mcpr` Fixtures

```bash
cd web_demo
npm run gen-fixtures
```
