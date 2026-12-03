"""
Automated Java (Lockstep StateEncoder) <-> TypeScript (vlaClient.ts) <-> Python (mc_vocab.py)
Sensory & Goal Tensor Parity Test.

Verifies:
  1. Synthetic world state parity across TypeScript and Python.
  2. Live Fabric Lockstep JAR `StateEncoder` parity against TypeScript `VLACompanionClient`
     on the exact same `agility_ravine_bridge` arena geometry and bot pose.
"""

import json
import os
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.mc_vocab import (
    build_goal_spec,
    decode_voxels_u16_b64,
    map_block_name_to_id,
    resolve_target_ids,
)

NODE_BIN = ROOT_DIR / ".runtime" / "node" / "node.exe"
LOCKSTEP_SERVER_DIR = ROOT_DIR / "lockstep_sim" / "server"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestV3Parity(unittest.TestCase):
    def test_01_ts_python_vocab_and_goal_parity(self):
        script = r"""
const { VLACompanionClient } = require('./dist/system2/vlaClient');
const { mapBlockNameToCanonicalId, resolveTargetIds, buildGoalSpec, decodeVoxelsU16Base64 } = require('./dist/system2/mcVocab');
const { Vec3 } = require('vec3');

const client = new VLACompanionClient();
const bot = {
  username: 'ParityBot',
  health: 16,
  food: 18,
  oxygenLevel: 15,
  entity: {
    position: new Vec3(0.5, 68.0, 0.5),
    velocity: new Vec3(0.1, -0.08, 0.25),
    yaw: 0.0,
    pitch: -Math.PI / 4, // -45 deg (looking down, matches vanilla xRot=+45)
    onGround: true,
  },
  heldItem: { name: 'cobblestone', count: 32 },
  inventory: { slots: { 45: { name: 'shield', count: 1 } } },
  blockAt: (p) => {
    if (p.y === 63) return { name: 'stone', boundingBox: 'block' };
    if (p.y === 67 && p.x >= -2 && p.x <= 2 && p.z >= -2 && p.z <= 1) return { name: 'stone_bricks', boundingBox: 'block' };
    if (p.y === 67 && p.x === 0 && p.z === 9) return { name: 'emerald_block', boundingBox: 'block' };
    if (p.y === 67 && p.x >= -2 && p.x <= 2 && p.z >= 8 && p.z <= 11) return { name: 'gold_block', boundingBox: 'block' };
    return { name: 'air', boundingBox: 'empty' };
  },
  entities: {
    1: { id: 1, name: 'creeper', type: 'hostile', position: new Vec3(2.5, 68.0, 3.5), velocity: new Vec3(0, 0, 0), metadata: { 16: 1 }, isValid: true },
    2: { id: 2, name: 'experience_orb', type: 'orb', position: new Vec3(1.0, 68.0, 1.0), velocity: new Vec3(0, 0, 0), isValid: true },
  },
};

const goal = buildGoalSpec({
  skillType: 'place_or_bridge',
  targetName: 'emerald_block',
  botPos: bot.entity.position,
  targetPos: { x: 0.5, y: 68.0, z: 9.5 },
});
const p20 = client.extractProprioception20(bot, goal.target_block_id);
const vox_b64 = client.extractLocalVoxelsU16Base64(bot);
const radar = client.extractEntityRadar(bot);

console.log(JSON.stringify({
  pumpkin_id: mapBlockNameToCanonicalId('pumpkin'),
  spawner_id: mapBlockNameToCanonicalId('spawner'),
  oak_stairs_id: mapBlockNameToCanonicalId('oak_stairs'),
  creeper_target: resolveTargetIds('creeper'),
  goal,
  p20,
  vox_b64,
  radar,
}));
"""
        out = subprocess.check_output([str(NODE_BIN), "-e", script], cwd=str(ROOT_DIR), text=True)
        ts_data = json.loads(out.strip())

        self.assertEqual(ts_data["pumpkin_id"], map_block_name_to_id("pumpkin"))
        self.assertEqual(ts_data["spawner_id"], map_block_name_to_id("spawner"))
        self.assertEqual(ts_data["oak_stairs_id"], map_block_name_to_id("oak_stairs"))
        ct_bid, ct_tid = resolve_target_ids("creeper")
        self.assertEqual(ts_data["creeper_target"]["target_block_id"], ct_bid)
        self.assertEqual(ts_data["creeper_target"]["target_id"], ct_tid)

        py_goal = build_goal_spec(
            "place_or_bridge",
            "emerald_block",
            (0.5, 68.0, 0.5),
            (0.5, 68.0, 9.5),
        )
        self.assertEqual(ts_data["goal"]["skill_idx"], py_goal["skill_idx"])
        self.assertEqual(ts_data["goal"]["target_block_id"], py_goal["target_block_id"])
        self.assertEqual(ts_data["goal"]["target_id"], py_goal["target_id"])
        np.testing.assert_allclose(ts_data["goal"]["target_rel_pos"], py_goal["target_rel_pos"], atol=1e-5)

        vox_arr = decode_voxels_u16_b64(ts_data["vox_b64"])
        self.assertEqual(vox_arr.shape, (15, 15, 15))
        # Experience orb must be excluded from radar
        self.assertEqual(ts_data["radar"][0][8], 1.0)
        self.assertEqual(ts_data["radar"][1][3], 0.0)

    def test_02_java_lockstep_vs_ts_ravine_bridge_parity(self):
        launcher = LOCKSTEP_SERVER_DIR / "fabric-server-launch.jar"
        if not launcher.exists():
            self.skipTest("Lockstep server launcher JAR not present")

        port = _find_free_port()
        proc = subprocess.Popen(
            ["java", "-Xmx2G", "-Xms512M", "-Dneurocraft.lockstep=true", f"-Dneurocraft.port={port}", "-jar", str(launcher), "nogui"],
            cwd=str(LOCKSTEP_SERVER_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        sock = None
        rfile = None
        wfile = None
        try:
            t0 = time.perf_counter()
            ready = False
            assert proc.stdout is not None
            while time.perf_counter() - t0 < 90.0:
                line = proc.stdout.readline()
                if "[NeuroCraft Lockstep] READY" in line:
                    ready = True
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"Fabric Lockstep exited early: {proc.returncode}")
            self.assertTrue(ready, "Lockstep server failed to reach READY")

            sock = socket.create_connection(("127.0.0.1", port), timeout=30.0)
            rfile = sock.makefile("r", encoding="utf-8")
            wfile = sock.makefile("w", encoding="utf-8")

            wfile.write(json.dumps({"cmd": "INIT", "arenas": ["agility_ravine_bridge"]}) + "\n")
            wfile.flush()
            resp = json.loads(rfile.readline())
            java_obs = resp["obs"][0]

            wfile.write(json.dumps({"cmd": "SHUTDOWN"}) + "\n")
            wfile.flush()
            rfile.readline()

            # Construct exact same arena_0 world & bot state in TypeScript
            bot_pos = java_obs["bot_pos"]
            ts_script = f"""
const {{ VLACompanionClient }} = require('./dist/system2/vlaClient');
const {{ buildGoalSpec }} = require('./dist/system2/mcVocab');
const {{ Vec3 }} = require('vec3');

const ox = -120, oy = 64, oz = -120; // arena_0 origin
const bot = {{
  username: 'LockBot_0',
  health: 20,
  food: 20,
  oxygenLevel: 20,
  entity: {{
    position: new Vec3({bot_pos[0]}, {bot_pos[1]}, {bot_pos[2]}),
    velocity: new Vec3(0, 0, 0),
    yaw: Math.PI, // ArenaManager sets vanilla yRot=0 (+Z South) -> Mineflayer yaw=pi
    pitch: -Math.PI / 4, // ArenaManager sets xRot=45 -> mfPitch=-pi/4
    onGround: false,
  }},
  heldItem: {{ name: 'cobblestone', count: 32 }},
  inventory: {{ slots: {{}} }},
  blockAt: (p) => {{
    const x = Math.floor(p.x), y = Math.floor(p.y), z = Math.floor(p.z);
    if (y === oy - 1 && x >= ox - 12 && x <= ox + 12 && z >= oz - 12 && z <= oz + 12) return {{ name: 'stone', boundingBox: 'block' }};
    if (y === oy + 3 && x >= ox - 2 && x <= ox + 2 && z >= oz - 2 && z <= oz + 1) return {{ name: 'stone_bricks', boundingBox: 'block' }};
    if (y === oy + 3 && x === ox && z === oz + 9) return {{ name: 'emerald_block', boundingBox: 'block' }};
    if (y === oy + 3 && x >= ox - 2 && x <= ox + 2 && z >= oz + 8 && z <= oz + 11) return {{ name: 'gold_block', boundingBox: 'block' }};
    return {{ name: 'air', boundingBox: 'empty' }};
  }},
  entities: {{}},
}};

const client = new VLACompanionClient();
const goal = buildGoalSpec({{
  skillType: 'place_or_bridge',
  targetName: 'emerald_block',
  botPos: bot.entity.position,
  targetPos: {{ x: ox + 0.5, y: oy + 4.0, z: oz + 9.5 }},
}});
const p20 = client.extractProprioception20(bot, goal.target_block_id);
const vox_b64 = client.extractLocalVoxelsU16Base64(bot);
const radar = client.extractEntityRadar(bot);
console.log(JSON.stringify({{ goal, p20, vox_b64, radar }}));
"""
            ts_out = subprocess.check_output([str(NODE_BIN), "-e", ts_script], cwd=str(ROOT_DIR), text=True)
            ts_obs = json.loads(ts_out.strip())

            # Compare voxels byte-for-byte!
            j_vox = decode_voxels_u16_b64(java_obs["voxels_b64"])
            t_vox = decode_voxels_u16_b64(ts_obs["vox_b64"])
            np.testing.assert_array_equal(j_vox, t_vox)

            # Compare goal_spec
            self.assertEqual(java_obs["goal_spec"]["skill_idx"], ts_obs["goal"]["skill_idx"])
            self.assertEqual(java_obs["goal_spec"]["target_block_id"], ts_obs["goal"]["target_block_id"])
            self.assertEqual(java_obs["goal_spec"]["target_id"], ts_obs["goal"]["target_id"])
            np.testing.assert_allclose(java_obs["goal_spec"]["target_rel_pos"], ts_obs["goal"]["target_rel_pos"], atol=1e-4)

            # Compare proprio20 (note: onGround=true in Java after spawn or false before first tick; check indices 0..7 and 9..19)
            j_p = np.array(java_obs["proprio20"], dtype=np.float32)
            t_p = np.array(ts_obs["p20"], dtype=np.float32)
            np.testing.assert_allclose(j_p[:8], t_p[:8], atol=1e-4)
            np.testing.assert_allclose(j_p[9:], t_p[9:], atol=1e-4)

            # Compare entity radar
            np.testing.assert_allclose(java_obs["entities"], ts_obs["radar"], atol=1e-4)
        finally:
            for h in (wfile, rfile, sock):
                if h is not None:
                    try:
                        h.close()
                    except Exception:
                        pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
