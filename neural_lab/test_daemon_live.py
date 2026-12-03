"""
Live HTTP integration tests for NeuroCraft v3 NeuralDaemon endpoints.
"""

import base64
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from aiohttp.test_utils import AioHTTPTestCase

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.neural_daemon import NeuralStackServer, build_app


class TestNeuralDaemonLiveV3(AioHTTPTestCase):
    async def get_application(self):
        self.neural_server = NeuralStackServer(skip_llm=False)
        self.neural_server.load_models()
        return build_app(self.neural_server)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        if getattr(self, "neural_server", None) is not None:
            import gc
            if self.neural_server.brain3_model is not None:
                del self.neural_server.brain3_model
                self.neural_server.brain3_model = None
            if self.neural_server.motor_policy is not None:
                del self.neural_server.motor_policy
                self.neural_server.motor_policy = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    async def test_01_full_v3_daemon_lifecycle(self):
        # 1. Health + VRAM check
        resp = await self.client.request("GET", "/health")
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["version"], "v3")
        self.assertTrue(data["motor_loaded"])
        self.assertTrue(data["brain3_loaded"])
        self.assertLessEqual(data["vram_peak_mb"], 6144.0)

        # 2. Motor feasibility (must NOT mutate bot_hidden) + step + reset
        vox = np.zeros((15, 15, 15), dtype="<u2")
        vox[7, 6, 7] = 1
        payload = {
            "bot_id": "LiveTestBot",
            "proprio20": [0.0] * 20,
            "voxels_b64": base64.b64encode(vox.tobytes()).decode("ascii"),
            "entities": [[0.0] * 12 for _ in range(16)],
            "goal_spec": {
                "skill_type": "mine",
                "target_name": "oak_log",
                "target_rel_pos": [0.2, 0.0, 0.3, 0.1, 1.0],
            },
            "explore": False,
        }
        resp_f = await self.client.request("POST", "/motor/feasibility", json=payload)
        self.assertEqual(resp_f.status, 200)
        df = await resp_f.json()
        self.assertIn("state_value", df)
        self.assertIn("feasibility", df)
        self.assertNotIn("LiveTestBot", self.neural_server.bot_hidden)

        resp_s = await self.client.request("POST", "/motor/step", json=payload)
        self.assertEqual(resp_s.status, 200)
        ds = await resp_s.json()
        for key in ("delta_yaw", "delta_pitch", "move_x", "move_z", "jump", "attack", "hotbar_slot"):
            self.assertIn(key, ds)
        self.assertIn("LiveTestBot", self.neural_server.bot_hidden)

        resp_r = await self.client.request("POST", "/motor/reset", json={"bot_id": "LiveTestBot"})
        self.assertEqual(resp_r.status, 200)
        self.assertNotIn("LiveTestBot", self.neural_server.bot_hidden)

        # 3. Brain 3 plan (/brain3/plan & /llm/chat)
        plan_payload = {
            "system_prompt": "Respond strictly in JSON.",
            "user_prompt": 'Output {"skill_type":"mine","target":"oak_log"}.',
            "max_new_tokens": 32,
            "temperature": 0.1,
            "do_sample": False,
        }
        resp_b3 = await self.client.request("POST", "/brain3/plan", json=plan_payload)
        self.assertEqual(resp_b3.status, 200)
        db3 = await resp_b3.json()
        self.assertIn("content", db3)
        self.assertGreater(db3["tokens_generated"], 0)
        self.assertNotIn("latent_h", db3)

        # 4. Pause + reload cycle
        resp_pause = await self.client.request("POST", "/pause_brain3")
        self.assertEqual(resp_pause.status, 200)
        dp = await resp_pause.json()
        self.assertEqual(dp["status"], "paused")
        self.assertIsNone(self.neural_server.brain3_model)

        resp_reload = await self.client.request("POST", "/reload_models")
        self.assertEqual(resp_reload.status, 200)
        dr = await resp_reload.json()
        self.assertEqual(dr["status"], "ok")
        self.assertIsNotNone(self.neural_server.brain3_model)
        self.assertIsNotNone(self.neural_server.motor_policy)


if __name__ == "__main__":
    unittest.main()
