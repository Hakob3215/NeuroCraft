"""
Unit tests for NeuroCraft v3 NeuralStackServer & Brain 1 + Brain 3 GPU footprint.
"""

import os
import sys
import unittest
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_lab.neural_daemon import (
    NeuralStackServer,
    VRAM_CEILING_MB,
    _decode_voxels_u16,
    FastJsonStoppingCriteria,
)


class TestNeuralDaemonV3(unittest.TestCase):
    def test_01_decode_voxels_u16_b64(self):
        import base64
        import numpy as np

        arr = np.arange(15 * 15 * 15, dtype="<u2") % 1058
        b64 = base64.b64encode(arr.tobytes()).decode("ascii")
        out = _decode_voxels_u16({"voxels_b64": b64})
        self.assertEqual(out.shape, (15, 15, 15))
        self.assertEqual(int(out[14, 14, 14]), int((15 * 15 * 15 - 1) % 1058))

    def test_02_json_stopping_criteria_detects_balanced_json(self):
        class DummyTok:
            def decode(self, ids, skip_special_tokens=True):
                return '{"skill_type":"mine","target":"oak_log"}'

        crit = FastJsonStoppingCriteria(DummyTok(), prompt_len=2)
        dummy_ids = torch.zeros((1, 10), dtype=torch.long)
        self.assertTrue(crit(dummy_ids, torch.zeros((1, 10))))

    def test_03_live_brain1_and_brain3_load_under_6gb_vram(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        server = NeuralStackServer(skip_llm=False)
        server.load_models()
        self.assertIsNotNone(server.motor_policy)
        self.assertIsNotNone(server.brain3_model)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        self.assertLessEqual(
            peak_mb,
            VRAM_CEILING_MB,
            f"Peak VRAM {peak_mb:.1f} MiB exceeds 6.0 GB ceiling ({VRAM_CEILING_MB} MiB)",
        )
        # Clean up GPU memory after test
        import gc
        del server.brain3_model
        server.brain3_model = None
        del server.motor_policy
        server.motor_policy = None
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
