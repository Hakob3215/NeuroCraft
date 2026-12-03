"""
Unit tests for v3 Brain 1 (RecurrentMotorPolicy):
  - Parameter count in 8M..12M range
  - GPU 6-channel voxel affordance + dynamic matches_target_block sensitivity (incl. pumpkin, spawner)
  - 1-tick closed-loop step shapes & action decoding
  - GRU hidden state reset on done=1 mid-sequence
  - Truncated BPTT PPO forward/backward finite gradients
"""

import os
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from neural_lab.mc_vocab import (
    BLOCK_AFFORDANCES,
    BLOCK_VOCAB_SIZE,
    map_block_name_to_id,
    resolve_target_ids,
)
from neural_lab.motor_policy import RecurrentMotorPolicy


class TestV3RecurrentMotorPolicy(unittest.TestCase):
    def test_01_param_count_and_step_shapes(self):
        pol = RecurrentMotorPolicy()
        params = pol.count_parameters()
        self.assertGreaterEqual(params, 8_000_000)
        self.assertLessEqual(params, 12_000_000)

        B = 3
        h = pol.init_hidden(B)
        v = torch.randint(0, BLOCK_VOCAB_SIZE, (B, 15, 15, 15))
        e = torch.zeros(B, 16, 12)
        p = torch.zeros(B, 20)
        sk = torch.tensor([0, 1, 2], dtype=torch.long)
        rel = torch.zeros(B, 5)
        tbid = torch.tensor([0, map_block_name_to_id("pumpkin"), map_block_name_to_id("spawner")], dtype=torch.long)
        tid = tbid.clone()

        out, h_next = pol.step(v, e, p, sk, rel, tbid, tid, h, deterministic=False)
        self.assertEqual(h_next.shape, (2, B, 512))
        self.assertEqual(out["delta_yaw"].shape, (B,))
        self.assertEqual(out["delta_pitch"].shape, (B,))
        self.assertEqual(out["buttons"].shape, (B, 7))
        self.assertEqual(out["feasibility"].shape, (B,))
        self.assertTrue(torch.all((out["feasibility"] >= 0.0) & (out["feasibility"] <= 1.0)))

        d = pol.decode_action_dict(out, 0)
        self.assertIn("hotbar_slot", d)
        self.assertGreaterEqual(d["hotbar_slot"], -1)
        self.assertLessEqual(d["hotbar_slot"], 8)

    def test_02_full_registry_and_dynamic_target_match(self):
        pumpkin_id = map_block_name_to_id("pumpkin")
        spawner_id = map_block_name_to_id("spawner")
        stairs_id = map_block_name_to_id("oak_stairs")
        lava_id = map_block_name_to_id("lava")
        self.assertGreater(pumpkin_id, 0)
        self.assertGreater(spawner_id, 0)
        self.assertGreater(stairs_id, 0)
        self.assertNotEqual(pumpkin_id, spawner_id)
        self.assertEqual(BLOCK_AFFORDANCES[lava_id][1], 1.0)  # is_fluid
        self.assertEqual(BLOCK_AFFORDANCES[lava_id][2], 1.0)  # is_hazard
        self.assertEqual(BLOCK_AFFORDANCES[spawner_id][3], 1.0)  # is_interactive

        # Verify changing target_block_id changes policy output via matches_target_block
        pol = RecurrentMotorPolicy().eval()
        v = torch.zeros(1, 15, 15, 15, dtype=torch.long)
        v[0, 8, 4, 8] = pumpkin_id
        e = torch.zeros(1, 16, 12)
        p = torch.zeros(1, 20)
        sk = torch.tensor([1], dtype=torch.long)
        rel = torch.zeros(1, 5)
        h = pol.init_hidden(1)

        with torch.no_grad():
            o1, _ = pol.step(v, e, p, sk, rel, torch.tensor([pumpkin_id]), torch.tensor([pumpkin_id]), h, deterministic=True)
            o2, _ = pol.step(v, e, p, sk, rel, torch.tensor([spawner_id]), torch.tensor([spawner_id]), h, deterministic=True)
        self.assertFalse(torch.allclose(o1["value"], o2["value"]))

    def test_03_gru_reset_on_done_and_bptt_grads(self):
        pol = RecurrentMotorPolicy()
        B, L = 2, 6
        v = torch.randint(0, 50, (B, L, 15, 15, 15))
        e = torch.zeros(B, L, 16, 12)
        p = torch.zeros(B, L, 20)
        sk = torch.zeros(B, L, dtype=torch.long)
        rel = torch.zeros(B, L, 5)
        tbid = torch.zeros(B, L, dtype=torch.long)
        tid = torch.zeros(B, L, dtype=torch.long)
        dones = torch.zeros(B, L)
        dones[0, 2] = 1.0  # episode boundary mid-sequence for batch 0

        # Compare batch 0 steps 3..5 against a fresh sequence starting with h=0 at step 3
        h0 = torch.randn(2, B, 512)
        heads_full, _ = pol.forward_sequence(v, e, p, sk, rel, tbid, tid, hidden=h0, dones=dones)
        heads_reset, _ = pol.forward_sequence(
            v[:1, 3:], e[:1, 3:], p[:1, 3:], sk[:1, 3:], rel[:1, 3:], tbid[:1, 3:], tid[:1, 3:],
            hidden=pol.init_hidden(1), dones=None
        )
        self.assertTrue(
            torch.allclose(heads_full["yaw_logits"][0, 3:], heads_reset["yaw_logits"][0], atol=1e-5),
            "GRU hidden state must reset to zero immediately after done=1!",
        )

        # Verify truncated BPTT PPO loss + feasibility BCE produces finite gradients
        opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
        yaw_idx = torch.zeros(B, L, dtype=torch.long)
        pitch_idx = torch.zeros(B, L, dtype=torch.long)
        mx_idx = torch.ones(B, L, dtype=torch.long)
        mz_idx = torch.ones(B, L, dtype=torch.long)
        btns = torch.zeros(B, L, 7)
        hb_idx = torch.zeros(B, L, dtype=torch.long)

        logp, ent = pol.compute_action_logprob_entropy(heads_full, yaw_idx, pitch_idx, mx_idx, mz_idx, btns, hb_idx)
        loss = -(logp * 0.5).mean() + F.smooth_l1_loss(heads_full["value"], torch.ones(B, L)) + F.binary_cross_entropy_with_logits(heads_full["feasibility_logit"], torch.ones(B, L)) - 0.001 * ent.mean()
        opt.zero_grad()
        loss.backward()
        for name, param in pol.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad in {name}")
        opt.step()


if __name__ == "__main__":
    unittest.main()
