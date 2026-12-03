"""
NeuroCraft v3 Brain 1 — Unified Recurrent 20Hz 1-Tick Motor Policy (~9.5M params)
=================================================================================
Replaces both the 211.4M memoryless MinecraftActionHead and 1.1M VoxelReflexPolicy.

Key Capabilities:
  1. Full MC 1.20.4 Block Registry (1,088 vocab) + 6 GPU-computed physical/semantic
     affordance channels [is_solid, is_fluid, is_hazard, is_interactive, norm_hardness,
     matches_target_block] -> 22-channel 3D Conv stem -> 64 spatial tokens.
  2. 16-Entity 360-degree radar -> 16 entity tokens.
  3. Frozen Stationary Goal Conditioning (7-skill one-hot + target_rel_pos[5] +
     frozen 16-dim target registry embedding) + 20-dim Egocentric Proprioception.
  4. 2-Layer Cross-Attention Fusion -> 2-Layer GRU (hidden_size=512) with
     per-step episode-boundary reset (done mask) for true temporal working memory.
  5. 1-Tick Closed-Loop Factorized Discrete Action Heads:
     - VPT-style mu-law camera yaw (21 bins) & pitch (15 bins)
     - 3-way move_x, 3-way move_z
     - 7 independent motor buttons [jump, sprint, sneak, attack, use_item, dig_block, drop_item]
     - 10-way hotbar_slot (0=keep, 1..9=slot 0..8)
     - Critic V(s, g) and calibrated Sub-Goal Feasibility P(success | s, g)
"""

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_lab.mc_vocab import (
    BLOCK_AFFORDANCES,
    BLOCK_VOCAB_SIZE,
    ENTITY_FEAT_DIM,
    HOTBAR_SLOTS_COUNT,
    MOVE_AXIS_VALS,
    NUM_BUTTONS,
    NUM_ENTITIES,
    NUM_SKILLS,
    PITCH_BINS_DEG,
    PROPRIO_DIM,
    TARGET_VOCAB_SIZE,
    YAW_BINS_DEG,
)


def _build_frozen_target_table(num_targets: int = TARGET_VOCAB_SIZE, dim: int = 16) -> torch.Tensor:
    """Deterministic unit-norm frozen embedding table for canonical MC 1.20.4 targets."""
    gen = torch.Generator().manual_seed(20261203)
    table = torch.randn(num_targets, dim, generator=gen, dtype=torch.float32)
    table[0].zero_()
    norms = table.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    table = table / norms
    table[0].zero_()
    return table


class RecurrentMotorPolicy(nn.Module):
    """
    Unified ~9.5M-param Recurrent 20Hz Motor Brain.
    Supports both 1-tick closed-loop rollout (`step`) and sequence-chunked BPTT (`evaluate_sequences`).
    """

    def __init__(
        self,
        block_vocab_size: int = BLOCK_VOCAB_SIZE,
        target_vocab_size: int = TARGET_VOCAB_SIZE,
        proprio_dim: int = PROPRIO_DIM,
        entity_feat_dim: int = ENTITY_FEAT_DIM,
        num_entities: int = NUM_ENTITIES,
        num_skills: int = NUM_SKILLS,
        d_model: int = 384,
        nhead: int = 6,
        gru_hidden: int = 512,
        gru_layers: int = 2,
    ):
        super().__init__()
        self.block_vocab_size = block_vocab_size
        self.target_vocab_size = target_vocab_size
        self.proprio_dim = proprio_dim
        self.entity_feat_dim = entity_feat_dim
        self.num_entities = num_entities
        self.num_skills = num_skills
        self.d_model = d_model
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers

        self.num_yaw_bins = len(YAW_BINS_DEG)
        self.num_pitch_bins = len(PITCH_BINS_DEG)
        self.num_buttons = NUM_BUTTONS
        self.num_hotbar = HOTBAR_SLOTS_COUNT

        # Fixed non-trainable GPU lookup buffers (exact parity with MC 1.20.4 registry)
        aff_tensor = torch.tensor(BLOCK_AFFORDANCES, dtype=torch.float32)
        if aff_tensor.shape != (block_vocab_size, 5):
            padded = torch.zeros(block_vocab_size, 5, dtype=torch.float32)
            rows = min(block_vocab_size, aff_tensor.shape[0])
            padded[:rows] = aff_tensor[:rows]
            aff_tensor = padded
        self.register_buffer("block_affordances", aff_tensor, persistent=True)
        self.register_buffer("frozen_target_table", _build_frozen_target_table(target_vocab_size, 16), persistent=True)
        self.register_buffer("yaw_bins_deg", torch.tensor(YAW_BINS_DEG, dtype=torch.float32), persistent=False)
        self.register_buffer("pitch_bins_deg", torch.tensor(PITCH_BINS_DEG, dtype=torch.float32), persistent=False)
        self.register_buffer("move_axis_vals", torch.tensor(MOVE_AXIS_VALS, dtype=torch.float32), persistent=False)

        # 1. Full-Registry 3D Voxel Encoder (16 embed + 5 static affordances + 1 dynamic target match = 22 channels)
        self.block_embed = nn.Embedding(block_vocab_size, 16)
        self.voxel_conv3d = nn.Sequential(
            nn.Conv3d(22, 64, kernel_size=3, stride=2, padding=1),   # 15 -> 8
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1), # 4 -> 4 (64 tokens)
            nn.GroupNorm(16, 256),
            nn.GELU(),
        )
        self.voxel_proj = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
        )
        self.voxel_pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        # 2. Entity Radar Encoder -> 16 tokens [B, 16, d_model]
        self.entity_enc = nn.Sequential(
            nn.Linear(entity_feat_dim, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
        )
        self.entity_pos_emb = nn.Parameter(torch.randn(1, num_entities, d_model) * 0.02)

        # 3. Egocentric Proprioception [20] & Frozen Goal Conditioning [7 + 5 + 16 = 28]
        self.proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 192),
            nn.GELU(),
            nn.Linear(192, d_model),
            nn.LayerNorm(d_model),
        )
        self.goal_enc = nn.Sequential(
            nn.Linear(num_skills + 5 + 16, 192),
            nn.GELU(),
            nn.Linear(192, d_model),
            nn.LayerNorm(d_model),
        )

        # 4. 2-Layer Cross-Attention Fusion (tgt=[goal, proprio], mem=[64 voxels, 16 entities])
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 5. Temporal Working Memory (2-Layer GRU)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(gru_hidden)

        # 6. Factorized Discrete Action Heads
        self.yaw_head = nn.Linear(gru_hidden, self.num_yaw_bins)
        self.pitch_head = nn.Linear(gru_hidden, self.num_pitch_bins)
        self.move_x_head = nn.Linear(gru_hidden, 3)
        self.move_z_head = nn.Linear(gru_hidden, 3)
        self.buttons_head = nn.Linear(gru_hidden, self.num_buttons)
        self.hotbar_head = nn.Linear(gru_hidden, self.num_hotbar)

        # 7. Critic V(s, g) & SayCan Sub-Goal Feasibility Head P(success | s, g)
        self.value_head = nn.Sequential(
            nn.Linear(gru_hidden, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        self.feasibility_head = nn.Sequential(
            nn.Linear(gru_hidden, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if "weight_ih" in name:
                        nn.init.xavier_uniform_(param.data)
                    elif "weight_hh" in name:
                        nn.init.orthogonal_(param.data)
                    elif "bias" in name:
                        nn.init.zeros_(param.data)
        for head in (self.yaw_head, self.pitch_head, self.move_x_head, self.move_z_head, self.buttons_head, self.hotbar_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.orthogonal_(self.feasibility_head[-1].weight, gain=0.1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, batch_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
        p = next(self.parameters())
        dev = device if device is not None else p.device
        return torch.zeros(self.gru_layers, batch_size, self.gru_hidden, device=dev, dtype=torch.float32)

    def encode_observations(
        self,
        voxels: torch.Tensor,
        entities: torch.Tensor,
        proprio: torch.Tensor,
        skill_idx: torch.Tensor,
        target_rel_pos: torch.Tensor,
        target_block_id: torch.Tensor,
        target_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encodes flat batch [N, ...] of sensory + frozen goal inputs into [N, d_model] fusion embeddings.
        Computes all 6 voxel physical/semantic affordance channels on GPU directly from canonical block IDs.
        """
        p = next(self.parameters())
        dtype = p.dtype
        dev = p.device

        vox_ids = voxels.long().clamp(0, self.block_vocab_size - 1).to(dev)
        if vox_ids.dim() == 2:
            vox_ids = vox_ids.view(-1, 15, 15, 15)
        N = vox_ids.shape[0]

        # 16 learned semantic embedding + 5 static GPU affordances + 1 dynamic matches_target_block
        vox_emb = self.block_embed(vox_ids).to(dtype)                      # [N, 15, 15, 15, 16]
        vox_aff = F.embedding(vox_ids, self.block_affordances).to(dtype)   # [N, 15, 15, 15, 5]
        t_bid = target_block_id.long().clamp(0, self.block_vocab_size - 1).to(dev).view(N, 1, 1, 1)
        target_mask = ((vox_ids == t_bid) & (t_bid > 0)).to(dtype).unsqueeze(-1)  # [N, 15, 15, 15, 1]

        vox_in = torch.cat([vox_emb, vox_aff, target_mask], dim=-1).permute(0, 4, 1, 2, 3).contiguous()
        vox_feat = self.voxel_conv3d(vox_in)  # [N, 256, 4, 4, 4]
        vox_patches = vox_feat.permute(0, 2, 3, 4, 1).contiguous().view(N, 64, 256)
        vox_tok = self.voxel_proj(vox_patches) + self.voxel_pos_emb.to(dtype)

        ent_tok = self.entity_enc(entities.to(dev, dtype)) + self.entity_pos_emb.to(dtype)
        memory = torch.cat([vox_tok, ent_tok], dim=1)  # [N, 80, d_model]

        # Frozen goal conditioning vector: [skill_one_hot(7), target_rel_pos(5), frozen_target_emb(16)]
        sk_oh = F.one_hot(skill_idx.long().clamp(0, self.num_skills - 1).to(dev), num_classes=self.num_skills).to(dtype)
        t_id = target_id.long().clamp(0, self.target_vocab_size - 1).to(dev)
        t_emb = F.embedding(t_id, self.frozen_target_table).to(dtype)
        goal_vec = torch.cat([sk_oh, target_rel_pos.to(dev, dtype), t_emb], dim=-1)  # [N, 28]

        goal_tok = self.goal_enc(goal_vec).unsqueeze(1)                       # [N, 1, d_model]
        prop_tok = self.proprio_enc(proprio.to(dev, dtype)).unsqueeze(1)      # [N, 1, d_model]
        tgt = torch.cat([goal_tok, prop_tok], dim=1)                          # [N, 2, d_model]

        fused_seq = self.fusion_decoder(tgt=tgt, memory=memory)               # [N, 2, d_model]
        return self.fusion_proj(fused_seq.reshape(N, self.d_model * 2))       # [N, d_model]

    def _heads_from_gru(self, h_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        h_n = self.out_norm(h_seq).float()
        return {
            "yaw_logits": self.yaw_head(h_n),
            "pitch_logits": self.pitch_head(h_n),
            "move_x_logits": self.move_x_head(h_n),
            "move_z_logits": self.move_z_head(h_n),
            "buttons_logits": self.buttons_head(h_n),
            "hotbar_logits": self.hotbar_head(h_n),
            "value": self.value_head(h_n).squeeze(-1),
            "feasibility_logit": self.feasibility_head(h_n).squeeze(-1),
        }

    def forward_sequence(
        self,
        voxels: torch.Tensor,          # [B, L, 15, 15, 15] or [B, L, 3375]
        entities: torch.Tensor,        # [B, L, 16, 12]
        proprio: torch.Tensor,         # [B, L, 20]
        skill_idx: torch.Tensor,       # [B, L]
        target_rel_pos: torch.Tensor,  # [B, L, 5]
        target_block_id: torch.Tensor, # [B, L]
        target_id: torch.Tensor,       # [B, L]
        hidden: Optional[torch.Tensor] = None,  # [gru_layers, B, gru_hidden]
        dones: Optional[torch.Tensor] = None,   # [B, L] (1.0 resets hidden state AFTER step t before step t+1)
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        B, L = proprio.shape[0], proprio.shape[1]
        p = next(self.parameters())
        dev = p.device

        flat_vox = voxels.reshape(B * L, *voxels.shape[2:])
        flat_ent = entities.reshape(B * L, self.num_entities, self.entity_feat_dim)
        flat_prop = proprio.reshape(B * L, self.proprio_dim)
        flat_sk = skill_idx.reshape(B * L)
        flat_rel = target_rel_pos.reshape(B * L, 5)
        flat_tbid = target_block_id.reshape(B * L)
        flat_tid = target_id.reshape(B * L)

        x_seq = self.encode_observations(
            flat_vox, flat_ent, flat_prop, flat_sk, flat_rel, flat_tbid, flat_tid
        ).view(B, L, self.d_model).float()

        h = self.init_hidden(B, dev) if hidden is None else hidden.to(dev, dtype=torch.float32)

        # Run GRU in float32 for numerical stability; step-by-step only when mid-sequence episode resets exist
        if dones is None or L == 1 or not bool((dones[:, :-1] > 0.5).any().item()):
            # Note: cuDNN GRU works seamlessly in float32
            with torch.amp.autocast("cuda", enabled=False):
                gru_out, h_next = self.gru(x_seq, h)
                if dones is not None and L == 1:
                    keep = (1.0 - dones[:, 0].to(dev, dtype=torch.float32).clamp(0.0, 1.0)).view(1, B, 1)
                    h_next = h_next * keep
        else:
            outs = []
            dones_f = dones.to(dev, dtype=torch.float32).clamp(0.0, 1.0)
            with torch.amp.autocast("cuda", enabled=False):
                for t in range(L):
                    o_t, h = self.gru(x_seq[:, t : t + 1, :], h)
                    outs.append(o_t)
                    keep = (1.0 - dones_f[:, t]).view(1, B, 1)
                    h = h * keep
                gru_out = torch.cat(outs, dim=1)
                h_next = h

        heads = self._heads_from_gru(gru_out)
        return heads, h_next

    @torch.no_grad()
    def step(
        self,
        voxels: torch.Tensor,
        entities: torch.Tensor,
        proprio: torch.Tensor,
        skill_idx: torch.Tensor,
        target_rel_pos: torch.Tensor,
        target_block_id: torch.Tensor,
        target_id: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Single-tick closed-loop rollout step (L=1)."""
        B = proprio.shape[0]
        heads, h_next = self.forward_sequence(
            voxels=voxels.unsqueeze(1) if voxels.dim() in (2, 4) else voxels.view(B, 1, 15, 15, 15),
            entities=entities.unsqueeze(1) if entities.dim() == 3 else entities,
            proprio=proprio.unsqueeze(1) if proprio.dim() == 2 else proprio,
            skill_idx=skill_idx.view(B, 1),
            target_rel_pos=target_rel_pos.view(B, 1, 5),
            target_block_id=target_block_id.view(B, 1),
            target_id=target_id.view(B, 1),
            hidden=hidden,
            dones=None,
        )
        # Squeeze L=1
        squeezed = {k: v[:, 0] for k, v in heads.items()}
        temp = max(0.05, float(temperature))

        if deterministic:
            yaw_idx = torch.argmax(squeezed["yaw_logits"], dim=-1)
            pitch_idx = torch.argmax(squeezed["pitch_logits"], dim=-1)
            mx_idx = torch.argmax(squeezed["move_x_logits"], dim=-1)
            mz_idx = torch.argmax(squeezed["move_z_logits"], dim=-1)
            btn_act = (torch.sigmoid(squeezed["buttons_logits"]) >= 0.5).float()
            hotbar_idx = torch.argmax(squeezed["hotbar_logits"], dim=-1)
        else:
            yaw_idx = torch.distributions.Categorical(logits=squeezed["yaw_logits"] / temp).sample()
            pitch_idx = torch.distributions.Categorical(logits=squeezed["pitch_logits"] / temp).sample()
            mx_idx = torch.distributions.Categorical(logits=squeezed["move_x_logits"] / temp).sample()
            mz_idx = torch.distributions.Categorical(logits=squeezed["move_z_logits"] / temp).sample()
            btn_act = torch.distributions.Bernoulli(logits=squeezed["buttons_logits"] / temp).sample()
            hotbar_idx = torch.distributions.Categorical(logits=squeezed["hotbar_logits"] / temp).sample()

        logp, ent = self.compute_action_logprob_entropy(
            squeezed, yaw_idx, pitch_idx, mx_idx, mz_idx, btn_act, hotbar_idx
        )

        out = {
            "yaw_idx": yaw_idx,
            "pitch_idx": pitch_idx,
            "move_x_idx": mx_idx,
            "move_z_idx": mz_idx,
            "buttons": btn_act,
            "hotbar_idx": hotbar_idx,
            "delta_yaw": self.yaw_bins_deg[yaw_idx],
            "delta_pitch": self.pitch_bins_deg[pitch_idx],
            "move_x": self.move_axis_vals[mx_idx],
            "move_z": self.move_axis_vals[mz_idx],
            "log_prob": logp,
            "entropy": ent,
            "value": squeezed["value"],
            "feasibility": torch.sigmoid(squeezed["feasibility_logit"]),
        }
        return out, h_next

    def compute_action_logprob_entropy(
        self,
        heads: Dict[str, torch.Tensor],
        yaw_idx: torch.Tensor,
        pitch_idx: torch.Tensor,
        mx_idx: torch.Tensor,
        mz_idx: torch.Tensor,
        buttons: torch.Tensor,
        hotbar_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_yaw = torch.distributions.Categorical(logits=heads["yaw_logits"].float())
        d_pitch = torch.distributions.Categorical(logits=heads["pitch_logits"].float())
        d_mx = torch.distributions.Categorical(logits=heads["move_x_logits"].float())
        d_mz = torch.distributions.Categorical(logits=heads["move_z_logits"].float())
        d_btn = torch.distributions.Bernoulli(logits=heads["buttons_logits"].float().clamp(-12.0, 12.0))
        d_hb = torch.distributions.Categorical(logits=heads["hotbar_logits"].float())

        logp = (
            d_yaw.log_prob(yaw_idx.long())
            + d_pitch.log_prob(pitch_idx.long())
            + d_mx.log_prob(mx_idx.long())
            + d_mz.log_prob(mz_idx.long())
            + d_btn.log_prob(buttons.float().clamp(0.0, 1.0)).sum(dim=-1)
            + d_hb.log_prob(hotbar_idx.long())
        )
        ent = (
            d_yaw.entropy()
            + d_pitch.entropy()
            + d_mx.entropy()
            + d_mz.entropy()
            + d_btn.entropy().sum(dim=-1)
            + d_hb.entropy()
        )
        return logp, ent

    def decode_action_dict(self, step_out: Dict[str, torch.Tensor], batch_idx: int = 0) -> Dict[str, Any]:
        btns = step_out["buttons"][batch_idx].tolist()
        hb_idx = int(step_out["hotbar_idx"][batch_idx].item())
        return {
            "delta_yaw": round(float(step_out["delta_yaw"][batch_idx].item()), 2),
            "delta_pitch": round(float(step_out["delta_pitch"][batch_idx].item()), 2),
            "move_x": float(step_out["move_x"][batch_idx].item()),
            "move_z": float(step_out["move_z"][batch_idx].item()),
            "jump": bool(btns[0] >= 0.5),
            "sprint": bool(btns[1] >= 0.5),
            "sneak": bool(btns[2] >= 0.5),
            "attack": bool(btns[3] >= 0.5),
            "use_item": bool(btns[4] >= 0.5),
            "dig_block": bool(btns[5] >= 0.5),
            "drop_item": bool(btns[6] >= 0.5),
            "hotbar_slot": hb_idx - 1 if hb_idx > 0 else -1,  # -1 = keep, 0..8 = slot
            "state_value": round(float(step_out["value"][batch_idx].item()), 4),
            "feasibility": round(float(step_out["feasibility"][batch_idx].item()), 4),
        }

    def step_dict_to_action_tuple(self, d: Dict[str, Any]) -> list:
        """12-element flat tuple matching LockstepBridge STEP payload."""
        return [
            float(d["delta_yaw"]),
            float(d["delta_pitch"]),
            float(d["move_x"]),
            float(d["move_z"]),
            1.0 if d["jump"] else 0.0,
            1.0 if d["sprint"] else 0.0,
            1.0 if d["sneak"] else 0.0,
            1.0 if d["attack"] else 0.0,
            1.0 if d["use_item"] else 0.0,
            1.0 if d["dig_block"] else 0.0,
            1.0 if d["drop_item"] else 0.0,
            float(d["hotbar_slot"]),
        ]
