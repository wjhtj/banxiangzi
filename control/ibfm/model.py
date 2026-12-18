"""Kuavo 4 Pro I-BFM Architecture: Forward-Backward Representation + Sphere-Log Actor."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from .spherical import project_to_sphere, sphere_log_map

LEG_JOINTS = [
    "leg_l1_joint", "leg_l2_joint", "leg_l3_joint", "leg_l4_joint", "leg_l5_joint", "leg_l6_joint",
    "leg_r1_joint", "leg_r2_joint", "leg_r3_joint", "leg_r4_joint", "leg_r5_joint", "leg_r6_joint",
]

ARM_JOINTS = [
    "zarm_l1_joint", "zarm_l2_joint", "zarm_l3_joint", "zarm_l4_joint",
    "zarm_l5_joint", "zarm_l6_joint", "zarm_l7_joint",
    "zarm_r1_joint", "zarm_r2_joint", "zarm_r3_joint", "zarm_r4_joint",
    "zarm_r5_joint", "zarm_r6_joint", "zarm_r7_joint",
]

LEG_Q_DEFAULT = np.array([0.0, 0.0, -0.24, 0.48, -0.24, 0.0] * 2, dtype=np.float32)

ARM_Q_SAFE = np.array(
    [
        0.05, 0.14, 0.0, -0.32, 0.0, 0.0, 0.0,
        0.05, -0.14, 0.0, -0.32, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)
ARM_Q_READY = np.array(
    [
        -0.04, 0.10, 0.0, -1.75, 0.0, 0.0, 0.0,
        -0.04, -0.10, 0.0, -1.75, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)
ARM_Q_CARRY = np.array(
    [
        -0.55, 0.12, 0.08, -1.35, 0.0, 0.0, 0.0,
        -0.55, -0.12, -0.08, -1.35, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

KP_LEG = np.array([160.0, 60.0, 160.0, 220.0, 80.0, 50.0] * 2, dtype=np.float32)
KD_LEG = np.array([8.0, 3.0, 8.0, 10.0, 4.0, 3.0] * 2, dtype=np.float32)
TORQUE_LIMITS_LEG = np.array([127.0, 22.2, 72.0, 135.0, 46.0, 30.0] * 2, dtype=np.float32)

STAND_BASE_Z = 0.866
ACTION_SCALE = 0.30
POLICY_DT = 0.02
GAIT_FREQ_HZ = 1.45
HISTORY_LEN = 4
ACTION_DIM = 12
PROP_DIM = 44  # ang_vel(3) + proj_grav(3) + dq_pos(12) + dq_vel(12) + last_act(12) + gait_phase_sc(2)
ARM_CTX_DIM = 15  # arm_q_delta(14) + carrying_flag(1)
BEHAVIOR_DIM = 7  # [vx, vy, vz, wz, pelvis_z - STAND_BASE_Z, upright - 1, carrying]
Z_DIM = 64
PRIVILEGED_EXTRA_DIM = 7  # [vx, vy, vz, pelvis_z - STAND_BASE_Z, l_contact, r_contact, wrist_load]
PRIVILEGED_DIM = PRIVILEGED_EXTRA_DIM + PROP_DIM + HISTORY_LEN * PROP_DIM + ARM_CTX_DIM


class RunningNormalizer(nn.Module):
    """Streaming feature normalizer with persistent running mean/variance buffers."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 8.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("var", torch.ones(self.dim))
        self.register_buffer("count", torch.tensor(1.0))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.reshape(-1, self.dim)
        batch_count = float(flat.shape[0])
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = float(self.count.item()) + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (float(self.count.item()) * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot_count).clamp_min(self.eps))
        self.count.fill_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        return ((x - self.mean) / std).clamp(-self.clip, self.clip)


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block modeled on I-BFM actor/forward networks."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class KuavoIBFMModel(nn.Module):
    """Joint I-BFM (Backward B, Distilled B_obs, Forward F, Sphere-Log Actor, Critic)."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden_dim: int = 512,
        fb_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.history_dim = HISTORY_LEN * PROP_DIM
        self.obs_enc_dim = PROP_DIM + self.history_dim + ARM_CTX_DIM
        self.prop_norm = RunningNormalizer(PROP_DIM)
        # Scale behavior dimensions [vx, vy, vz, wz, dz, dupright, carry] to comparable variance on S^{z_dim-1}
        self.register_buffer("beh_scale", torch.tensor([3.5, 4.0, 1.5, 2.5, 3.0, 3.0, 1.0], dtype=torch.float32))

        # Behavior-to-hypersphere backward map B(s_beh) -> S^{z_dim - 1}
        self.backward_net = nn.Sequential(
            nn.Linear(BEHAVIOR_DIM, fb_hidden_dim),
            nn.SiLU(),
            nn.Linear(fb_hidden_dim, fb_hidden_dim),
            nn.SiLU(),
            nn.Linear(fb_hidden_dim, self.z_dim),
        )
        # Auxiliary linear decoder (training only) anchoring bijective geometry on S^{z_dim-1}
        self.beh_decoder = nn.Linear(self.z_dim, BEHAVIOR_DIM)

        # Distilled proprioceptive backward encoder B_obs(s_prop, h, arm_ctx) -> S^{z_dim - 1}
        # Enables ground-truth-free deployment from onboard IMU + encoders only.
        self.obs_backward_net = nn.Sequential(
            nn.Linear(self.obs_enc_dim, fb_hidden_dim),
            nn.LayerNorm(fb_hidden_dim),
            nn.SiLU(),
            nn.Linear(fb_hidden_dim, fb_hidden_dim),
            nn.SiLU(),
            nn.Linear(fb_hidden_dim, self.z_dim),
        )

        # Twin Forward representation heads F(s, h, arm_ctx, a, z) -> R^{z_dim}
        fwd_in_dim = self.obs_enc_dim + ACTION_DIM + self.z_dim
        self.forward_1 = nn.Sequential(
            nn.Linear(fwd_in_dim, fb_hidden_dim),
            nn.LayerNorm(fb_hidden_dim),
            nn.SiLU(),
            ResidualMLPBlock(fb_hidden_dim),
            nn.Linear(fb_hidden_dim, self.z_dim),
        )
        self.forward_2 = nn.Sequential(
            nn.Linear(fwd_in_dim, fb_hidden_dim),
            nn.LayerNorm(fb_hidden_dim),
            nn.SiLU(),
            ResidualMLPBlock(fb_hidden_dim),
            nn.Linear(fb_hidden_dim, self.z_dim),
        )

        # Sphere-log conditioned Residual MLP Actor
        actor_in_dim = self.obs_enc_dim + 2 * self.z_dim
        self.actor_in = nn.Sequential(
            nn.Linear(actor_in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.actor_blocks = nn.Sequential(
            ResidualMLPBlock(hidden_dim),
            ResidualMLPBlock(hidden_dim),
            ResidualMLPBlock(hidden_dim),
        )
        self.actor_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )
        # Zero-init final action projection gently stabilizes early standing
        nn.init.orthogonal_(self.actor_out[-1].weight, gain=0.02)
        nn.init.zeros_(self.actor_out[-1].bias)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -1.15))

        # Asymmetric privileged PPO Critic
        critic_in_dim = PRIVILEGED_DIM + self.z_dim
        self.critic_net = nn.Sequential(
            nn.Linear(critic_in_dim, hidden_dim),
            nn.SiLU(),
            ResidualMLPBlock(hidden_dim),
            ResidualMLPBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def normalize_prop_and_history(
        self, s_prop: torch.Tensor, history: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_prop = self.prop_norm(s_prop)
        hist_reshaped = history.view(*history.shape[:-1], HISTORY_LEN, PROP_DIM)
        norm_hist = self.prop_norm(hist_reshaped).reshape(*history.shape[:-1], self.history_dim)
        return norm_prop, norm_hist

    def backward_map(self, s_beh: torch.Tensor) -> torch.Tensor:
        return project_to_sphere(self.backward_net(s_beh * self.beh_scale))

    def obs_backward_map(
        self, s_prop: torch.Tensor, history: torch.Tensor, arm_ctx: torch.Tensor
    ) -> torch.Tensor:
        norm_prop, norm_hist = self.normalize_prop_and_history(s_prop, history)
        feat = torch.cat([norm_prop, norm_hist, arm_ctx], dim=-1)
        return project_to_sphere(self.obs_backward_net(feat))

    def forward_maps(
        self,
        s_prop: torch.Tensor,
        history: torch.Tensor,
        arm_ctx: torch.Tensor,
        action: torch.Tensor,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_prop, norm_hist = self.normalize_prop_and_history(s_prop, history)
        z_unit = z / math.sqrt(float(self.z_dim))
        feat = torch.cat([norm_prop, norm_hist, arm_ctx, action, z_unit], dim=-1)
        return self.forward_1(feat), self.forward_2(feat)

    def actor_mean(
        self,
        s_prop: torch.Tensor,
        history: torch.Tensor,
        arm_ctx: torch.Tensor,
        z: torch.Tensor,
        detach_b_obs: bool = True,
    ) -> torch.Tensor:
        norm_prop, norm_hist = self.normalize_prop_and_history(s_prop, history)
        feat = torch.cat([norm_prop, norm_hist, arm_ctx], dim=-1)
        b_obs = project_to_sphere(self.obs_backward_net(feat))
        if detach_b_obs:
            b_obs = b_obs.detach()
        log_prompt = sphere_log_map(b_obs, z)
        z_unit = z / math.sqrt(float(self.z_dim))
        x = torch.cat([feat, log_prompt, z_unit], dim=-1)
        h = self.actor_blocks(self.actor_in(x))
        return self.actor_out(h)

    def critic_value(
        self,
        s_prop: torch.Tensor,
        history: torch.Tensor,
        arm_ctx: torch.Tensor,
        priv_extra: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        norm_prop, norm_hist = self.normalize_prop_and_history(s_prop, history)
        z_unit = z / math.sqrt(float(self.z_dim))
        x = torch.cat([priv_extra, norm_prop, norm_hist, arm_ctx, z_unit], dim=-1)
        return self.critic_net(x).squeeze(-1)
