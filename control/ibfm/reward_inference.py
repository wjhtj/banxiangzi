"""Zero-shot reward inference on the Kuavo I-BFM hypersphere.

Implements z_R = project_to_sphere(sum_i r(s_beh_i) * B(s_beh_i)), matching
Roboparty/I-BFM-Code reward_inference.py for zero-shot skill extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .model import BEHAVIOR_DIM, KuavoIBFMModel, STAND_BASE_Z
from .spherical import project_to_sphere

BASIS_SKILLS = [
    "stand",
    "walk_fwd",
    "walk_bwd",
    "strafe_left",
    "strafe_right",
    "turn_left",
    "turn_right",
    "carry_stand",
    "carry_walk_fwd",
    "carry_walk_bwd",
    "carry_turn_left",
    "carry_turn_right",
]


def eval_skill_rewards(s_beh: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute non-negative behavior-space reward weights for each canonical skill."""
    vx = s_beh[:, 0]
    vy = s_beh[:, 1]
    vz = s_beh[:, 2]
    wz = s_beh[:, 3]
    dz = s_beh[:, 4]
    dupright = s_beh[:, 5]
    carry = s_beh[:, 6]

    posture = torch.exp(-(dz * dz) / 0.008 - (dupright * dupright) / 0.01 - (vz * vz) / 0.05)
    no_carry = torch.exp(-((carry - 0.0) ** 2) / 0.04)
    is_carry = torch.exp(-((carry - 1.0) ** 2) / 0.04)

    def vel_kernel(tx: float, ty: float, twz: float, sx: float = 0.015, sy: float = 0.015, sw: float = 0.04) -> torch.Tensor:
        return posture * torch.exp(-((vx - tx) ** 2) / sx - ((vy - ty) ** 2) / sy - ((wz - twz) ** 2) / sw)

    return {
        "stand": no_carry * vel_kernel(0.0, 0.0, 0.0, sx=0.005, sy=0.005, sw=0.01),
        "walk_fwd": no_carry * vel_kernel(0.45, 0.0, 0.0),
        "walk_bwd": no_carry * vel_kernel(-0.28, 0.0, 0.0),
        "strafe_left": no_carry * vel_kernel(0.0, 0.22, 0.0),
        "strafe_right": no_carry * vel_kernel(0.0, -0.22, 0.0),
        "turn_left": no_carry * vel_kernel(0.0, 0.0, 0.65),
        "turn_right": no_carry * vel_kernel(0.0, 0.0, -0.65),
        "carry_stand": is_carry * vel_kernel(0.0, 0.0, 0.0, sx=0.005, sy=0.005, sw=0.01),
        "carry_walk_fwd": is_carry * vel_kernel(0.32, 0.0, 0.0),
        "carry_walk_bwd": is_carry * vel_kernel(-0.22, 0.0, 0.0),
        "carry_turn_left": is_carry * vel_kernel(0.0, 0.0, 0.55),
        "carry_turn_right": is_carry * vel_kernel(0.0, 0.0, -0.55),
    }


@torch.no_grad()
def infer_skill_latents(
    model: KuavoIBFMModel,
    s_beh_samples: torch.Tensor,
    save_path: str | Path | None = None,
) -> Dict[str, np.ndarray]:
    """Infer hyperspherical latent z_R for every skill via B(s_beh)^T r."""
    model.eval()
    device = next(model.parameters()).device
    samples = s_beh_samples.to(device=device, dtype=torch.float32)
    if samples.shape[-1] != BEHAVIOR_DIM:
        raise ValueError(f"Expected s_beh dim {BEHAVIOR_DIM}, got {samples.shape[-1]}")

    b_embed = model.backward_map(samples)  # (N, z_dim)
    rewards = eval_skill_rewards(samples)

    out: Dict[str, np.ndarray] = {}
    for name, rew in rewards.items():
        weights = rew.unsqueeze(-1)
        z_raw = (weights * b_embed).sum(dim=0, keepdim=True)
        if float(z_raw.norm().item()) < 1e-6:
            raise RuntimeError(f"Reward inference collapsed for skill {name}")
        z_sphere = project_to_sphere(z_raw).squeeze(0)
        out[name] = z_sphere.detach().cpu().numpy().astype(np.float32)

    if save_path is not None:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_p, **out)

    return out


def sample_uniform_behavior_grid(num_samples: int = 80000, seed: int = 42) -> torch.Tensor:
    """Fallback dense behavior-space grid covering standing, walking, turning, and carrying."""
    rng = np.random.default_rng(seed)
    n_half = num_samples // 2
    s = np.zeros((num_samples, BEHAVIOR_DIM), dtype=np.float32)
    s[:, 0] = rng.uniform(-0.45, 0.70, size=num_samples)
    s[:, 1] = rng.uniform(-0.35, 0.35, size=num_samples)
    s[:, 2] = rng.normal(0.0, 0.04, size=num_samples)
    s[:, 3] = rng.uniform(-0.95, 0.95, size=num_samples)
    s[:, 4] = rng.normal(0.0, 0.025, size=num_samples)
    s[:, 5] = rng.normal(0.0, 0.03, size=num_samples)
    s[:n_half, 6] = 0.0
    s[n_half:, 6] = 1.0
    return torch.from_numpy(s)
