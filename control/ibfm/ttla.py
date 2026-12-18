"""Direction 3: Test-Time Latent Adaptation on S^{63} (Spherical TTLA).

Online Riemannian tangent-space calibration of I-BFM skill latents using
pure onboard velocity/EKF feedback (zero simulation ground truth) and
frozen policy weights. Eliminates systematic gain drift, deadbands, and
payload-induced turning/walking bias in milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .model import Z_DIM
from .spherical import sphere_exp_map, sphere_log_map, sphere_parallel_transport


@dataclass
class TTLATelemetry:
    """Live diagnostic snapshot of S^{63} online adaptation."""

    enabled: bool = True
    delta_norm: float = 0.0
    geodesic_angle_deg: float = 0.0
    err_vx: float = 0.0
    err_vy: float = 0.0
    err_wz: float = 0.0


class SphericalTTLA:
    """Online tangent-space skill latent adapter on the hypersphere S^{Z_DIM-1}."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        trust_radius: float = 1.45,
        leak_gamma: float = 0.94,
        eta_vx: float = 0.22,
        eta_vy: float = 0.10,
        eta_wz: float = 0.18,
        ema_alpha: float = 0.30,
        device: str | torch.device = "cpu",
    ) -> None:
        self.z_dim = int(z_dim)
        self.radius = float(np.sqrt(float(z_dim)))
        self.trust_radius = float(trust_radius)
        self.leak_gamma = float(leak_gamma)
        self.eta_vx = float(eta_vx)
        self.eta_vy = float(eta_vy)
        self.eta_wz = float(eta_wz)
        self.ema_alpha = float(ema_alpha)
        self.device = torch.device(device)

        self.prev_z_nom: torch.Tensor | None = None
        self.delta_z = torch.zeros((1, self.z_dim), device=self.device, dtype=torch.float32)
        self.err_ema = np.zeros(3, dtype=np.float64)
        self.telemetry = TTLATelemetry()

    def reset(self) -> None:
        self.prev_z_nom = None
        self.delta_z.zero_()
        self.err_ema[:] = 0.0
        self.telemetry = TTLATelemetry()

    def _unit_tangent(self, z_base: torch.Tensor, z_skill: torch.Tensor) -> torch.Tensor:
        t = sphere_log_map(z_base, z_skill)
        return F.normalize(t, dim=-1, eps=1e-7)

    @torch.no_grad()
    def adapt(
        self,
        z_nominal: torch.Tensor,
        skill_latents: Dict[str, torch.Tensor],
        cmd_vel: np.ndarray,
        est_vel: np.ndarray,
        carrying: bool,
    ) -> torch.Tensor:
        """Transport delta_z -> update from tracking error -> clip trust region -> Exp map."""
        if self.prev_z_nom is not None:
            self.delta_z = sphere_parallel_transport(self.prev_z_nom, z_nominal, self.delta_z)
        self.prev_z_nom = z_nominal.detach().clone()

        vx_c, vy_c, wz_c = float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2])
        vx_e, vy_e, wz_e = float(est_vel[0]), float(est_vel[1]), float(est_vel[2])

        raw_err = np.array([vx_c - vx_e, vy_c - vy_e, wz_c - wz_e], dtype=np.float64)
        self.err_ema = (1.0 - self.ema_alpha) * self.err_ema + self.ema_alpha * raw_err

        moving = (abs(vx_c) > 0.04) or (abs(vy_c) > 0.04) or (abs(wz_c) > 0.06)
        if not moving:
            self.delta_z.mul_(0.82)
        else:
            grad = torch.zeros_like(self.delta_z)
            ex, ey, ew = float(self.err_ema[0]), float(self.err_ema[1]), float(self.err_ema[2])

            if abs(vx_c) > 0.04 or abs(ex) > 0.06:
                kx = ("carry_walk_fwd" if carrying else "walk_fwd") if ex >= 0.0 else ("carry_walk_bwd" if carrying else "walk_bwd")
                if kx in skill_latents:
                    grad = grad + self.eta_vx * min(abs(ex), 0.35) * self._unit_tangent(z_nominal, skill_latents[kx])

            if (not carrying) and abs(vy_c) > 0.04:
                ky = "strafe_left" if ey >= 0.0 else "strafe_right"
                if ky in skill_latents:
                    grad = grad + self.eta_vy * min(abs(ey), 0.25) * self._unit_tangent(z_nominal, skill_latents[ky])

            if abs(wz_c) > 0.06 or abs(ew) > 0.08:
                kw = ("carry_turn_left" if carrying else "turn_left") if ew >= 0.0 else ("carry_turn_right" if carrying else "turn_right")
                if kw not in skill_latents:
                    kw = "turn_left" if ew >= 0.0 else "turn_right"
                if kw in skill_latents:
                    grad = grad + self.eta_wz * min(abs(ew), 0.50) * self._unit_tangent(z_nominal, skill_latents[kw])

            self.delta_z = self.leak_gamma * self.delta_z + grad

        # Geodesic trust-region projection so adapted latent stays safely near trained skill manifold
        norm = float(torch.linalg.vector_norm(self.delta_z, dim=-1).item())
        if norm > self.trust_radius:
            self.delta_z.mul_(self.trust_radius / norm)
            norm = self.trust_radius

        angle_deg = float(np.degrees(norm / self.radius))
        self.telemetry = TTLATelemetry(
            enabled=True,
            delta_norm=norm,
            geodesic_angle_deg=angle_deg,
            err_vx=float(self.err_ema[0]),
            err_vy=float(self.err_ema[1]),
            err_wz=float(self.err_ema[2]),
        )
        return sphere_exp_map(z_nominal, self.delta_z)
