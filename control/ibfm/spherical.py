"""Hyperspherical geometry primitives matching Roboparty/I-BFM-Code."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def project_to_sphere(z: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Normalize latent vectors onto the hypersphere of radius sqrt(z_dim)."""
    if z.shape[-1] < 2:
        raise ValueError("Latent dimension must be at least 2")
    radius = math.sqrt(float(z.shape[-1]))
    return radius * F.normalize(z, dim=-1, eps=eps)


def sphere_log_map(base: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Map target to the tangent space at base while retaining geodesic arc length.

    Directly adapted from Roboparty/I-BFM-Code (humanoidverse/agents/spherical.py):
    log_x(y) = R * theta * (y - cos(theta)*x) / sin(theta), where R = sqrt(z_dim).
    """
    if base.shape != target.shape:
        raise ValueError(f"sphere_log_map shape mismatch: base={base.shape}, target={target.shape}")
    if base.shape[-1] < 2:
        raise ValueError("sphere_log_map requires a latent dimension of at least 2")

    radius = math.sqrt(float(base.shape[-1]))
    x = F.normalize(base, dim=-1, eps=eps)
    y = F.normalize(target, dim=-1, eps=eps)
    cosine = (x * y).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    tangent = y - cosine * x
    sine = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
    theta = torch.atan2(sine, cosine)

    basis_index = x.abs().argmin(dim=-1, keepdim=True)
    basis = torch.zeros_like(x).scatter_(-1, basis_index, 1.0)
    antipodal_direction = F.normalize(basis - (basis * x).sum(dim=-1, keepdim=True) * x, dim=-1, eps=eps)
    direction = tangent / sine.clamp_min(eps)
    direction = torch.where((sine <= eps) & (cosine < 0.0), antipodal_direction, direction)
    return radius * theta * direction


def sphere_exp_map(base: torch.Tensor, tangent: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Riemannian exponential map Exp_base(tangent) on the radius sqrt(z_dim) hypersphere."""
    if base.shape != tangent.shape:
        raise ValueError(f"sphere_exp_map shape mismatch: base={base.shape}, tangent={tangent.shape}")
    radius = math.sqrt(float(base.shape[-1]))
    x = F.normalize(base, dim=-1, eps=eps)
    v_tan = tangent - (tangent * x).sum(dim=-1, keepdim=True) * x
    v_norm = torch.linalg.vector_norm(v_tan, dim=-1, keepdim=True)
    theta = (v_norm / radius).clamp(max=math.pi)
    v_dir = v_tan / v_norm.clamp_min(eps)
    out = radius * (torch.cos(theta) * x + torch.sin(theta) * v_dir)
    return torch.where(v_norm <= eps, radius * x, out)


def sphere_parallel_transport(
    base: torch.Tensor,
    target: torch.Tensor,
    vec: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Parallel-transport tangent vector vec from T_base S^{d-1} to T_target S^{d-1}."""
    x = F.normalize(base, dim=-1, eps=eps)
    y = F.normalize(target, dim=-1, eps=eps)
    v_tan = vec - (vec * x).sum(dim=-1, keepdim=True) * x
    denom = (1.0 + (x * y).sum(dim=-1, keepdim=True)).clamp_min(eps)
    v_pt = v_tan - ((v_tan * y).sum(dim=-1, keepdim=True) / denom) * (x + y)
    # Re-orthogonalize numerically to T_target S^{d-1} and preserve norm
    v_pt = v_pt - (v_pt * y).sum(dim=-1, keepdim=True) * y
    orig_norm = torch.linalg.vector_norm(v_tan, dim=-1, keepdim=True)
    pt_norm = torch.linalg.vector_norm(v_pt, dim=-1, keepdim=True)
    return torch.where(pt_norm > eps, v_pt * (orig_norm / pt_norm.clamp_min(eps)), torch.zeros_like(v_pt))


def blend_sphere_latents(
    latents: Sequence[torch.Tensor],
    weights: Sequence[float],
    eps: float = 1e-7,
) -> torch.Tensor:
    """Blend multiple spherical latents cleanly and re-project onto the hypersphere."""
    if len(latents) == 0 or len(latents) != len(weights):
        raise ValueError("latents and weights must be non-empty and have equal length")
    acc = torch.zeros_like(latents[0])
    for z, w in zip(latents, weights):
        if abs(float(w)) > 0.0:
            acc = acc + float(w) * z
    if float(torch.linalg.vector_norm(acc, dim=-1).max().item()) <= eps:
        acc = latents[0].clone()
    return project_to_sphere(acc, eps=eps)
