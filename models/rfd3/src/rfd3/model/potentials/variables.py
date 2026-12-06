"""Geometric variable mixins.

Each mixin implements `compute_variable(coords, index, compute_gradient)` that
extracts a scalar per-interaction value (distance / angle / dihedral) and,
optionally, its analytical gradient w.r.t. the K participating atoms.

Layout
------
- `coords`: (..., L, 3)
- `index`: LongTensor (K, P) selecting K atoms per interaction (P interactions)
- value: (..., P)
- gradient (when requested): (..., K, P, 3) — per-atom partial derivatives
"""

from __future__ import annotations

import torch
from torch import Tensor

_EPS_NORM = 1e-8
_EPS_SIN = 1e-6


def _gather(coords: Tensor, idx: Tensor) -> Tensor:
    """coords: (..., L, 3); idx: (P,) -> (..., P, 3)."""
    return coords.index_select(-2, idx)


class DistancePotential:
    """value = ||r_i - r_j||."""

    def compute_variable(self, coords: Tensor, index: Tensor, compute_gradient: bool = False):
        i, j = index[0], index[1]
        ri = _gather(coords, i)
        rj = _gather(coords, j)
        diff = ri - rj
        r = diff.norm(dim=-1).clamp(min=_EPS_NORM)
        if not compute_gradient:
            return r
        unit = diff / r.unsqueeze(-1)
        # gradient stacked over K=2: [grad_i, grad_j]
        grad = torch.stack((unit, -unit), dim=-3)  # (..., 2, P, 3)
        return r, grad


class AnglePotential:
    """value = θ in radians, j is the central atom (i-j-k)."""

    def compute_variable(self, coords: Tensor, index: Tensor, compute_gradient: bool = False):
        i, j, k = index[0], index[1], index[2]
        ri = _gather(coords, i)
        rj = _gather(coords, j)
        rk = _gather(coords, k)
        u = ri - rj
        v = rk - rj
        nu = u.norm(dim=-1).clamp(min=_EPS_NORM)
        nv = v.norm(dim=-1).clamp(min=_EPS_NORM)
        cos = (u * v).sum(dim=-1) / (nu * nv)
        cos = cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.arccos(cos)
        if not compute_gradient:
            return theta
        sin_t = torch.sin(theta).clamp(min=_EPS_SIN)
        u_hat = u / nu.unsqueeze(-1)
        v_hat = v / nv.unsqueeze(-1)
        # ∂θ/∂ri = -(v̂ - cosθ·û) / (|u|·sinθ)
        cos_e = cos.unsqueeze(-1)
        grad_i = -(v_hat - cos_e * u_hat) / (nu.unsqueeze(-1) * sin_t.unsqueeze(-1))
        grad_k = -(u_hat - cos_e * v_hat) / (nv.unsqueeze(-1) * sin_t.unsqueeze(-1))
        grad_j = -(grad_i + grad_k)
        grad = torch.stack((grad_i, grad_j, grad_k), dim=-3)
        return theta, grad


class DihedralPotential:
    """value = signed torsion phi (radians) for atoms i-j-k-l."""

    def compute_variable(self, coords: Tensor, index: Tensor, compute_gradient: bool = False):
        i, j, k, l = index[0], index[1], index[2], index[3]
        ri = _gather(coords, i)
        rj = _gather(coords, j)
        rk = _gather(coords, k)
        rl = _gather(coords, l)
        b1 = rj - ri
        b2 = rk - rj
        b3 = rl - rk
        n1 = torch.cross(b1, b2, dim=-1)
        n2 = torch.cross(b2, b3, dim=-1)
        b2_norm = b2.norm(dim=-1).clamp(min=_EPS_NORM)
        n1_norm_sq = (n1 * n1).sum(dim=-1).clamp(min=_EPS_NORM**2)
        n2_norm_sq = (n2 * n2).sum(dim=-1).clamp(min=_EPS_NORM**2)
        m1 = torch.cross(n1, b2 / b2_norm.unsqueeze(-1), dim=-1)
        x = (n1 * n2).sum(dim=-1)
        y = (m1 * n2).sum(dim=-1)
        phi = torch.atan2(y, x)
        if not compute_gradient:
            return phi
        # Standard analytic dihedral gradient (Bekker–Berendsen 1995).
        # With phi = atan2(y, x), n1 = b1×b2, n2 = b2×b3, b1=rj-ri, b2=rk-rj, b3=rl-rk:
        #   ∂φ/∂ri =  (|b2|/|n1|²) · n1
        #   ∂φ/∂rl = -(|b2|/|n2|²) · n2
        # The reference formulas use b1' = ri-rj = -b1 and b3' = rk-rl = -b3, so
        # f = b1'·b2/|b2|² = -b1·b2/|b2|² and g = b3'·b2/|b2|² = -b3·b2/|b2|².
        # Then  ∂φ/∂rj = (f - 1)·∂φ/∂ri - g·∂φ/∂rl
        # and   ∂φ/∂rk = -(∂φ/∂ri + ∂φ/∂rj + ∂φ/∂rl) (translation invariance).
        b2n = b2_norm
        grad_i = (b2n / n1_norm_sq).unsqueeze(-1) * n1
        grad_l = -(b2n / n2_norm_sq).unsqueeze(-1) * n2
        f = -(b1 * b2).sum(dim=-1) / (b2n * b2n)
        g = -(b3 * b2).sum(dim=-1) / (b2n * b2n)
        grad_j = (f - 1.0).unsqueeze(-1) * grad_i - g.unsqueeze(-1) * grad_l
        grad_k = -(grad_i + grad_j + grad_l)
        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=-3)
        return phi, grad
