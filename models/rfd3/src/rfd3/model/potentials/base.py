"""Potential base classes (mirrors boltz/src/boltz/model/potentials/potentials.py).

Contracts
---------
A `Potential` exposes:
- `compute(coords, feats, parameters) -> Tensor[..., 1]` — scalar energy per batch
- `compute_gradient(coords, feats, parameters) -> Tensor[..., L, 3]` — per-atom grad
- `compute_parameters(t) -> dict` — resolves any `ParameterSchedule` values

Concrete subclasses provide:
- `compute_args(feats, parameters) -> (index, args, com_args, ref_args, operator_args)`
- `compute_function(value, *args, compute_derivative=False)` — energy or its derivative
- `compute_variable(coords, index, compute_gradient=False)` — geometry value + gradient

`index` shape `(K, P)` selects K atoms per interaction (K=2 distance, K=3 angle,
K=4 dihedral). Empty `index` (P=0) triggers an early-exit returning zeros.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import Tensor

from .schedules import ParameterSchedule


class Potential(ABC):
    def __init__(
        self,
        parameters: Optional[dict] = None,
    ):
        self.parameters = parameters

    # ------------------------------------------------------------------
    # Schedule resolution
    # ------------------------------------------------------------------

    def compute_parameters(self, t: float) -> Optional[dict]:
        if self.parameters is None:
            return None
        return {
            name: (val.compute(t) if isinstance(val, ParameterSchedule) else val)
            for name, val in self.parameters.items()
        }

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    @abstractmethod
    def compute_args(self, feats: dict, parameters: dict):  # pragma: no cover
        """Return (index, args, com_args, ref_args, operator_args).

        - index: LongTensor of shape (K, P)
        - args: tuple consumed by `compute_function`
        - com_args: None or (com_index, atom_pad_mask) for COM reduction
        - ref_args: None or (ref_coords, ref_mask, ref_atom_index, ref_token_index)
        - operator_args: None or (negation_mask, union_index) for soft-min reduction
        """
        ...

    @abstractmethod
    def compute_function(self, value, *args, compute_derivative: bool = False):  # pragma: no cover
        """Energy or its derivative w.r.t. `value`."""
        ...

    @abstractmethod
    def compute_variable(self, coords: Tensor, index: Tensor, compute_gradient: bool = False):  # pragma: no cover
        """Compute geometric variable from coords; optionally return gradients."""
        ...

    # ------------------------------------------------------------------
    # Helpers shared by compute / compute_gradient
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_com(coords: Tensor, com_args) -> Tensor:
        com_index, atom_pad_mask = com_args
        unpad_idx = com_index[atom_pad_mask]
        unpad_coords = coords[..., atom_pad_mask, :]
        out_shape = (*unpad_coords.shape[:-2], int(unpad_idx.max().item()) + 1, 3)
        out = torch.zeros(out_shape, device=coords.device, dtype=coords.dtype)
        out = out.scatter_reduce(
            -2,
            unpad_idx.unsqueeze(-1).expand_as(unpad_coords),
            unpad_coords,
            reduce="mean",
            include_self=False,
        )
        return out

    # ------------------------------------------------------------------
    # Energy
    # ------------------------------------------------------------------

    def compute(self, coords: Tensor, feats: dict, parameters: dict) -> Tensor:
        index, args, com_args, ref_args, operator_args = self.compute_args(feats, parameters)
        if index.shape[1] == 0:
            return torch.zeros(coords.shape[:-2], device=coords.device, dtype=coords.dtype)

        if com_args is not None:
            coords = self._apply_com(coords, com_args)
        if ref_args is not None:
            ref_atom_index = ref_args[2]
            coords = coords[..., ref_atom_index, :]

        value = self.compute_variable(coords, index, compute_gradient=False)
        energy = self.compute_function(value, *args, compute_derivative=False)

        if operator_args is not None:
            _, union_index = operator_args
            lam = parameters["union_lambda"]
            G = int(union_index.max().item()) + 1
            neg_exp = torch.exp(-lam * energy)
            Z = torch.zeros((*energy.shape[:-1], G), device=energy.device, dtype=energy.dtype)
            Z = Z.scatter_reduce(
                -1,
                union_index.expand_as(neg_exp),
                neg_exp,
                reduce="sum",
                include_self=False,
            )
            denom = Z[..., union_index]
            soft = torch.where(denom > 0, neg_exp / denom, torch.zeros_like(neg_exp))
            return (energy * soft).sum(dim=-1)

        return energy.sum(dim=tuple(range(1, energy.dim()))) if energy.dim() > 1 else energy.sum()

    # ------------------------------------------------------------------
    # Gradient
    # ------------------------------------------------------------------

    def compute_gradient(self, coords: Tensor, feats: dict, parameters: dict) -> Tensor:
        index, args, com_args, ref_args, operator_args = self.compute_args(feats, parameters)
        if index.shape[1] == 0:
            return torch.zeros_like(coords)

        atom_coords = coords  # original layout (used to scatter-back)
        if com_args is not None:
            coords = self._apply_com(coords, com_args)
        if ref_args is not None:
            ref_atom_index = ref_args[2]
            coords = coords[..., ref_atom_index, :]

        value, dvalue = self.compute_variable(coords, index, compute_gradient=True)
        # `dvalue` shape: (..., K, P, 3) — partial derivatives of `value` wrt each of K atoms
        denergy = self.compute_function(value, *args, compute_derivative=True)
        # `denergy` shape: (..., P) — derivative of energy wrt scalar value

        if operator_args is not None:
            # softmin reduction; recompute energy/soft to apply chain rule
            energy = self.compute_function(value, *args, compute_derivative=False)
            _, union_index = operator_args
            lam = parameters["union_lambda"]
            G = int(union_index.max().item()) + 1
            neg_exp = torch.exp(-lam * energy)
            Z = torch.zeros((*energy.shape[:-1], G), device=energy.device, dtype=energy.dtype)
            Z = Z.scatter_reduce(
                -1,
                union_index.expand_as(neg_exp),
                neg_exp,
                reduce="sum",
                include_self=False,
            )
            denom = Z[..., union_index]
            soft = torch.where(denom > 0, neg_exp / denom, torch.zeros_like(neg_exp))
            # f = soft-min energy per group
            f_per_group = torch.zeros_like(Z)
            f_per_group = f_per_group.scatter_reduce(
                -1,
                union_index.expand_as(neg_exp),
                energy * soft,
                reduce="sum",
                include_self=False,
            )
            f = f_per_group[..., union_index]
            # d softmin_energy / d e_p = w_p * (1 + λ·(f - e_p))
            chain = soft * (1.0 + lam * (f - energy))
            denergy = denergy * chain

        # Tile denergy across K atoms and multiply by partial derivatives.
        # dvalue: (..., K, P, 3); denergy: (..., P) -> (..., 1, P, 1)
        prod = dvalue * denergy.unsqueeze(-2).unsqueeze(-1)
        # Sum any extra leading dims down to (B, K, P, 3) if needed
        # (we keep the layout consistent with `coords.shape[:-2]`)
        K, P = index.shape
        # Flatten K and P into one axis for scatter
        flat_idx = index.reshape(-1)  # (K*P,)
        flat_idx = flat_idx.unsqueeze(-1).expand((*coords.shape[:-2], K * P, 3))
        flat_prod = prod.reshape((*prod.shape[:-3], K * P, 3))

        grad_atom = torch.zeros_like(coords).scatter_reduce(
            -2,
            flat_idx,
            flat_prod,
            reduce="sum",
            include_self=False,
        )

        if ref_args is not None:
            ref_token_index = ref_args[3]
            grad_atom = grad_atom[..., ref_token_index, :]
        if com_args is not None:
            com_index, atom_pad_mask = com_args
            # expand per-group gradient back to per-atom layout
            full = torch.zeros_like(atom_coords)
            full[..., atom_pad_mask, :] = grad_atom[..., com_index[atom_pad_mask], :]
            grad_atom = full

        return grad_atom
