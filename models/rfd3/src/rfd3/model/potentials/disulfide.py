"""TMol's canonical L-Cys/L-Cys disulfide potential for RFD3.

Atom indices are populated by
``rfd3.transforms.disulfide.AddDisulfideTokenBondFeats`` and forwarded through
the trainer:

- `disulfide_atom_index_pairs`        : SG-SG pairs
- `disulfide_atom_index_quads`        : CB-SG-SG-CB quads
- `disulfide_atom_index_angle_triples`: (CB,SG,SG) triples for ∠Cβ-Sγ-Sγ
- `disulfide_atom_index_chi2_quads`   : CA-CB-SG-SG quads
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .base import Potential
from .variables import (
    AnglePotential,
    DihedralPotential,
    DistancePotential,
)

# TMol's canonical L-Cys/L-Cys disulfide parameters, copied verbatim from
# tmol/database/default/scoring/disulfide.yaml.  Keeping these values next to
# the implementation makes it possible to audit the port independently of a
# local TMol installation.
_TMOL_DISULFIDE_PARAMS = {
    "d_location": 2.01,
    "d_scale": 0.08,
    "d_shape": 6.0,
    "a_logA": -419.8120,
    "a_kappa": 419.7,
    "a_mu": 1.8189,
    "dss_logA": (-32.9599, -23.3471),
    "dss_kappa": (30.9053, 20.9805),
    "dss_mu": (-1.5026, 1.6125),
    "dcs_logA": (-15.8644, -16.9017, -7.0219),
    "dcs_kappa": (13.3778, 13.6370, 2.9327),
    "dcs_mu": (-1.2601, 1.3618, -3.0115),
    "wt_dih_ss": 0.1,
    "wt_dih_cs": 0.1,
    "wt_ang": 0.1,
    "wt_len": 0.1,
    "shift": 2.0,
}


def _empty_index(K: int, device) -> Tensor:
    return torch.empty((K, 0), dtype=torch.long, device=device)


def _stack_pairs(index_list, K: int, device) -> Tensor:
    """index_list: list/tuple of K-tuples or empty. Returns LongTensor (K, P)."""
    if index_list is None or len(index_list) == 0:
        return _empty_index(K, device)
    arr = torch.as_tensor(index_list, dtype=torch.long, device=device)
    if arr.numel() == 0:
        return _empty_index(K, device)
    if arr.dim() == 2 and arr.shape[1] == K:
        return arr.t().contiguous()
    if arr.dim() == 2 and arr.shape[0] == K:
        return arr.contiguous()
    raise ValueError(f"unexpected index_list shape {arr.shape} for K={K}")


def _coerce_indices(feats: dict, key: str, K: int, device) -> Tensor:
    raw = feats.get(key)
    return _stack_pairs(raw, K=K, device=device)


# ---------------------------------------------------------------------------
# Exact TMol disulfide score (canonical L-Cys/L-Cys)
# ---------------------------------------------------------------------------


class SSTmolDisulfidePotential(Potential):
    """Native-PyTorch port of TMol's full canonical disulfide score.

    The score is evaluated over ``CA1-CB1-SG1-SG2-CB2-CA2`` and is exactly
    the sum used by TMol: distance + two angles + bimodal chi3 + two trimodal
    chi2 terms, including TMol's term weights and constant shift.

    RFD3's local signed-dihedral convention is the negative of TMol's
    convention.  Dihedral values and their derivatives are therefore negated
    before applying TMol's published mixture parameters.
    """

    tmol_parameters = _TMOL_DISULFIDE_PARAMS
    _density_floor = math.exp(-20.0)

    # The base class is an ABC geared toward one-variable potentials.  This
    # composite potential overrides compute/compute_gradient, while these
    # methods satisfy the interface and intentionally remain unreachable.
    def compute_args(self, feats: dict, parameters: dict):  # pragma: no cover
        raise NotImplementedError("SSTmolDisulfidePotential is a composite potential")

    def compute_function(
        self, value, *args, compute_derivative: bool = False
    ):  # pragma: no cover
        raise NotImplementedError("SSTmolDisulfidePotential is a composite potential")

    def compute_variable(
        self, coords: Tensor, index: Tensor, compute_gradient: bool = False
    ):  # pragma: no cover
        raise NotImplementedError("SSTmolDisulfidePotential is a composite potential")

    @staticmethod
    def _sum_last(value: Tensor) -> Tensor:
        return value.sum(dim=-1)

    @classmethod
    def _distance_energy_derivative(cls, distance: Tensor) -> tuple[Tensor, Tensor]:
        p = cls.tmol_parameters
        z = (distance - p["d_location"]) / p["d_scale"]
        erfc_arg = -p["d_shape"] * z / math.sqrt(2.0)
        denominator = torch.special.erfc(erfc_arg) + cls._density_floor
        energy = 0.5 * z.square() - torch.log(denominator)
        derivative = z / p["d_scale"] - (
            torch.exp(-0.5 * z.square() * p["d_shape"] ** 2)
            * math.sqrt(2.0 / math.pi)
            * p["d_shape"]
        ) / (p["d_scale"] * denominator)
        return p["wt_len"] * energy, p["wt_len"] * derivative

    @classmethod
    def _angle_energy_derivative(cls, angle: Tensor) -> tuple[Tensor, Tensor]:
        p = cls.tmol_parameters
        delta = angle - p["a_mu"]
        energy = p["wt_ang"] * (-p["a_logA"] - p["a_kappa"] * torch.cos(delta))
        derivative = p["wt_ang"] * p["a_kappa"] * torch.sin(delta)
        return energy, derivative

    @classmethod
    def _mixture_energy_derivative(
        cls,
        local_angle: Tensor,
        log_a: tuple[float, ...],
        kappa: tuple[float, ...],
        mu: tuple[float, ...],
        weight: float,
    ) -> tuple[Tensor, Tensor]:
        # Convert RFD3's torsion convention to the convention used by TMol.
        angle = -local_angle
        log_a_t = local_angle.new_tensor(log_a)
        kappa_t = local_angle.new_tensor(kappa)
        mu_t = local_angle.new_tensor(mu)
        delta = angle.unsqueeze(-1) - mu_t
        components = torch.exp(log_a_t + kappa_t * torch.cos(delta))
        density = cls._density_floor + components.sum(dim=-1)
        energy = -weight * torch.log(density)
        denergy_d_tmol_angle = (
            weight * (components * kappa_t * torch.sin(delta)).sum(dim=-1) / density
        )
        # Chain rule through angle_tmol = -angle_rfd3.
        return energy, -denergy_d_tmol_angle

    @classmethod
    def _chi3_energy_derivative(cls, angle: Tensor) -> tuple[Tensor, Tensor]:
        p = cls.tmol_parameters
        return cls._mixture_energy_derivative(
            angle, p["dss_logA"], p["dss_kappa"], p["dss_mu"], p["wt_dih_ss"]
        )

    @classmethod
    def _chi2_energy_derivative(cls, angle: Tensor) -> tuple[Tensor, Tensor]:
        p = cls.tmol_parameters
        return cls._mixture_energy_derivative(
            angle, p["dcs_logA"], p["dcs_kappa"], p["dcs_mu"], p["wt_dih_cs"]
        )

    @staticmethod
    def _scatter_variable_gradient(
        coords: Tensor,
        index: Tensor,
        dvariable: Tensor,
        denergy: Tensor,
    ) -> Tensor:
        """Scatter one geometry term's coordinate derivatives to all atoms."""
        k_atoms, n_interactions = index.shape
        product = dvariable * denergy.unsqueeze(-2).unsqueeze(-1)
        flat_index = (
            index.reshape(-1)
            .unsqueeze(-1)
            .expand((*coords.shape[:-2], k_atoms * n_interactions, 3))
        )
        flat_product = product.reshape(
            (*coords.shape[:-2], k_atoms * n_interactions, 3)
        )
        return torch.zeros_like(coords).scatter_reduce(
            -2, flat_index, flat_product, reduce="sum", include_self=False
        )

    @staticmethod
    def _validate_counts(
        pairs: Tensor, angles: Tensor, chi3: Tensor, chi2: Tensor
    ) -> None:
        n = pairs.shape[1]
        counts = (angles.shape[1], chi3.shape[1], chi2.shape[1])
        expected = (2 * n, n, 2 * n)
        if counts != expected:
            raise ValueError(
                "incomplete/misaligned disulfide atom indices: "
                f"got pairs={n}, angles={counts[0]}, chi3={counts[1]}, "
                f"chi2={counts[2]}; expected {n}, {expected[0]}, "
                f"{expected[1]}, {expected[2]}"
            )

    def _indices(self, feats: dict, device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pairs = _coerce_indices(feats, "disulfide_atom_index_pairs", 2, device)
        angles = _coerce_indices(feats, "disulfide_atom_index_angle_triples", 3, device)
        chi3 = _coerce_indices(feats, "disulfide_atom_index_quads", 4, device)
        chi2 = _coerce_indices(feats, "disulfide_atom_index_chi2_quads", 4, device)
        self._validate_counts(pairs, angles, chi3, chi2)
        return pairs, angles, chi3, chi2

    def compute(self, coords: Tensor, feats: dict, parameters: dict) -> Tensor:
        pairs, angles, chi3, chi2 = self._indices(feats, coords.device)
        n_disulfides = pairs.shape[1]
        if n_disulfides == 0:
            return torch.zeros(
                coords.shape[:-2], device=coords.device, dtype=coords.dtype
            )

        distance = DistancePotential.compute_variable(self, coords, pairs)
        angle = AnglePotential.compute_variable(self, coords, angles)
        chi3_value = DihedralPotential.compute_variable(self, coords, chi3)
        chi2_value = DihedralPotential.compute_variable(self, coords, chi2)

        e_distance, _ = self._distance_energy_derivative(distance)
        e_angle, _ = self._angle_energy_derivative(angle)
        e_chi3, _ = self._chi3_energy_derivative(chi3_value)
        e_chi2, _ = self._chi2_energy_derivative(chi2_value)
        total = coords.new_full(
            coords.shape[:-2], -self.tmol_parameters["shift"] * n_disulfides
        )
        total = total + self._sum_last(e_distance)
        total = total + self._sum_last(e_angle)
        total = total + self._sum_last(e_chi3)
        total = total + self._sum_last(e_chi2)
        return total

    def compute_gradient(self, coords: Tensor, feats: dict, parameters: dict) -> Tensor:
        pairs, angles, chi3, chi2 = self._indices(feats, coords.device)
        if pairs.shape[1] == 0:
            return torch.zeros_like(coords)

        distance, d_distance = DistancePotential.compute_variable(
            self, coords, pairs, compute_gradient=True
        )
        angle, d_angle = AnglePotential.compute_variable(
            self, coords, angles, compute_gradient=True
        )
        chi3_value, d_chi3 = DihedralPotential.compute_variable(
            self, coords, chi3, compute_gradient=True
        )
        chi2_value, d_chi2 = DihedralPotential.compute_variable(
            self, coords, chi2, compute_gradient=True
        )

        _, de_distance = self._distance_energy_derivative(distance)
        _, de_angle = self._angle_energy_derivative(angle)
        _, de_chi3 = self._chi3_energy_derivative(chi3_value)
        _, de_chi2 = self._chi2_energy_derivative(chi2_value)
        return (
            self._scatter_variable_gradient(coords, pairs, d_distance, de_distance)
            + self._scatter_variable_gradient(coords, angles, d_angle, de_angle)
            + self._scatter_variable_gradient(coords, chi3, d_chi3, de_chi3)
            + self._scatter_variable_gradient(coords, chi2, d_chi2, de_chi2)
        )
