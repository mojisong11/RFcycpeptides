"""Build the TMol disulfide potential used during RFD3 inference."""

from __future__ import annotations

from dataclasses import dataclass

from .disulfide import SSTmolDisulfidePotential
from .schedules import PiecewiseStepFunction


@dataclass(kw_only=True)
class SSPotentialConfig:
    """Inference-time configuration for TMol disulfide guidance."""

    enable: bool = False
    num_gd_steps: int = 1
    tmol_weight: float = 1e-2
    tmol_t: float = 0.50
    tmol_gradient_clip: float = 0.05


def _last_fraction(threshold: float, weight: float) -> PiecewiseStepFunction:
    """Return ``weight`` during the last ``threshold`` fraction of sampling."""

    return PiecewiseStepFunction(thresholds=[threshold], values=[weight, 0.0])


def build_ss_potentials(cfg: SSPotentialConfig, device) -> list:
    """Build the sole supported guidance potential: the full TMol SS score."""

    if not cfg.enable or cfg.tmol_weight <= 0:
        return []
    return [
        SSTmolDisulfidePotential(
            parameters={
                "_device": device,
                "guidance_weight": _last_fraction(
                    cfg.tmol_t,
                    cfg.tmol_weight,
                ),
                "gradient_clip": cfg.tmol_gradient_clip,
            }
        )
    ]
