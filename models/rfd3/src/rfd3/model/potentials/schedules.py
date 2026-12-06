"""Parameter schedules for diffusion-time-varying potential parameters.

Mirrors boltz/src/boltz/model/potentials/schedules.py. Schedule's `compute(t)`
takes a normalized steering time `t = 1 - step_idx / num_sampling_steps`,
where t=1 is the start (high sigma) and t=0 is the end (low sigma).
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ParameterSchedule(ABC):
    @abstractmethod
    def compute(self, t: float) -> float:  # pragma: no cover - interface
        ...
class PiecewiseStepFunction(ParameterSchedule):
    """Step function with `len(thresholds) + 1` constant pieces.

    For thresholds=[a, b] and values=[v0, v1, v2]:
        t <= a       -> v0
        a < t <= b   -> v1
        t > b        -> v2
    """

    def __init__(self, thresholds: list[float], values: list[float]):
        if len(thresholds) == 0:
            raise ValueError("thresholds must be non-empty")
        if len(values) != len(thresholds) + 1:
            raise ValueError("len(values) must be len(thresholds) + 1")
        self.thresholds = [float(x) for x in thresholds]
        self.values = [float(x) for x in values]

    def compute(self, t: float) -> float:
        idx = 0
        while idx < len(self.thresholds) and t > self.thresholds[idx]:
            idx += 1
        return self.values[idx]
