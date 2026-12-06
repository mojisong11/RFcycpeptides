"""Metrics for model evaluation.

This module provides the base metric framework.
"""

from src.foundry.metrics.metric import Metric, MetricInputError, MetricManager

__all__ = [
    "Metric",
    "MetricManager",
    "MetricInputError",
]
