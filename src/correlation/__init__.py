"""Event correlation module (Phase C: fixed, sliding, idle_time, hybrid + E2 evaluation)."""

from src.correlation.correlator import (
    CorrelatorConfig,
    CorrelatorResult,
    CorrelatorStats,
    EventCorrelator,
)
from src.correlation.evaluation import (
    compute_percentiles,
    evaluate_correlation_against_ground_truth,
)

__all__ = [
    "CorrelatorConfig",
    "CorrelatorResult",
    "CorrelatorStats",
    "EventCorrelator",
    "compute_percentiles",
    "evaluate_correlation_against_ground_truth",
]
