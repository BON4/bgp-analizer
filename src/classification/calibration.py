"""Post-hoc probability calibration and UNKNOWN threshold tuning (ADR-007).

Strictly fitted ONLY on validation split (never on test):
- Temperature Scaling on multiclass probabilities/logits (stable on moderate validation sets)
- Expected Calibration Error (ECE) and multiclass Brier score
- Validation-only UNKNOWN confidence threshold `theta` tuning
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def expected_calibration_error(
    y_true: Sequence[str],
    probs: np.ndarray,
    classes: Sequence[str],
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return 0.0
    cls_arr = np.asarray(classes)
    confidences = np.max(probs, axis=1)
    preds = cls_arr[np.argmax(probs, axis=1)]
    accuracies = (preds == np.asarray(y_true)).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def multiclass_brier_score(
    y_true: Sequence[str],
    probs: np.ndarray,
    classes: Sequence[str],
) -> float:
    """Compute multiclass Brier score (mean squared error between one-hot truth and probs)."""
    if len(y_true) == 0:
        return 0.0
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    one_hot = np.zeros_like(probs, dtype=float)
    for row_idx, lbl in enumerate(y_true):
        if lbl in cls_to_idx:
            one_hot[row_idx, cls_to_idx[lbl]] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


class TemperatureScaler:
    """Post-hoc multiclass Temperature Scaling calibrated exclusively on validation split."""

    def __init__(self, min_temp: float = 0.2, max_temp: float = 10.0) -> None:
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.temperature_: float = 1.0
        self.is_fitted_: bool = False

    def fit(self, val_probs: np.ndarray, val_y_true: Sequence[str], classes: Sequence[str]) -> "TemperatureScaler":
        eps = 1e-12
        clipped = np.clip(val_probs, eps, 1.0)
        log_probs = np.log(clipped)
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([cls_to_idx[y] for y in val_y_true], dtype=int)

        def nll(temp: float) -> float:
            scaled = _softmax(log_probs / temp)
            p_true = np.clip(scaled[np.arange(len(y_idx)), y_idx], eps, 1.0)
            return float(-np.mean(np.log(p_true)))

        res = minimize_scalar(nll, bounds=(self.min_temp, self.max_temp), method="bounded")
        self.temperature_ = float(res.x)
        self.is_fitted_ = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        eps = 1e-12
        log_probs = np.log(np.clip(probs, eps, 1.0))
        return _softmax(log_probs / self.temperature_)


@dataclass(frozen=True)
class UnknownThresholdResult:
    """Result of validation-only UNKNOWN threshold tuning."""

    threshold: float
    val_unknown_rate: float
    val_accepted_accuracy: float
    val_total_samples: int
    candidates_evaluated: list[dict[str, float]]


def tune_unknown_threshold(
    val_probs: np.ndarray,
    val_y_true: Sequence[str],
    classes: Sequence[str],
    candidate_thresholds: Sequence[float] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
    max_unknown_rate: float = 0.25,
) -> UnknownThresholdResult:
    """Select UNKNOWN probability threshold `theta` strictly on validation split.

    Chooses the highest threshold `theta` whose validation unknown rate stays <= `max_unknown_rate`
    while maximizing accepted accuracy (breaking ties toward higher threshold for safer OOD rejection).
    """
    cls_arr = np.asarray(classes)
    y_arr = np.asarray(val_y_true)
    max_p = np.max(val_probs, axis=1)
    preds = cls_arr[np.argmax(val_probs, axis=1)]
    n = len(y_arr)

    candidates: list[dict[str, float]] = []
    best_score = (-1.0, -1.0)
    best_row: dict[str, float] | None = None

    for theta in sorted(candidate_thresholds):
        accepted = max_p >= theta
        n_acc = int(np.sum(accepted))
        unk_rate = 1.0 - (n_acc / n) if n > 0 else 0.0
        acc_accuracy = float(np.mean(preds[accepted] == y_arr[accepted])) if n_acc > 0 else 0.0
        row = {
            "threshold": float(theta),
            "unknown_rate": round(unk_rate, 6),
            "accepted_accuracy": round(acc_accuracy, 6),
        }
        candidates.append(row)
        if unk_rate <= max_unknown_rate and n_acc > 0:
            # Prefer highest accepted_accuracy, then highest theta (tighter OOD boundary)
            score = (round(acc_accuracy, 6), float(theta))
            if score > best_score:
                best_score = score
                best_row = row

    if best_row is None:
        best_row = candidates[0]

    return UnknownThresholdResult(
        threshold=best_row["threshold"],
        val_unknown_rate=best_row["unknown_rate"],
        val_accepted_accuracy=best_row["accepted_accuracy"],
        val_total_samples=n,
        candidates_evaluated=candidates,
    )


def apply_unknown_threshold(
    probs: np.ndarray,
    classes: Sequence[str],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted_labels_with_UNKNOWN, max_probabilities)."""
    cls_arr = np.asarray(classes)
    max_p = np.max(probs, axis=1)
    top_idx = np.argmax(probs, axis=1)
    labels = np.array(
        [cls_arr[idx] if p >= threshold else "UNKNOWN" for idx, p in zip(top_idx, max_p)],
        dtype=object,
    )
    return labels, max_p
