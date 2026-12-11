"""Probability calibration: ECE, Brier score and reliability bins.

Discrimination (AUC) says whether the model ranks patients correctly;
calibration says whether "30% risk" means 30%. Clinical and industrial
decision-making needs both, yet calibration is still missing from most
tabular-ML papers. These are the standard, reviewer-expected quantities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReliabilityBin:
    """One calibration bin: predicted vs observed frequency."""

    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float


def reliability_bins(
    y_true: np.ndarray, proba: np.ndarray, *, n_bins: int = 10
) -> list[ReliabilityBin]:
    """Equal-width reliability diagram data (empty bins omitted)."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (proba >= lo) & (proba <= hi if i == n_bins - 1 else proba < hi)
        if mask.sum() == 0:
            continue
        bins.append(ReliabilityBin(
            float(lo), float(hi), int(mask.sum()),
            float(proba[mask].mean()), float(y_true[mask].mean()),
        ))
    return bins


def expected_calibration_error(
    y_true: np.ndarray, proba: np.ndarray, *, n_bins: int = 10
) -> float:
    """ECE: count-weighted mean |mean predicted - observed rate| per bin."""
    bins = reliability_bins(y_true, proba, n_bins=n_bins)
    total = sum(b.count for b in bins)
    if total == 0:
        return 0.0
    return float(sum(b.count * abs(b.mean_predicted - b.observed_rate)
                     for b in bins) / total)


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Brier score: mean squared error of probabilistic predictions."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    return float(np.mean((proba - y_true) ** 2))
