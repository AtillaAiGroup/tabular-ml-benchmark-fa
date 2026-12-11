"""Statistical inference for model comparison.

Point estimates without uncertainty are the most common reason tabular-ML
results fail peer review. This module provides the three workhorses:

* **McNemar's test** (exact binomial form) for paired classifier errors;
* **bootstrap confidence interval for AUC** (percentile, stratified);
* **paired bootstrap** for the AUC difference between two models scored on
  the same patients/rows — the correct way to claim "model A beats model B".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class McNemarResult:
    """b = A correct/B wrong, c = A wrong/B correct."""

    b: int
    c: int
    p_value: float
    method: str = "exact binomial (two-sided)"


def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> McNemarResult:
    """Exact McNemar test comparing two classifiers on the same samples."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 1.0)
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return McNemarResult(b, c, min(1.0, 2.0 * tail))


def auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney rank statistic (ties averaged)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_s = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos, neg = y_true == 1, y_true == 0
    if pos.sum() == 0 or neg.sum() == 0:
        raise ValueError("AUC needs both classes present")
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0)
                 / (pos.sum() * neg.sum()))


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile bootstrap interval for a statistic."""

    estimate: float
    lower: float
    upper: float
    n_bootstrap: int
    alpha: float = 0.05


def bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Stratified bootstrap CI for AUC (resamples within each class, so
    prevalence is preserved — the DeLong-style question, answered by
    resampling rather than asymptotics)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("AUC CI needs both classes present")
    stats = np.empty(n_bootstrap)
    for t in range(n_bootstrap):
        idx = np.concatenate([
            rng.choice(pos_idx, len(pos_idx), replace=True),
            rng.choice(neg_idx, len(neg_idx), replace=True),
        ])
        stats[t] = auc_score(y_true[idx], scores[idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(auc_score(y_true, scores), float(lo), float(hi),
                       n_bootstrap, alpha)


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """CI for AUC(A) - AUC(B) on the same samples (paired resampling)."""
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    diffs = np.empty(n_bootstrap)
    for t in range(n_bootstrap):
        idx = np.concatenate([
            rng.choice(pos_idx, len(pos_idx), replace=True),
            rng.choice(neg_idx, len(neg_idx), replace=True),
        ])
        diffs[t] = auc_score(y_true[idx], scores_a[idx]) - auc_score(y_true[idx], scores_b[idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    estimate = auc_score(y_true, scores_a) - auc_score(y_true, scores_b)
    return BootstrapCI(float(estimate), float(lo), float(hi), n_bootstrap, alpha)
