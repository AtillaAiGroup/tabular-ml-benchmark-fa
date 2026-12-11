"""Leakage guards: catch the errors that invalidate tabular ML papers.

The three most common fatal flaws in submitted tabular-ML manuscripts are
(1) a feature that encodes the target (post-outcome variables, IDs sorted
by class), (2) duplicated rows shared between train and test, and
(3) preprocessing fitted on the full dataset. This module detects (1) and
(2) mechanically; (3) is prevented structurally by the harness, which only
ever fits inside training folds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeakageWarning:
    """One suspected leakage source with the evidence for it."""

    kind: str
    detail: str
    severity: str  # "high" | "medium"


def _single_feature_auc(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUC of one feature (Mann-Whitney form, ties averaged)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return 0.5
    auc = (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum())
    return float(max(auc, 1.0 - auc))


def check_leakage(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | None = None,
    *,
    auc_threshold: float = 0.98,
) -> list[LeakageWarning]:
    """Scan a design matrix for leakage red flags.

    Checks: single-feature AUC above ``auc_threshold`` (target encoding),
    constant columns, near-unique ID-like columns, and exact duplicate rows
    carrying conflicting labels.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    names = feature_names or [f"x{i}" for i in range(X.shape[1])]
    warnings: list[LeakageWarning] = []
    if set(np.unique(y)) <= {0, 1}:
        for j, name in enumerate(names):
            auc = _single_feature_auc(X[:, j], y)
            if auc >= auc_threshold:
                warnings.append(LeakageWarning(
                    "target_encoding",
                    f"feature '{name}' alone separates the classes with "
                    f"AUC={auc:.3f} (>= {auc_threshold}); verify it is not "
                    f"derived from the outcome",
                    "high",
                ))
    for j, name in enumerate(names):
        col = X[:, j]
        if np.all(col == col[0]):
            warnings.append(LeakageWarning(
                "constant_column", f"feature '{name}' is constant", "medium"))
        elif len(np.unique(col)) == len(col) and len(col) > 20:
            warnings.append(LeakageWarning(
                "id_like_column",
                f"feature '{name}' is unique for every row (ID-like); "
                f"IDs must not enter the model",
                "medium",
            ))
    seen: dict[bytes, set] = {}
    conflicts = 0
    for row, label in zip(X, y):
        key = row.tobytes()
        if key in seen and label not in seen[key]:
            conflicts += 1
        seen.setdefault(key, set()).add(label)
    if conflicts:
        warnings.append(LeakageWarning(
            "conflicting_duplicates",
            f"{conflicts} duplicate row(s) carry conflicting labels; "
            f"deduplicate before splitting or duplicates will leak across folds",
            "high",
        ))
    return warnings


def duplicate_overlap(X_train: np.ndarray, X_test: np.ndarray) -> int:
    """Count exact rows shared between train and test (must be 0)."""
    train_keys = {row.tobytes() for row in np.asarray(X_train, dtype=float)}
    return sum(1 for row in np.asarray(X_test, dtype=float) if row.tobytes() in train_keys)
