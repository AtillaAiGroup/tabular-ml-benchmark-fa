"""Nested cross-validation harness with out-of-fold predictions.

Tuning hyperparameters on the same folds used for reporting inflates every
metric — the single most replicated flaw in applied ML. Nested CV removes
the bias: the inner loop selects hyperparameters, the outer loop estimates
generalisation, and the outer out-of-fold (OOF) predictions feed the
calibration and statistical-inference modules on truly held-out scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .calibration import brier_score, expected_calibration_error
from .stats import auc_score, bootstrap_auc_ci


@dataclass
class NestedCVResult:
    """Outer-fold scores plus pooled out-of-fold predictions."""

    name: str
    fold_aucs: list[float]
    oof_proba: np.ndarray
    y_true: np.ndarray
    best_params: list[dict] = field(default_factory=list)

    @property
    def mean_auc(self) -> float:
        return float(np.mean(self.fold_aucs))

    @property
    def std_auc(self) -> float:
        return float(np.std(self.fold_aucs, ddof=1)) if len(self.fold_aucs) > 1 else 0.0

    @property
    def oof_auc(self) -> float:
        return auc_score(self.y_true, self.oof_proba)

    @property
    def ece(self) -> float:
        return expected_calibration_error(self.y_true, self.oof_proba)

    @property
    def brier(self) -> float:
        return brier_score(self.y_true, self.oof_proba)

    def auc_ci(self, n_bootstrap: int = 2000, seed: int = 42):
        """Bootstrap CI on the pooled out-of-fold AUC."""
        return bootstrap_auc_ci(self.y_true, self.oof_proba,
                                n_bootstrap=n_bootstrap, seed=seed)


def nested_cv_evaluate(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    *,
    name: str = "model",
    param_grid: dict | None = None,
    outer_splits: int = 5,
    inner_splits: int = 3,
    seed: int = 42,
) -> NestedCVResult:
    """Evaluate ``estimator`` with nested CV (binary classification).

    The estimator must expose ``predict_proba``. Preprocessing belongs
    *inside* the estimator (e.g. an sklearn ``Pipeline``) so it is refit on
    training folds only — that is the structural leakage guard.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("nested_cv_evaluate supports binary 0/1 targets")
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=seed)
    inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    fold_aucs: list[float] = []
    best_params: list[dict] = []
    for train_idx, test_idx in outer.split(X, y):
        if param_grid:
            search = GridSearchCV(clone(estimator), param_grid,
                                  cv=inner, scoring="roc_auc")
            search.fit(X[train_idx], y[train_idx])
            model = search.best_estimator_
            best_params.append(dict(search.best_params_))
        else:
            model = clone(estimator).fit(X[train_idx], y[train_idx])
        proba = model.predict_proba(X[test_idx])[:, 1]
        oof[test_idx] = proba
        fold_aucs.append(auc_score(y[test_idx], proba))
    return NestedCVResult(name, fold_aucs, oof, y, best_params)
