"""Rigorous tabular ML evaluation by AtillAI.

Nested CV, calibration, paired statistical inference and leakage guards —
the evaluation layer that makes tabular ML results survive peer review.
"""
from .calibration import brier_score, expected_calibration_error, reliability_bins
from .harness import NestedCVResult, nested_cv_evaluate
from .leakage import LeakageWarning, check_leakage, duplicate_overlap
from .report import markdown_report
from .stats import (
    BootstrapCI, McNemarResult, auc_score, bootstrap_auc_ci, mcnemar,
    paired_bootstrap_auc_diff,
)

__version__ = "0.1.0"
__all__ = [
    "BootstrapCI", "LeakageWarning", "McNemarResult", "NestedCVResult",
    "auc_score", "bootstrap_auc_ci", "brier_score", "check_leakage",
    "duplicate_overlap", "expected_calibration_error", "markdown_report",
    "mcnemar", "nested_cv_evaluate", "paired_bootstrap_auc_diff",
    "reliability_bins",
]
