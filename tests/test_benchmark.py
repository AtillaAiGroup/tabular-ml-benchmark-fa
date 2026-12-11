import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabular_ml_benchmark import (
    auc_score, bootstrap_auc_ci, brier_score, check_leakage, duplicate_overlap,
    expected_calibration_error, markdown_report, mcnemar, nested_cv_evaluate,
    paired_bootstrap_auc_diff,
)

@pytest.fixture(scope="module")
def data():
    bunch = load_breast_cancer()
    # sklearn encodes malignant=0, benign=1; flip so 1 = malignant (event).
    return bunch.data, 1 - bunch.target, list(bunch.feature_names)

def test_auc_known_values():
    y = np.array([0, 0, 1, 1])
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5

def test_mcnemar_exact():
    y = np.zeros(20, dtype=int)
    pred_a = np.zeros(20, dtype=int)          # A always correct
    pred_b = np.array([1] * 10 + [0] * 10)    # B wrong on 10
    result = mcnemar(y, pred_a, pred_b)
    assert (result.b, result.c) == (10, 0)
    assert result.p_value == pytest.approx(2 / 2**10)
    assert mcnemar(y, pred_a, pred_a).p_value == 1.0

def test_bootstrap_ci_contains_estimate_and_is_ordered(data):
    X, y, _ = data
    rng = np.random.default_rng(0)
    scores = y * 0.8 + rng.normal(0, 0.3, len(y))
    ci = bootstrap_auc_ci(y, scores, n_bootstrap=500)
    assert ci.lower <= ci.estimate <= ci.upper
    assert 0.0 <= ci.lower and ci.upper <= 1.0

def test_paired_diff_of_identical_scores_is_zero(data):
    _, y, _ = data
    scores = np.linspace(0, 1, len(y))
    diff = paired_bootstrap_auc_diff(y, scores, scores, n_bootstrap=200)
    assert diff.estimate == 0.0 and diff.lower == 0.0 and diff.upper == 0.0

def test_calibration_perfect_and_useless():
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, y.astype(float)) == 0.0
    assert brier_score(y, y.astype(float)) == 0.0
    assert brier_score(y, np.full(len(y), 0.5)) == pytest.approx(0.25)

def test_leakage_guards_catch_target_encoding_and_duplicates(data):
    X, y, names = data
    X_leaky = np.column_stack([X, y + np.random.default_rng(1).normal(0, 0.01, len(y))])
    warnings = check_leakage(X_leaky, y, names + ["outcome_copy"])
    assert any(w.kind == "target_encoding" and "outcome_copy" in w.detail for w in warnings)
    assert duplicate_overlap(X[:10], X[5:15]) == 5
    assert duplicate_overlap(X[:10], X[10:20]) == 0

def test_nested_cv_end_to_end(data):
    X, y, _ = data
    result = nested_cv_evaluate(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X, y, name="logreg",
        param_grid={"logisticregression__C": [0.01, 0.1, 1.0]},
        outer_splits=5, inner_splits=3,
    )
    assert len(result.fold_aucs) == 5
    assert not np.isnan(result.oof_proba).any()
    assert result.oof_auc > 0.95  # breast-cancer data is highly separable
    assert len(result.best_params) == 5
    assert 0.0 <= result.ece <= 1.0

def test_nested_cv_rejects_non_binary(data):
    X, _, _ = data
    with pytest.raises(ValueError):
        nested_cv_evaluate(RandomForestClassifier(), X, np.array([0, 1, 2] * 190)[:len(X)])

def test_markdown_report_contains_computed_numbers(data):
    X, y, names = data
    logreg = nested_cv_evaluate(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X, y, name="logreg")
    forest = nested_cv_evaluate(
        HistGradientBoostingClassifier(random_state=42), X, y, name="hgb")
    report = markdown_report([logreg, forest],
                             leakage_warnings=check_leakage(X, y, names),
                             n_bootstrap=500)
    assert "| logreg |" in report and "| hgb |" in report
    assert "McNemar" in report
    assert f"{logreg.oof_auc:.3f}" in report
