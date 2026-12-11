"""Nested-CV benchmark of two models on sklearn's breast-cancer dataset.

Every number printed is computed live from out-of-fold predictions.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabular_ml_benchmark import check_leakage, markdown_report, nested_cv_evaluate

def main() -> None:
    bunch = load_breast_cancer()
    X, y = bunch.data, 1 - bunch.target  # 1 = malignant
    warnings = check_leakage(X, y, list(bunch.feature_names))
    logreg = nested_cv_evaluate(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X, y, name="logistic-regression",
        param_grid={"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
    )
    hgb = nested_cv_evaluate(
        HistGradientBoostingClassifier(random_state=42),
        X, y, name="hist-gradient-boosting",
        param_grid={"max_depth": [None, 3], "learning_rate": [0.05, 0.1]},
    )
    print(markdown_report([logreg, hgb], leakage_warnings=warnings))

if __name__ == "__main__":
    main()
