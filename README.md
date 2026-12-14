# Tabular ML Benchmark FA

**Rigorous evaluation for tabular machine learning: nested cross-validation,
calibration (ECE/Brier), McNemar and paired-bootstrap AUC inference, and
leakage guards — the evaluation layer that makes results survive peer review.**

[![CI](https://github.com/AtillaAiGroup/tabular-ml-benchmark-fa/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/tabular-ml-benchmark-fa/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

![Nested-CV results: out-of-fold AUC with bootstrap 95% CIs, reliability diagram, ECE/Brier and paired inference](docs/assets/results.svg)

![Architecture: inner tuning loop nested inside the outer evaluation loop, feeding calibration, paired inference and the markdown report](docs/assets/architecture.svg)

*Figures are generated from live measurements, not illustrations — regenerate with
`PYTHONPATH=src python3 scripts/plot_results.py` (breast-cancer benchmark of
`examples/quickstart.py`; 1,000 stratified bootstrap resamples).*

Most tabular-ML papers and internal reports share the same fatal flaws:
hyperparameters tuned on the reporting folds, a single AUC with no
confidence interval, no calibration, and a leaked feature nobody checked
for. This library makes the correct protocol the easy protocol.

## What it does

```mermaid
flowchart LR
    A[Dataset] --> B[check_leakage<br/>target encoding · duplicates · IDs]
    B --> C[nested_cv_evaluate<br/>inner: tuning · outer: honest estimate]
    C --> D[Out-of-fold predictions]
    D --> E[Calibration<br/>ECE · Brier · reliability bins]
    D --> F[Inference<br/>bootstrap AUC CI · McNemar · paired ΔAUC]
    E --> G[markdown_report]
    F --> G
```

- **Nested CV** — inner loop selects hyperparameters, outer loop estimates
  generalisation; pooled out-of-fold predictions feed every other metric,
  so nothing is ever scored on training data.
- **Calibration** — expected calibration error, Brier score, reliability
  bins. Discrimination says the ranking is right; calibration says
  "30% risk" means 30%.
- **Paired inference** — exact McNemar test and paired bootstrap CI for
  ΔAUC, so "model A beats model B" becomes a testable claim.
- **Leakage guards** — single-feature AUC scan for target encoding,
  duplicate/conflicting-row detection, constant and ID-like columns,
  train/test overlap counting.

## Install

```bash
pip install git+https://github.com/AtillaAiGroup/tabular-ml-benchmark-fa.git
```

Python 3.10+, dependencies: `numpy`, `scikit-learn`.

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabular_ml_benchmark import check_leakage, markdown_report, nested_cv_evaluate

bunch = load_breast_cancer()
X, y = bunch.data, 1 - bunch.target          # 1 = malignant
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
```

Real output of [`examples/quickstart.py`](examples/quickstart.py)
(every number computed live from out-of-fold predictions):

| Model | Outer AUC (mean ± sd) | OOF AUC | 95% CI | ECE | Brier |
|---|---|---|---|---|---|
| logistic-regression | 0.994 ± 0.011 | 0.987 | [0.974, 0.998] | 0.022 | 0.025 |
| hist-gradient-boosting | 0.993 ± 0.007 | 0.991 | [0.981, 0.997] | 0.018 | 0.027 |

> **hist-gradient-boosting − logistic-regression**: ΔAUC = +0.003
> (95% CI [−0.003, +0.014], paired bootstrap); McNemar exact p = 0.6776.

That last line is the point of the library: the gradient-boosting model
*looks* better, and the correct conclusion is that the difference is not
statistically distinguishable on this dataset. Reporting the first table
without the second line is how irreproducible claims are born.

## API

| Symbol | Purpose |
|---|---|
| `nested_cv_evaluate(estimator, X, y, param_grid=...)` | Nested CV → `NestedCVResult` |
| `check_leakage(X, y, feature_names)` | Target-encoding / duplicate / ID scan |
| `duplicate_overlap(X_train, X_test)` | Exact shared rows (must be 0) |
| `bootstrap_auc_ci(y, scores)` | Stratified bootstrap AUC CI |
| `paired_bootstrap_auc_diff(y, a, b)` | CI for ΔAUC on the same samples |
| `mcnemar(y, pred_a, pred_b)` | Exact McNemar test |
| `expected_calibration_error` / `brier_score` / `reliability_bins` | Calibration |
| `markdown_report(results, ...)` | Appendix-ready comparison report |

## Design principles & honest limits

- **Preprocessing belongs inside the estimator** (an sklearn `Pipeline`),
  so it is refit on training folds only. The harness enforces this
  structurally; it cannot stop you fitting a scaler on all data beforehand
  — that is what the leakage scan and code review are for.
- Binary classification only in v0.1. Multiclass/regression/survival are on
  the roadmap, in that order of demand.
- Bootstrap CIs are percentile intervals; for very small samples treat them
  as approximate, as with any resampling method.

## Roadmap

- [ ] Multiclass (macro AUC, per-class calibration) and regression (nested CV + conformal intervals)
- [ ] Decision-curve analysis for clinical thresholds
- [ ] Repeated nested CV with corrected resampled t-test
- [ ] HTML report export with reliability diagrams

## Production version & enterprise support

This open-source core is complete and usable as-is — it is not a crippled
demo. What AtillAI offers commercially, for teams that need to ship to
production rather than experiment, is the layer around it:

- Independent model audits: leakage review, evaluation-protocol redesign, and re-analysis of published/internal results before submission or deployment
- Medical and industrial tabular ML end-to-end (cohort definition, validation design, calibration, reporting to journal/regulatory standard)
- Benchmarking on your private data under NDA, on-premise if required

Engagements start with a technical assessment of your data and constraints,
not a sales call. Contact: **[atillai.ir](https://atillai.ir)**.

## Citation

```bibtex
@software{atillai_tabular_ml_benchmark,
  author  = {AtillAI (Fardis Data Pardazan Atilla)},
  title   = {Tabular ML Benchmark FA},
  year    = {2026},
  url     = {https://github.com/AtillaAiGroup/tabular-ml-benchmark-fa}
}
```

## License

MIT — see [LICENSE](LICENSE). Built and maintained by
[AtillAI](https://atillai.ir), Tabriz, Iran.


## خلاصه فارسی

ارزیابی دقیق و قابل دفاع مدل‌های یادگیری ماشین روی داده‌های جدولی:
اعتبارسنجی متقاطع تو‌در‌تو (Nested CV) برای حذف سوگیری تنظیم
ابرپارامتر، سنجش کالیبراسیون (ECE و Brier)، آزمون آماری مک‌نمار و
بوت‌استرپ زوجی برای مقایسهٔ مدل‌ها، و نگهبان‌های نشت داده (Leakage).
خروجی، گزارش آمادهٔ پیوست مقاله است که همهٔ اعداد آن از پیش‌بینی‌های
خارج از فولد محاسبه می‌شوند. ممیزی مدل و اجرای سازمانی از طریق
[atillai.ir](https://atillai.ir) ارائه می‌شود.
