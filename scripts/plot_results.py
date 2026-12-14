#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from live measurements.

Runs the exact benchmark of examples/quickstart.py -- nested CV (5 outer /
3 inner folds) for logistic regression vs histogram gradient boosting on
sklearn's breast-cancer dataset (1 = malignant) -- and plots pooled
out-of-fold AUC with stratified-bootstrap 95% CIs, the reliability diagram,
and ECE/Brier. Paired ΔAUC and exact McNemar are computed on the same OOF
predictions. No number is hard-coded; re-running reproduces the figure.

Requires the repo dependencies (numpy, scikit-learn).
Usage:  PYTHONPATH=src python3 scripts/plot_results.py
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from tabular_ml_benchmark import (  # noqa: E402
    check_leakage, mcnemar, nested_cv_evaluate, paired_bootstrap_auc_diff,
    reliability_bins,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
N_BOOTSTRAP = 1000

# Dark laboratory palette: charcoal, cyan vs magenta, lime annotations.
BG, PANEL, GRID, TEXT, MUTED = "#101418", "#171E26", "#2A3542", "#EDF2F7", "#93A5B8"
CYAN, MAGENTA, LIME = "#22C3E6", "#E85D9E", "#A6E22E"
SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, Menlo, Consolas, monospace"
COLOURS = {"logistic-regression": CYAN, "hist-gradient-boosting": MAGENTA}
LABELS = {"logistic-regression": "Logistic regression", "hist-gradient-boosting": "Hist. gradient boosting"}


def measure() -> dict:
    bunch = load_breast_cancer()
    X, y = bunch.data, 1 - bunch.target  # 1 = malignant
    warnings = check_leakage(X, y, list(bunch.feature_names))
    results = [
        nested_cv_evaluate(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            X, y, name="logistic-regression",
            param_grid={"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}),
        nested_cv_evaluate(
            HistGradientBoostingClassifier(random_state=42),
            X, y, name="hist-gradient-boosting",
            param_grid={"max_depth": [None, 3], "learning_rate": [0.05, 0.1]}),
    ]
    base, other = results
    return {
        "n": len(y), "n_features": X.shape[1], "prevalence": float(y.mean()),
        "warnings": warnings, "results": results,
        "cis": {r.name: r.auc_ci(n_bootstrap=N_BOOTSTRAP) for r in results},
        "bins": {r.name: reliability_bins(r.y_true, r.oof_proba) for r in results},
        "diff": paired_bootstrap_auc_diff(y, other.oof_proba, base.oof_proba,
                                          n_bootstrap=N_BOOTSTRAP),
        "mcnemar": mcnemar(y, (other.oof_proba >= 0.5).astype(int),
                           (base.oof_proba >= 0.5).astype(int)),
    }


def results_svg(m: dict) -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="700" viewBox="0 0 1200 700" role="img">',
        f'<rect width="1200" height="700" fill="{BG}"/>',
        f'<text x="52" y="60" font-family="{SANS}" font-size="31" font-weight="700" fill="{TEXT}">'
        f'Tabular ML Benchmark — nested CV, honestly reported</text>',
        f'<text x="52" y="90" font-family="{MONO}" font-size="14" fill="{MUTED}">'
        f'breast-cancer (sklearn) · n = {m["n"]} · {m["n_features"]} features · malignant prevalence '
        f'{m["prevalence"]:.3f} · 5 outer / 3 inner folds · leakage warnings: {len(m["warnings"])}</text>',
    ]
    # ---- left panel: forest plot of OOF AUC, zoomed axis stated on the axis
    lo, hi = 0.94, 1.00
    px0, px1, py = 330, 620, 210
    parts.append(f'<rect x="36" y="120" width="628" height="330" rx="14" fill="{PANEL}"/>')
    parts.append(f'<text x="60" y="158" font-family="{SANS}" font-size="18" font-weight="700" fill="{TEXT}">'
                 f'Out-of-fold AUC · bootstrap 95% CI</text>')
    parts.append(f'<text x="60" y="182" font-family="{MONO}" font-size="12.5" fill="{MUTED}">'
                 f'x-axis zoomed to [{lo:.2f}, {hi:.2f}] · {N_BOOTSTRAP} stratified resamples</text>')
    for tick in (0.94, 0.96, 0.98, 1.00):
        x = px0 + (tick - lo) / (hi - lo) * (px1 - px0)
        parts.append(f'<line x1="{x:.0f}" y1="{py - 14}" x2="{x:.0f}" y2="392" stroke="{GRID}"/>')
        parts.append(f'<text x="{x:.0f}" y="416" text-anchor="middle" font-family="{MONO}" '
                     f'font-size="12.5" fill="{MUTED}">{tick:.2f}</text>')
    for i, r in enumerate(m["results"]):
        y = py + 52 + i * 104
        ci, colour = m["cis"][r.name], COLOURS[r.name]
        def X(v): return px0 + (min(max(v, lo), hi) - lo) / (hi - lo) * (px1 - px0)
        parts.append(f'<text x="60" y="{y - 18}" font-family="{SANS}" font-size="16.5" font-weight="600" '
                     f'fill="{TEXT}">{escape(LABELS[r.name])}</text>')
        parts.append(f'<text x="60" y="{y + 6}" font-family="{MONO}" font-size="12.5" fill="{MUTED}">'
                     f'outer folds {r.mean_auc:.3f} ± {r.std_auc:.3f}</text>')
        parts.append(f'<line x1="{X(ci.lower):.0f}" y1="{y}" x2="{X(ci.upper):.0f}" y2="{y}" '
                     f'stroke="{colour}" stroke-width="4" stroke-linecap="round"/>')
        for cap in (ci.lower, ci.upper):
            parts.append(f'<line x1="{X(cap):.0f}" y1="{y - 11}" x2="{X(cap):.0f}" y2="{y + 11}" '
                         f'stroke="{colour}" stroke-width="4" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{X(r.oof_auc):.0f}" cy="{y}" r="9" fill="{colour}" stroke="{BG}" stroke-width="2.5"/>')
        # per-fold AUCs as small ticks under the interval
        for fold in r.fold_aucs:
            parts.append(f'<circle cx="{X(fold):.0f}" cy="{y + 30}" r="4" fill="{colour}" fill-opacity="0.55"/>')
        parts.append(f'<text x="60" y="{y + 36}" font-family="{MONO}" font-size="12" fill="{MUTED}">fold AUCs</text>')
        parts.append(f'<text x="{px1}" y="{y - 18}" text-anchor="end" font-family="{MONO}" font-size="15" '
                     f'font-weight="700" fill="{colour}">{r.oof_auc:.3f} [{ci.lower:.3f}, {ci.upper:.3f}]</text>')
    # ---- right panel: reliability diagram
    rx0, ry0, rw, rh = 760, 196, 360, 218
    parts.append(f'<rect x="692" y="120" width="472" height="330" rx="14" fill="{PANEL}"/>')
    parts.append(f'<text x="716" y="158" font-family="{SANS}" font-size="18" font-weight="700" fill="{TEXT}">'
                 f'Reliability diagram (OOF)</text>')
    parts.append(f'<text x="716" y="182" font-family="{MONO}" font-size="12.5" fill="{MUTED}">'
                 f'observed rate vs mean predicted · 10 equal-width bins</text>')
    for tick in (0.0, 0.5, 1.0):
        x, y = rx0 + tick * rw, ry0 + rh - tick * rh
        parts.append(f'<line x1="{x:.0f}" y1="{ry0}" x2="{x:.0f}" y2="{ry0 + rh}" stroke="{GRID}"/>')
        parts.append(f'<line x1="{rx0}" y1="{y:.0f}" x2="{rx0 + rw}" y2="{y:.0f}" stroke="{GRID}"/>')
        parts.append(f'<text x="{x:.0f}" y="{ry0 + rh + 22}" text-anchor="middle" font-family="{MONO}" '
                     f'font-size="12.5" fill="{MUTED}">{tick:.1f}</text>')
        parts.append(f'<text x="{rx0 - 12}" y="{y + 4:.0f}" text-anchor="end" font-family="{MONO}" '
                     f'font-size="12.5" fill="{MUTED}">{tick:.1f}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0}" stroke="{MUTED}" '
                 f'stroke-width="1.5" stroke-dasharray="6 5"/>')
    for r in m["results"]:
        colour = COLOURS[r.name]
        pts = [(rx0 + b.mean_predicted * rw, ry0 + rh - b.observed_rate * rh)
               for b in m["bins"][r.name]]
        points = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2.5"/>')
        for (x, y), b in zip(pts, m["bins"][r.name]):
            radius = 4 + min(7, b.count ** 0.5 / 2.2)  # marker size ~ bin count
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{radius:.1f}" fill="{colour}" '
                         f'fill-opacity="0.8" stroke="{BG}" stroke-width="1.5"/>')
    # ---- bottom strip: calibration metrics + paired inference verdict
    diff, mc = m["diff"], m["mcnemar"]
    parts.append(f'<rect x="36" y="474" width="1128" height="118" rx="14" fill="{PANEL}"/>')
    for i, r in enumerate(m["results"]):
        x = 64 + i * 380
        colour = COLOURS[r.name]
        parts.append(f'<circle cx="{x + 8}" cy="512" r="8" fill="{colour}"/>')
        parts.append(f'<text x="{x + 26}" y="518" font-family="{SANS}" font-size="16" font-weight="600" '
                     f'fill="{TEXT}">{escape(LABELS[r.name])}</text>')
        parts.append(f'<text x="{x}" y="552" font-family="{MONO}" font-size="15" fill="{MUTED}">'
                     f'ECE {r.ece:.3f} · Brier {r.brier:.3f}</text>')
    parts.append(f'<text x="824" y="518" font-family="{SANS}" font-size="16" font-weight="700" fill="{LIME}">'
                 f'Paired inference</text>')
    parts.append(f'<text x="824" y="546" font-family="{MONO}" font-size="14.5" fill="{TEXT}">'
                 f'ΔAUC (HGB − LR) {diff.estimate:+.3f} [{diff.lower:+.3f}, {diff.upper:+.3f}]</text>')
    parts.append(f'<text x="824" y="572" font-family="{MONO}" font-size="14.5" fill="{TEXT}">'
                 f'McNemar exact p = {mc.p_value:.4f} (b={mc.b}, c={mc.c})</text>')
    verdict = ("the interval covers 0 — the apparent gap is not statistically "
               "distinguishable on this dataset." if diff.lower <= 0 <= diff.upper
               else "the interval excludes 0 on this dataset.")
    parts.append(f'<text x="52" y="632" font-family="{SANS}" font-size="15.5" fill="{TEXT}">'
                 f'Reading: {verdict}</text>')
    parts.append(f'<text x="52" y="660" font-family="{MONO}" font-size="12.5" fill="{MUTED}">'
                 f'Regenerate: PYTHONPATH=src python3 scripts/plot_results.py</text>')
    parts.append(f'<text x="1148" y="660" text-anchor="end" font-family="{MONO}" font-size="12.5" '
                 f'fill="{CYAN}">atillai.ir</text></svg>')
    return "\n".join(parts)


def architecture_svg() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="520" viewBox="0 0 1200 520" role="img">',
        f'<rect width="1200" height="520" fill="{BG}"/>',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{LIME}"/></marker></defs>',
        f'<text x="52" y="58" font-family="{SANS}" font-size="29" font-weight="700" fill="{TEXT}">'
        f'Nested CV — tuning inside, honesty outside</text>',
    ]
    # outer loop containing inner loop
    parts.append(f'<rect x="52" y="96" width="560" height="330" rx="18" fill="{PANEL}" stroke="{CYAN}" stroke-width="2.5"/>')
    parts.append(f'<text x="80" y="134" font-family="{MONO}" font-size="16" font-weight="700" fill="{CYAN}">'
                 f'OUTER LOOP · 5 folds — honest generalisation estimate</text>')
    parts.append(f'<rect x="96" y="168" width="472" height="150" rx="14" fill="{BG}" stroke="{MAGENTA}" stroke-width="2.5"/>')
    parts.append(f'<text x="122" y="204" font-family="{MONO}" font-size="15" font-weight="700" fill="{MAGENTA}">'
                 f'INNER LOOP · 3 folds — hyperparameter tuning</text>')
    parts.append(f'<text x="122" y="238" font-family="{SANS}" font-size="15" fill="{TEXT}">'
                 f'GridSearchCV on outer-train only; preprocessing</text>')
    parts.append(f'<text x="122" y="264" font-family="{SANS}" font-size="15" fill="{TEXT}">'
                 f'inside the Pipeline, refit per fold — no leakage.</text>')
    parts.append(f'<text x="122" y="294" font-family="{MONO}" font-size="13" fill="{MUTED}">'
                 f'best params recorded per outer fold</text>')
    parts.append(f'<rect x="96" y="342" width="472" height="58" rx="12" fill="{BG}" stroke="{GRID}"/>')
    parts.append(f'<text x="332" y="378" text-anchor="middle" font-family="{SANS}" font-size="16" '
                 f'font-weight="600" fill="{TEXT}">pooled out-of-fold predictions</text>')
    parts.append(f'<line x1="332" y1="318" x2="332" y2="336" stroke="{LIME}" stroke-width="2.5" marker-end="url(#arr)"/>')
    # right column: guards + outputs
    cards = [
        ("check_leakage()", "target encoding · duplicates · ID-like columns", LIME),
        ("Calibration", "ECE · Brier · reliability bins on OOF scores", CYAN),
        ("Paired inference", "bootstrap ΔAUC CI · exact McNemar", MAGENTA),
        ("markdown_report()", "appendix-ready table — numbers only from OOF", TEXT),
    ]
    for i, (title, sub, colour) in enumerate(cards):
        y = 96 + i * 86
        parts.append(f'<rect x="676" y="{y}" width="472" height="72" rx="14" fill="{PANEL}" stroke="{GRID}"/>')
        parts.append(f'<rect x="676" y="{y}" width="8" height="72" rx="4" fill="{colour}"/>')
        parts.append(f'<text x="708" y="{y + 32}" font-family="{MONO}" font-size="17" font-weight="700" '
                     f'fill="{TEXT}">{escape(title)}</text>')
        parts.append(f'<text x="708" y="{y + 56}" font-family="{SANS}" font-size="14" fill="{MUTED}">{escape(sub)}</text>')
    # OOF predictions feed calibration, paired inference and the report:
    # one spine with a branch into each of those three cards.
    parts.append(f'<path d="M612 371 L644 371 L644 218" fill="none" stroke="{LIME}" stroke-width="2.5"/>')
    for cy in (218, 304, 390):
        parts.append(f'<line x1="644" y1="{cy}" x2="668" y2="{cy}" stroke="{LIME}" '
                     f'stroke-width="2.5" marker-end="url(#arr)"/>')
    parts.append(f'<text x="52" y="474" font-family="{SANS}" font-size="15" fill="{MUTED}">'
                 f'Nothing is ever scored on training data: every metric downstream of the outer loop '
                 f'consumes out-of-fold predictions only.</text></svg>')
    return "\n".join(parts)


def main() -> None:
    metrics = measure()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "results.svg").write_text(results_svg(metrics), encoding="utf-8")
    (ASSETS / "architecture.svg").write_text(architecture_svg(), encoding="utf-8")
    for r in metrics["results"]:
        ci = metrics["cis"][r.name]
        print(f"{r.name}: outer {r.mean_auc:.3f} ± {r.std_auc:.3f} | OOF AUC {r.oof_auc:.3f} "
              f"[{ci.lower:.3f}, {ci.upper:.3f}] | ECE {r.ece:.3f} | Brier {r.brier:.3f} | "
              f"folds {[round(f, 3) for f in r.fold_aucs]}")
    d, mc = metrics["diff"], metrics["mcnemar"]
    print(f"ΔAUC {d.estimate:+.3f} [{d.lower:+.3f}, {d.upper:+.3f}] | "
          f"McNemar p={mc.p_value:.4f} (b={mc.b}, c={mc.c}) | "
          f"leakage warnings: {len(metrics['warnings'])}")
    print("wrote", ASSETS / "results.svg", "and", ASSETS / "architecture.svg")


if __name__ == "__main__":
    main()
