from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline

from llmgate.benchmarks.real_dataset import build_real_router_pipeline, build_real_splits


def run_gbdt_and_sensitivity_audit(raw_dir: Path, report_out: Path, seed: int = 42) -> dict[str, Any]:
    """Compare Linear vs. Non-Linear HistGradientBoosting (SVD-64) router and run a 3-regime
    quality-gap sensitivity analysis (10pt, 33pt, 45pt Fast-vs-Frontier gap on complex prompts).
    """
    train_df, test_df = build_real_splits(raw_dir, seed=seed)
    X_tr = train_df["prompt"].tolist()
    y_tr = train_df["label"].to_numpy(dtype=np.int32)
    X_te = test_df["prompt"].tolist()
    y_te = test_df["label"].to_numpy(dtype=np.int32)

    # Model A: Linear TF-IDF + StructuralFeatures
    lin = build_real_router_pipeline().fit(X_tr, y_tr)
    p_lin = lin.predict_proba(X_te)[:, 1]
    t0 = time.perf_counter()
    for p in X_te[:100]:
        lin.predict_proba([p])
    lin_ms = round((time.perf_counter() - t0) * 1000.0 / 100.0, 2)

    # Model B: Non-linear HistGradientBoosting over dense SVD(64) embeddings
    gbdt = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=64, random_state=seed)),
            ("hgb", HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=seed)),
        ]
    ).fit(X_tr, y_tr)
    p_gbdt = gbdt.predict_proba(X_te)[:, 1]
    t0 = time.perf_counter()
    for p in X_te[:100]:
        gbdt.predict_proba([p])
    gbdt_ms = round((time.perf_counter() - t0) * 1000.0 / 100.0, 2)

    # Sensitivity analysis across 3 Fast-vs-Frontier quality-gap regimes at tau=0.50
    routed_front = p_lin >= 0.50
    regimes = {
        "narrow_10pt_gap (fast=0.87, frontier=0.97)": {(0, 0): 0.96, (0, 1): 0.99, (1, 0): 0.87, (1, 1): 0.97},
        "baseline_33pt_gap (fast=0.64, frontier=0.97)": {(0, 0): 0.95, (0, 1): 0.99, (1, 0): 0.64, (1, 1): 0.97},
        "wide_45pt_gap (fast=0.52, frontier=0.97)": {(0, 0): 0.95, (0, 1): 0.99, (1, 0): 0.52, (1, 1): 0.97},
    }
    sensitivity: dict[str, dict[str, float]] = {}
    for name, qmat in regimes.items():
        front_q = float(np.mean([qmat[(int(y), 1)] for y in y_te]))
        fast_q = float(np.mean([qmat[(int(y), 0)] for y in y_te]))
        gate_q = float(np.mean([qmat[(int(y), 1 if rf else 0)] for y, rf in zip(y_te, routed_front)]))
        sensitivity[name] = {
            "always_fast_retention_pct": round((fast_q / front_q) * 100.0, 2),
            "llmgate_tau50_retention_pct": round((gate_q / front_q) * 100.0, 2),
            "retention_gain_over_fast_pts": round(((gate_q - fast_q) / front_q) * 100.0, 2),
        }

    report = {
        "models": {
            "linear_tfidf_struct": {
                "roc_auc": round(float(roc_auc_score(y_te, p_lin)), 4),
                "accuracy": round(float(accuracy_score(y_te, p_lin >= 0.50)), 4),
                "mean_latency_ms": lin_ms,
            },
            "nonlinear_svd64_histgbdt": {
                "roc_auc": round(float(roc_auc_score(y_te, p_gbdt)), 4),
                "accuracy": round(float(accuracy_score(y_te, p_gbdt >= 0.50)), 4),
                "mean_latency_ms": gbdt_ms,
            },
        },
        "quality_gap_sensitivity_tau50": sensitivity,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
