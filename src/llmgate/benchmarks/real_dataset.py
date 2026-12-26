from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from llmgate.routing.classifier import StructuralFeatures

HF_URLS = {
    "dolly_15k.parquet": "https://huggingface.co/api/datasets/databricks/databricks-dolly-15k/parquet/default/train/0.parquet",
    "gsm8k_train.parquet": "https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/train/0.parquet",
    "gsm8k_test.parquet": "https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/test/0.parquet",
}

FAST_CATEGORIES = {"classification", "information_extraction", "closed_qa", "summarization"}
FRONTIER_DOLLY_CATEGORIES = {"brainstorming", "creative_writing", "general_qa"}


@dataclass
class RealRouterAudit:
    dataset_sources: list[str]
    train_size: int
    test_size: int
    cv_roc_auc: float
    test_roc_auc: float
    test_roc_auc_ci_low: float
    test_roc_auc_ci_high: float
    test_accuracy: float
    test_f1: float
    test_brier: float
    test_ece: float
    confusion_matrix: list[list[int]]
    per_category_accuracy: dict[str, dict[str, Any]]
    latency_ms: dict[str, float]
    roc_curve: dict[str, list[float]]
    calibration_bins: list[dict[str, float]]
    false_negatives: list[dict[str, Any]]
    false_positives: list[dict[str, Any]]


def ensure_real_datasets(raw_dir: Path) -> dict[str, Path]:
    """Download Dolly-15k and GSM8K Parquet files from HuggingFace if not already cached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, url in HF_URLS.items():
        dest = raw_dir / fname
        if not dest.exists():
            urllib.request.urlretrieve(url, dest)
        paths[fname] = dest
    return paths


def _format_dolly_prompt(row: pd.Series) -> str:
    # Use pure instruction text (never prepend a synthetic "Context:" tag or rely on
    # context-presence as a shortcut feature for closed_qa/summarization/extraction).
    return str(row["instruction"]).strip()


def build_real_splits(raw_dir: Path, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic, zero-leakage train (6,000) and test (2,000) real prompt splits.

    - Label 0 (FAST): Dolly-15k classification, information_extraction, closed_qa, summarization.
    - Label 1 (FRONTIER): GSM8K multi-step math + Dolly-15k brainstorming, creative_writing, general_qa.
    - GSM8K test split is reserved exclusively for held-out test evaluation (zero overlap).
    """
    paths = ensure_real_datasets(raw_dir)
    dolly = pd.read_parquet(paths["dolly_15k.parquet"])
    gsm_train = pd.read_parquet(paths["gsm8k_train.parquet"])
    gsm_test = pd.read_parquet(paths["gsm8k_test.parquet"])

    # Fast tier from Dolly-15k
    dolly_fast = dolly[dolly["category"].isin(FAST_CATEGORIES)].copy()
    dolly_fast["prompt"] = dolly_fast.apply(_format_dolly_prompt, axis=1)
    dolly_fast["reference_response"] = dolly_fast["response"].astype(str)
    dolly_fast["label"] = 0
    dolly_fast["source"] = "databricks/dolly-15k"
    dolly_fast = dolly_fast[["prompt", "reference_response", "label", "category", "source"]]

    # Frontier tier from Dolly-15k open-ended synthesis/reasoning
    dolly_front = dolly[dolly["category"].isin(FRONTIER_DOLLY_CATEGORIES)].copy()
    dolly_front["prompt"] = dolly_front.apply(_format_dolly_prompt, axis=1)
    dolly_front["reference_response"] = dolly_front["response"].astype(str)
    dolly_front["label"] = 1
    dolly_front["source"] = "databricks/dolly-15k"
    dolly_front = dolly_front[["prompt", "reference_response", "label", "category", "source"]]

    # Frontier tier from GSM8K multi-step reasoning
    gsm_tr_df = pd.DataFrame(
        {
            "prompt": gsm_train["question"].astype(str).str.strip(),
            "reference_response": gsm_train["answer"].astype(str),
            "label": 1,
            "category": "gsm8k_math",
            "source": "openai/gsm8k",
        }
    )
    gsm_te_df = pd.DataFrame(
        {
            "prompt": gsm_test["question"].astype(str).str.strip(),
            "reference_response": gsm_test["answer"].astype(str),
            "label": 1,
            "category": "gsm8k_math",
            "source": "openai/gsm8k",
        }
    )

    # Deduplicate exact prompts before splitting to guarantee 0 leakage
    dolly_fast = dolly_fast.drop_duplicates(subset=["prompt"]).reset_index(drop=True)
    dolly_front = dolly_front.drop_duplicates(subset=["prompt"]).reset_index(drop=True)

    # Split Dolly-fast: 3,000 train, 1,000 test (stratified by category)
    fast_pool = dolly_fast.sample(n=4000, random_state=seed)
    fast_train, fast_test = train_test_split(
        fast_pool, test_size=1000, stratify=fast_pool["category"], random_state=seed
    )

    # Split Dolly-frontier: 1,500 train, 500 test (stratified by category)
    front_dolly_pool = dolly_front.sample(n=2000, random_state=seed)
    front_dolly_train, front_dolly_test = train_test_split(
        front_dolly_pool, test_size=500, stratify=front_dolly_pool["category"], random_state=seed
    )

    # Sample GSM8K: 1,500 from official train, 500 from official test
    gsm_tr_sample = gsm_tr_df.sample(n=1500, random_state=seed)
    gsm_te_sample = gsm_te_df.sample(n=500, random_state=seed)

    train_df = (
        pd.concat([fast_train, front_dolly_train, gsm_tr_sample], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    test_df = (
        pd.concat([fast_test, front_dolly_test, gsm_te_sample], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    # Assert zero exact-prompt overlap between train and test
    overlap = set(train_df["prompt"]).intersection(set(test_df["prompt"]))
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping prompts"
    return train_df, test_df


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_pred = float(np.mean(y_prob[mask]))
        frac_pos = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(mean_pred - frac_pos)
        bins_out.append(
            {
                "bin_center": round((lo + hi) / 2.0, 3),
                "mean_predicted": round(mean_pred, 4),
                "fraction_positive": round(frac_pos, 4),
                "count": cnt,
            }
        )
    return round(float(ece), 4), bins_out


def _bootstrap_auc_ci(
    y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 200, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], y_prob[idx])))
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


def build_real_router_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=8000,
                                sublinear_tf=True,
                            ),
                        ),
                        ("struct", StructuralFeatures()),
                    ]
                ),
            ),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
        ]
    )


def train_and_audit_real_router(
    raw_dir: Path,
    model_out: Path,
    report_out: Path,
    seed: int = 42,
) -> tuple[Pipeline, RealRouterAudit, pd.DataFrame]:
    """Train MLComplexityRouter on 6,000 real prompts and audit on 2,000 unseen test prompts."""
    train_df, test_df = build_real_splits(raw_dir, seed=seed)
    X_train = train_df["prompt"].tolist()
    y_train = train_df["label"].to_numpy(dtype=np.int32)
    X_test = test_df["prompt"].tolist()
    y_test = test_df["label"].to_numpy(dtype=np.int32)

    pipe = build_real_router_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cv_auc = round(float(roc_auc_score(y_train, cv_probs)), 4)

    pipe.fit(X_train, y_train)

    # Measure per-request single-prompt routing latency on 300 real test prompts
    single_lats: list[float] = []
    for p in X_test[:300]:
        t0 = time.perf_counter()
        pipe.predict_proba([p])
        single_lats.append((time.perf_counter() - t0) * 1000.0)

    test_probs = pipe.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.50).astype(np.int32)

    test_auc = round(float(roc_auc_score(y_test, test_probs)), 4)
    ci_lo, ci_hi = _bootstrap_auc_ci(y_test, test_probs, n_boot=200, seed=seed)
    test_acc = round(float(accuracy_score(y_test, test_preds)), 4)
    test_f1 = round(float(f1_score(y_test, test_preds)), 4)
    test_brier = round(float(brier_score_loss(y_test, test_probs)), 4)
    test_ece, cal_bins = _compute_ece(y_test, test_probs, n_bins=10)
    cm = confusion_matrix(y_test, test_preds).tolist()

    fpr, tpr, _ = roc_curve(y_test, test_probs)
    # Subsample ROC curve to ~120 points for compact JSON
    step = max(1, len(fpr) // 120)
    roc_data = {
        "fpr": [round(float(x), 4) for x in fpr[::step]] + [1.0],
        "tpr": [round(float(x), 4) for x in tpr[::step]] + [1.0],
    }

    # Per-category breakdown
    test_eval = test_df.copy()
    test_eval["prob"] = test_probs
    test_eval["pred"] = test_preds
    per_cat: dict[str, dict[str, Any]] = {}
    for cat, grp in test_eval.groupby("category"):
        acc = float(accuracy_score(grp["label"], grp["pred"]))
        per_cat[str(cat)] = {
            "count": int(len(grp)),
            "true_tier": "frontier" if int(grp["label"].iloc[0]) == 1 else "fast",
            "accuracy": round(acc, 4),
            "mean_p_complex": round(float(grp["prob"].mean()), 4),
        }

    # Honest error analysis: worst 5 false negatives & worst 5 false positives
    fn_df = test_eval[(test_eval["label"] == 1) & (test_eval["pred"] == 0)].sort_values("prob").head(5)
    fp_df = test_eval[(test_eval["label"] == 0) & (test_eval["pred"] == 1)].sort_values("prob", ascending=False).head(5)

    def _err_rows(df_err: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for _, r in df_err.iterrows():
            out.append(
                {
                    "category": str(r["category"]),
                    "source": str(r["source"]),
                    "true_label": int(r["label"]),
                    "p_complex": round(float(r["prob"]), 4),
                    "prompt_preview": str(r["prompt"]).replace("\n", " ")[:180],
                }
            )
        return out

    audit = RealRouterAudit(
        dataset_sources=["databricks/databricks-dolly-15k", "openai/gsm8k"],
        train_size=len(train_df),
        test_size=len(test_df),
        cv_roc_auc=cv_auc,
        test_roc_auc=test_auc,
        test_roc_auc_ci_low=ci_lo,
        test_roc_auc_ci_high=ci_hi,
        test_accuracy=test_acc,
        test_f1=test_f1,
        test_brier=test_brier,
        test_ece=test_ece,
        confusion_matrix=cm,
        per_category_accuracy=per_cat,
        latency_ms={
            "p50": round(float(np.percentile(single_lats, 50)), 3),
            "p95": round(float(np.percentile(single_lats, 95)), 3),
            "p99": round(float(np.percentile(single_lats, 99)), 3),
        },
        roc_curve=roc_data,
        calibration_bins=cal_bins,
        false_negatives=_err_rows(fn_df),
        false_positives=_err_rows(fp_df),
    )

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(asdict(audit), indent=2), encoding="utf-8")
    return pipe, audit, test_eval
