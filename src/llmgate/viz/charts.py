from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llmgate.benchmarks.pareto_real import ParetoPoint
from llmgate.benchmarks.real_dataset import RealRouterAudit

# Warm editorial palette matching PrefLab & LLMGate UI
BG = "#FAF8F4"
PANEL = "#FFFFFF"
INK = "#1D242B"
MUTED = "#5C6670"
GRID = "#E6E0D6"
FOREST = "#1B6B4F"
TERRACOTTA = "#C86442"
SLATE = "#3B5998"
GOLD = "#B8860B"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_roc_and_calibration(audit: RealRouterAudit, out_path: Path) -> Path:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=220)
    fig.patch.set_facecolor(BG)

    # Panel 1: ROC Curve
    fpr = audit.roc_curve["fpr"]
    tpr = audit.roc_curve["tpr"]
    ax1.plot(fpr, tpr, color=FOREST, lw=2.4, label=f"ML Router (AUC = {audit.test_roc_auc:.4f})")
    ax1.fill_between(fpr, tpr, alpha=0.10, color=FOREST)
    ax1.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.3, label="Random (AUC = 0.5000)")
    ax1.set_title("Held-Out ROC Curve (n = 2,000 Real Prompts)", fontsize=11.5, pad=10)
    ax1.set_xlabel("False Positive Rate (Routine → Frontier)")
    ax1.set_ylabel("True Positive Rate (Complex → Frontier)")
    ax1.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9.5)
    ax1.grid(True)
    ax1.text(
        0.04,
        0.10,
        f"95% Bootstrap CI: [{audit.test_roc_auc_ci_low:.4f}, {audit.test_roc_auc_ci_high:.4f}]\n"
        f"5-Fold Train CV AUC: {audit.cv_roc_auc:.4f}\n"
        f"Accuracy: {audit.test_accuracy:.1%}  |  F1: {audit.test_f1:.4f}",
        transform=ax1.transAxes,
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG, "edgecolor": GRID},
    )

    # Panel 2: Reliability Diagram (10-Bin Calibration)
    bins = audit.calibration_bins
    xs = [b["mean_predicted"] for b in bins]
    ys = [b["fraction_positive"] for b in bins]
    ax2.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.3, label="Perfect Calibration")
    ax2.plot(xs, ys, marker="o", color=TERRACOTTA, lw=2.2, ms=6.5, label="Observed Frequency")
    ax2.set_title("Probability Calibration (10-Bin Reliability)", fontsize=11.5, pad=10)
    ax2.set_xlabel("Mean Predicted p(complex)")
    ax2.set_ylabel("Observed Fraction Complex")
    ax2.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9.5)
    ax2.grid(True)
    ax2.text(
        0.48,
        0.10,
        f"Brier Score: {audit.test_brier:.4f}\n10-Bin ECE: {audit.test_ece:.4f}\n(Lower is better)",
        transform=ax2.transAxes,
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG, "edgecolor": GRID},
    )

    fig.suptitle(
        "LLMGate ML Router — Real-Dataset Generalization (Dolly-15k + GSM8K)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_pareto_sweep(points: list[ParetoPoint], out_path: Path) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=220)
    fig.patch.set_facecolor(BG)

    front = next(p for p in points if p.label == "Always-Frontier")
    fast = next(p for p in points if p.label == "Always-Fast")
    sweep = [p for p in points if p.threshold is not None]

    sx = [p.cost_per_1k_usd for p in sweep]
    sy = [p.quality_retention_pct for p in sweep]

    ax.plot(sx, sy, color=FOREST, lw=2.5, marker="o", ms=7, label="LLMGate Threshold Sweep (τ = 0.10 → 0.90)", zorder=3)
    ax.scatter([front.cost_per_1k_usd], [front.quality_retention_pct], color=TERRACOTTA, s=130, marker="s", zorder=5, label=f"Always-Frontier (${front.cost_per_1k_usd:.2f}/1k, 100%)")
    ax.scatter([fast.cost_per_1k_usd], [fast.quality_retention_pct], color=MUTED, s=130, marker="D", zorder=5, label=f"Always-Fast (${fast.cost_per_1k_usd:.2f}/1k, {fast.quality_retention_pct:.1f}%)")

    for p in sweep:
        if p.threshold in (0.20, 0.50, 0.80):
            offsets = {
                0.20: (0.08, 1.15),
                0.50: (0.10, -2.10),
                0.80: (-0.28, -2.10),
            }
            dx, dy = offsets[p.threshold]
            txt = f"τ={p.threshold:.2f}\n(-{p.cost_reduction_pct:.1f}% cost)" if p.threshold == 0.50 else f"τ={p.threshold:.2f}"
            ax.annotate(
                txt,
                xy=(p.cost_per_1k_usd, p.quality_retention_pct),
                xytext=(p.cost_per_1k_usd + dx, p.quality_retention_pct + dy),
                fontsize=8.8,
                fontweight="bold" if p.threshold == 0.50 else "normal",
                color=FOREST if p.threshold == 0.50 else INK,
                arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9},
            )

    ax.set_title("Cost-vs-Quality Pareto Frontier — 1,000 Held-Out Real Prompts (15% Cache Repeat Rate)", fontsize=12, pad=12)
    ax.set_xlabel("Cost per 1,000 Requests (USD, Real Prompt + Response Token Pricing)")
    ax.set_ylabel("Quality Retention vs. Always-Frontier (%)")
    ax.set_ylim(min(sy + [fast.quality_retention_pct]) - 3.0, 102.5)
    ax.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9.3)
    ax.grid(True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_category_and_latency(audit: RealRouterAudit, out_path: Path) -> Path:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor(BG)

    items = sorted(audit.per_category_accuracy.items(), key=lambda kv: kv[1]["accuracy"])
    cats = [k.replace("_", " ") for k, _ in items]
    accs = [v["accuracy"] * 100.0 for _, v in items]
    colors = [FOREST if v["true_tier"] == "fast" else TERRACOTTA for _, v in items]

    y_pos = np.arange(len(cats))
    bars = ax1.barh(y_pos, accs, color=colors, height=0.62, edgecolor=INK, linewidth=0.4)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cats, fontsize=9.5)
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Held-Out Routing Accuracy (%)")
    ax1.set_title("Per-Category Accuracy (Green = Fast, Terracotta = Frontier)", fontsize=11, pad=10)
    ax1.grid(True, axis="x")
    for bar, (_, meta) in zip(bars, items):
        w = bar.get_width()
        ax1.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% (n={meta['count']})", va="center", fontsize=8.5, color=INK)

    # Panel 2: Router single-request latency percentiles
    pct_labels = ["p50\n(Median)", "p95", "p99\n(Tail)"]
    pct_vals = [audit.latency_ms["p50"], audit.latency_ms["p95"], audit.latency_ms["p99"]]
    b2 = ax2.bar(pct_labels, pct_vals, color=[FOREST, SLATE, TERRACOTTA], width=0.52, edgecolor=INK, linewidth=0.4)
    ax2.set_ylabel("Single-Prompt Inference Time (ms)")
    ax2.set_title("Router CPU Latency (n = 300 Real Prompts)", fontsize=11, pad=10)
    ax2.set_ylim(0, max(pct_vals) * 1.28)
    ax2.grid(True, axis="y")
    for bar, val in zip(b2, pct_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(pct_vals) * 0.03, f"{val:.2f} ms", ha="center", fontsize=9.2, fontweight="bold")

    fig.suptitle(
        "LLMGate Diagnostics — Task-Level Generalization & Low-Latency CPU Routing Overhead",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_all_charts(audit: RealRouterAudit, pareto: list[ParetoPoint], fig_dir: Path) -> list[Path]:
    return [
        plot_roc_and_calibration(audit, fig_dir / "01_real_router_roc_calibration.png"),
        plot_pareto_sweep(pareto, fig_dir / "02_pareto_threshold_sweep.png"),
        plot_category_and_latency(audit, fig_dir / "03_category_accuracy_and_latency.png"),
    ]
