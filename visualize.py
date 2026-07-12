"""
visualize.py — Project Ferl: evaluation charts, saved as PNGs.

Per-ticker charts (call plot_all_for_ticker):
    roc_curve.png             - ROC for each base model + stacked ensemble
    precision_recall_curve.png
    confusion_matrix.png      - stacked ensemble, last fold
    feature_importance.png    - top-K features by LightGBM importance
    equity_curve.png          - backtest equity curve
    fold_metrics.png          - AUC/F1/precision/recall across folds

Portfolio-level chart (call plot_universe_summary, from train_all.py after
all tickers are trained):
    reports/summary_dashboard.png - AUC/F1 comparison across every pair,
    good for a single screenshot to attach to a job post.
"""

import os

import matplotlib
matplotlib.use("Agg")  # no display in this environment
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})

COLORS = {"lgbm": "#2E86AB", "rf": "#A23B72", "logreg": "#F18F01", "stacked": "#1B1B1B"}


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_roc_curve(y_true, proba_dict: dict, save_path: str, title: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc_val = np.trapz(tpr, fpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})",
                color=COLORS.get(name, None), linewidth=2 if name == "stacked" else 1.3)
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {title}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_precision_recall_curve(y_true, proba_dict: dict, save_path: str, title: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in proba_dict.items():
        prec, rec, _ = precision_recall_curve(y_true, proba)
        ax.plot(rec, prec, label=name, color=COLORS.get(name, None),
                linewidth=2 if name == "stacked" else 1.3)
    base_rate = float(np.mean(y_true))
    ax.axhline(base_rate, linestyle="--", color="gray", linewidth=1, label=f"baseline ({base_rate:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {title}")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, save_path: str, title: str, labels=("DOWN", "UP")):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {title}")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(importances: pd.Series, save_path: str, title: str, top_n: int = 15):
    top = importances.sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(top))))
    ax.barh(top.index, top.values, color="#2E86AB")
    ax.set_xlabel("LightGBM importance (split count)")
    ax.set_title(f"Feature Importance — {title}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_equity_curve(bt_df: pd.DataFrame, save_path: str, title: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(bt_df.index, bt_df["equity"], color="#2E86AB", linewidth=1.5)
    ax.axhline(bt_df["equity"].iloc[0], linestyle="--", color="gray", linewidth=1)
    ax.set_ylabel("Equity ($)")
    ax.set_title(f"Backtest Equity Curve — {title}")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_fold_metrics(scores_df: pd.DataFrame, save_path: str, title: str):
    metric_cols = [c for c in ["auc", "f1", "precision", "recall"] if c in scores_df.columns]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(scores_df))
    width = 0.8 / len(metric_cols)
    for i, col in enumerate(metric_cols):
        ax.bar(x + i * width, scores_df[col], width=width, label=col)
    ax.axhline(0.5, linestyle="--", color="gray", linewidth=1)
    ax.set_xticks(x + width * (len(metric_cols) - 1) / 2)
    ax.set_xticklabels([f"fold {i}" for i in scores_df["fold"]])
    ax.set_ylim(0, 1)
    ax.set_title(f"Per-Fold Metrics — {title}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_all_for_ticker(ticker: str, y_test, proba_dict: dict, cm, importances,
                         bt_df, scores_df, reports_dir: str):
    safe_name = ticker.replace("=", "_")
    out_dir = os.path.join(reports_dir, safe_name)
    _ensure_dir(out_dir)

    plot_roc_curve(y_test, proba_dict, os.path.join(out_dir, "roc_curve.png"), ticker)
    plot_precision_recall_curve(y_test, proba_dict, os.path.join(out_dir, "precision_recall_curve.png"), ticker)
    plot_confusion_matrix(cm, os.path.join(out_dir, "confusion_matrix.png"), ticker)
    plot_feature_importance(importances, os.path.join(out_dir, "feature_importance.png"), ticker)
    plot_equity_curve(bt_df, os.path.join(out_dir, "equity_curve.png"), ticker)
    plot_fold_metrics(scores_df, os.path.join(out_dir, "fold_metrics.png"), ticker)
    print(f"[charts] saved to {out_dir}/")
    return out_dir


def plot_universe_summary(summary_df: pd.DataFrame, save_path: str):
    """One dashboard comparing every trained pair — AUC, F1, and total
    backtest return side by side. Designed to be screenshot-able for a job
    post / portfolio piece."""
    metrics_to_plot = [c for c in ["avg_auc_stacked", "avg_f1_stacked", "total_return"]
                        if c in summary_df.columns]
    df = summary_df.dropna(subset=["ticker"]).set_index("ticker")

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5.5 * len(metrics_to_plot), 4.5))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    for ax, col in zip(axes, metrics_to_plot):
        values = df[col]
        colors = ["#2E86AB" if v >= (0.5 if "auc" in col or "f1" in col else 0) else "#C1121F"
                   for v in values]
        ax.bar(values.index, values.values, color=colors)
        if col in ("avg_auc_stacked", "avg_f1_stacked"):
            ax.axhline(0.5, linestyle="--", color="gray", linewidth=1)
        ax.set_title(col.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle("Project Ferl — Universe Performance Summary", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[charts] universe summary saved to {save_path}")