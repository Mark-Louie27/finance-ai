"""
metrics.py — Project Ferl: classification and probability-quality metrics.

AUC measures ranking quality; Brier score and log loss measure the quality
of predicted probabilities. None of these metrics alone establishes a
profitable trading edge.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    brier_score_loss, log_loss,
)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Binary classification metrics. UP (1) is the positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba, dtype=float)
    has_both_classes = np.unique(y_true).size > 1

    # Guard log loss against exact 0/1 probabilities caused by model outputs.
    safe_proba = np.clip(y_proba, 1e-7, 1 - 1e-7)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_proba) if has_both_classes else float("nan"),
        "brier": brier_score_loss(y_true, safe_proba),
        "log_loss": log_loss(y_true, safe_proba, labels=[0, 1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def classification_report_str(y_true, y_pred) -> str:
    """Human-readable per-class precision/recall/F1."""
    return classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["DOWN", "UP"], zero_division=0
    )


def annualization_periods(interval: str, market_type: str = "fx") -> int:
    """Return expected bars/year for Sharpe annualization.

    FX/most traditional markets use 252 trading days; 24/7 markets such as
    crypto use 365 days. Intraday bars assume 24 hours per active day. This
    is an approximation and should be overridden for exchange-specific
    calendars or sessions when those are modeled explicitly.
    """
    market_type = market_type.lower()
    days_per_year = 365 if market_type == "crypto" else 252

    if interval == "1d":
        return days_per_year

    unit = interval[-1:]
    try:
        amount = int(interval[:-1])
    except (TypeError, ValueError):
        raise ValueError(f"Unsupported interval for annualization: {interval!r}")

    if amount <= 0 or unit not in {"m", "h"}:
        raise ValueError(f"Unsupported interval for annualization: {interval!r}")

    minutes_per_bar = amount if unit == "m" else amount * 60
    if minutes_per_bar > 24 * 60 or (24 * 60) % minutes_per_bar != 0:
        raise ValueError(f"Interval must divide evenly into 24 hours: {interval!r}")

    return days_per_year * (24 * 60 // minutes_per_bar)
