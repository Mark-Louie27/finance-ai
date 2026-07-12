"""
metrics.py — Project Ferl: full classification metrics beyond just AUC.

Used by modeling.py during training (per fold) and by visualize.py for
charts. Kept as plain dicts/DataFrames so it's easy to serialize to JSON/CSV
for a job post or report.
"""

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Standard binary classification metrics. UP (1) is the positive class."""
    has_both_classes = len(set(y_true)) > 1
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_proba) if has_both_classes else float("nan"),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),  # [[TN,FP],[FN,TP]]
    }


def classification_report_str(y_true, y_pred) -> str:
    """Human-readable per-class precision/recall/F1 — good to paste directly
    into a README or job post as evidence of model quality."""
    return classification_report(y_true, y_pred, target_names=["DOWN", "UP"], zero_division=0)