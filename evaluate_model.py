"""
evaluate_model.py — Standalone evaluation for a model trained by train_local.py.

Loads the saved model + its metadata + its feature data, re-labels using the
same horizon the model was trained with, holds out the most recent N rows as
a test set (never seen during training if N <= the last backtest fold size),
and reports accuracy, precision, recall, F1, ROC-AUC, a confusion matrix, and
feature importance.

Usage:
    python evaluate_model.py --ticker SPY
    python evaluate_model.py --ticker GC=F --test_rows 150
    python evaluate_model.py --ticker XAUUSD_X --threshold 0.6
"""

import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_artifacts(ticker: str):
    safe_name = ticker.replace("=", "_")
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")
    feat_path = os.path.join(DATA_DIR, f"{safe_name}_features.parquet")

    for path, label in [(model_path, "model"), (meta_path, "metadata"), (feat_path, "features")]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {label} file: {path}\n"
                f"Run train_local.py --ticker {ticker} first (or check the ticker "
                f"spelling — saved files replace '=' with '_' in filenames)."
            )

    model = joblib.load(model_path)
    with open(meta_path) as f:
        metadata = json.load(f)
    feat_df = pd.read_parquet(feat_path)

    return model, metadata, feat_df


def add_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.copy()
    fwd_return = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = (fwd_return > 0).astype(int)
    df["fwd_return"] = fwd_return
    return df.dropna()


def evaluate(model, feature_cols: list, test_df: pd.DataFrame, threshold: float):
    X_test = test_df[feature_cols]
    y_test = test_df["target"]

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba > threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    cm = confusion_matrix(y_test, preds)

    # Baseline: what accuracy would you get by always predicting the majority class?
    majority_class_rate = max(y_test.mean(), 1 - y_test.mean())

    return metrics, cm, majority_class_rate, preds, proba


def print_report(ticker: str, metrics: dict, cm, majority_class_rate: float, threshold: float, n_test: int):
    print(f"\n{'=' * 55}")
    print(f"Evaluation report: {ticker}  (threshold={threshold}, n_test={n_test})")
    print(f"{'=' * 55}")
    print(f"  Accuracy   : {metrics['accuracy']:.4f}")
    print(f"  Precision  : {metrics['precision']:.4f}  (of predicted 'up', how many were right)")
    print(f"  Recall     : {metrics['recall']:.4f}  (of actual 'up' moves, how many were caught)")
    print(f"  F1         : {metrics['f1']:.4f}  (balance of precision & recall)")
    print(f"  ROC-AUC    : {metrics['roc_auc']:.4f}  (0.5 = coin flip, 1.0 = perfect ranking)")
    print(f"{'-' * 55}")
    print(f"  Majority-class baseline accuracy: {majority_class_rate:.4f}")
    if metrics["accuracy"] <= majority_class_rate + 0.02:
        print("  NOTE: model accuracy is close to (or below) the majority-class")
        print("  baseline — meaning it's not clearly better than always guessing")
        print("  the more common outcome. ROC-AUC is the more honest number to")
        print("  trust here since accuracy alone is misleading on imbalanced data.")
    print(f"{'-' * 55}")
    print("  Confusion matrix:")
    print("                 predicted down   predicted up")
    print(f"  actual down    {cm[0][0]:>13}   {cm[0][1]:>12}")
    print(f"  actual up      {cm[1][0]:>13}   {cm[1][1]:>12}")
    print(f"{'=' * 55}\n")


def print_feature_importance(model, feature_cols: list, top_n: int = 10):
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"Top {top_n} features by importance:")
    for name, score in importance.head(top_n).items():
        bar = "#" * int(30 * score / importance.max())
        print(f"  {name:<16} {score:>6.0f}  {bar}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model trained by train_local.py")
    parser.add_argument("--ticker", type=str, default="SPY", help="Ticker used when training (e.g. SPY, GC=F)")
    parser.add_argument("--test_rows", type=int, default=None,
                         help="Number of most-recent rows to hold out as the test set "
                              "(default: the test_size the model was trained/backtested with)")
    parser.add_argument("--threshold", type=float, default=None,
                         help="Probability threshold for classifying 'up' (default: the "
                              "threshold used during training)")
    args = parser.parse_args()

    model, metadata, feat_df = load_artifacts(args.ticker)

    horizon = metadata["horizon"]
    feature_cols = metadata["feature_cols"]
    test_rows = args.test_rows or metadata["test_size"]
    threshold = args.threshold if args.threshold is not None else metadata["threshold"]

    print(f"Loaded model for {args.ticker} (trained with horizon={horizon}, "
          f"{len(feature_cols)} features)")

    labeled_df = add_labels(feat_df, horizon=horizon)
    if test_rows >= len(labeled_df):
        raise ValueError(
            f"--test_rows ({test_rows}) is >= total available rows ({len(labeled_df)}). "
            f"Pick a smaller --test_rows."
        )

    test_df = labeled_df.tail(test_rows)

    metrics, cm, majority_class_rate, preds, proba = evaluate(model, feature_cols, test_df, threshold)
    print_report(args.ticker, metrics, cm, majority_class_rate, threshold, len(test_df))
    print_feature_importance(model, feature_cols)

    # Save a per-row prediction log so you can inspect exactly where it was right/wrong
    out_path = os.path.join(DATA_DIR, f"{args.ticker.replace('=', '_')}_eval_predictions.csv")
    result_df = test_df[["close", "target", "fwd_return"]].copy()
    result_df["predicted_proba_up"] = proba
    result_df["predicted"] = preds
    result_df["correct"] = (result_df["predicted"] == result_df["target"]).astype(int)
    result_df.to_csv(out_path)
    print(f"Per-row predictions saved to: {out_path}")


if __name__ == "__main__":
    main()