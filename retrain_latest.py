"""
retrain_latest.py — Retrain a model on the freshest available data.

Important framing: LightGBM (and gradient-boosted trees generally) aren't built
for incremental/online learning the way a neural net can be fine-tuned. "Improving
the model with latest data" for this kind of model means a full retrain on an
updated data window, not a partial update. This script does that safely:

    1. Backs up the current model + metadata (timestamped, never silently lost)
    2. Re-downloads data up to today, using the same ticker/horizon/settings
       as the existing model (or overrides you pass in)
    3. Retrains with the same walk-forward procedure as train_local.py
    4. Prints a before/after comparison (old avg AUC vs new avg AUC)
    5. Only overwrites the "live" model files — the backup is always kept

Usage:
    python retrain_latest.py --ticker SPY
    python retrain_latest.py --ticker GC=F --period 6y
    python retrain_latest.py --ticker SPY --horizon 10   # override horizon too
"""

import argparse
import json
import os
import shutil
from datetime import datetime, timezone

import joblib
import pandas as pd
import pandas_ta_classic as ta
import yfinance as yf
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
BACKUP_DIR = os.path.join(BASE_DIR, "models", "backups")
os.makedirs(BACKUP_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Same pipeline steps as train_local.py (kept self-contained on purpose so
# this script has no import dependency on train_local.py's internals)
# ---------------------------------------------------------------------------

def fetch_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    print(f"Downloading fresh data for {ticker} ({period}, {interval}) ...")
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for '{ticker}'.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df = df.dropna()
    print(f"  Got {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rsi_14"] = ta.rsi(df["close"], length=14)

    macd = ta.macd(df["close"])
    macd_col = [c for c in macd.columns if c.startswith("MACD_")][0]
    macds_col = [c for c in macd.columns if c.startswith("MACDs_")][0]
    df["macd"] = macd[macd_col]
    df["macd_signal"] = macd[macds_col]

    df["ema_20"] = ta.ema(df["close"], length=20)
    df["ema_50"] = ta.ema(df["close"], length=50)
    df["ema_ratio"] = df["ema_20"] / df["ema_50"]

    bb = ta.bbands(df["close"], length=20)
    bbu_col = [c for c in bb.columns if c.startswith("BBU")][0]
    bbl_col = [c for c in bb.columns if c.startswith("BBL")][0]
    df["bb_width"] = (bb[bbu_col] - bb[bbl_col]) / df["close"]

    df["atr_14"] = ta.atr(df["high"], df["low"], df["close"], length=14)
    df["vol_ma_ratio"] = df["volume"] / df["volume"].rolling(20).mean()

    for lag in [1, 2, 3, 5, 10]:
        df[f"return_{lag}d"] = df["close"].pct_change(lag)

    df["above_ema50"] = (df["close"] > df["ema_50"]).astype(int)
    return df.dropna()


def add_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.copy()
    fwd_return = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = (fwd_return > 0).astype(int)
    df["fwd_return"] = fwd_return
    return df.dropna()


def train_walk_forward(df: pd.DataFrame, n_splits: int, test_size: int):
    exclude = ["open", "high", "low", "close", "volume", "target", "fwd_return"]
    feature_cols = [c for c in df.columns if c not in exclude]
    X, y = df[feature_cols], df["target"]

    n_rows = len(X)
    required = (n_splits + 1) * test_size
    if required > n_rows:
        max_test_size = n_rows // (n_splits + 1)
        if max_test_size >= 30:
            print(f"  NOTE: shrinking test_size {test_size} -> {max_test_size}")
            test_size = max_test_size
        else:
            n_splits = max(2, n_rows // 60 - 1)
            test_size = max(30, n_rows // (n_splits + 1))
            print(f"  NOTE: reducing to n_splits={n_splits}, test_size={test_size}")

    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    fold_scores, models = [], []

    for i, (train_idx, test_idx) in enumerate(tscv.split(X)):
        model = LGBMClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[test_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        acc = accuracy_score(y.iloc[test_idx], preds)
        auc = roc_auc_score(y.iloc[test_idx], proba)
        fold_scores.append({"fold": i, "accuracy": acc, "auc": auc})
        models.append(model)
        print(f"  Fold {i}: accuracy={acc:.4f}  auc={auc:.4f}")

    scores_df = pd.DataFrame(fold_scores)
    return models, scores_df, feature_cols, n_splits, test_size


# ---------------------------------------------------------------------------
# Backup + versioning
# ---------------------------------------------------------------------------

def backup_existing(safe_name: str):
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")

    if not os.path.exists(model_path):
        print("No existing model found — this will be a first-time training run, not a retrain.")
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_model = os.path.join(BACKUP_DIR, f"{safe_name}_lgbm_v1_{timestamp}.pkl")
    backup_meta = os.path.join(BACKUP_DIR, f"{safe_name}_lgbm_v1_{timestamp}.meta.json")

    shutil.copy2(model_path, backup_model)
    old_meta = None
    if os.path.exists(meta_path):
        shutil.copy2(meta_path, backup_meta)
        with open(meta_path) as f:
            old_meta = json.load(f)

    print(f"Backed up previous model to: {backup_model}")
    return old_meta


def main():
    parser = argparse.ArgumentParser(description="Retrain a model on the latest available data.")
    parser.add_argument("--ticker", type=str, required=True)
    parser.add_argument("--period", type=str, default=None, help="Override history window (default: reuse previous, or 5y if none)")
    parser.add_argument("--interval", type=str, default=None, help="Override bar interval (default: reuse previous, or 1d)")
    parser.add_argument("--horizon", type=int, default=None, help="Override prediction horizon (default: reuse previous, or 5)")
    parser.add_argument("--n_splits", type=int, default=None, help="Override fold count (default: reuse previous, or 5)")
    parser.add_argument("--test_size", type=int, default=None, help="Override test fold size (default: reuse previous, or 252)")
    parser.add_argument("--threshold", type=float, default=None, help="Override decision threshold (default: reuse previous, or 0.55)")
    args = parser.parse_args()

    safe_name = args.ticker.replace("=", "_")
    old_meta = backup_existing(safe_name)

    # Reuse previous settings unless explicitly overridden, so a plain
    # `python retrain_latest.py --ticker SPY` "just works" the same way it
    # was originally trained, but on fresher data.
    period = args.period or (old_meta["period"] if old_meta else "5y")
    interval = args.interval or (old_meta["interval"] if old_meta else "1d")
    horizon = args.horizon or (old_meta["horizon"] if old_meta else 5)
    n_splits = args.n_splits or (old_meta["n_splits"] if old_meta else 5)
    test_size = args.test_size or (old_meta["test_size"] if old_meta else 252)
    threshold = args.threshold if args.threshold is not None else (old_meta["threshold"] if old_meta else 0.55)

    df = fetch_data(args.ticker, period=period, interval=interval)
    feat_df = add_features(df)
    labeled_df = add_labels(feat_df, horizon=horizon)

    print(f"\nRetraining on {len(labeled_df)} labeled rows ...")
    models, scores_df, feature_cols, n_splits, test_size = train_walk_forward(
        labeled_df, n_splits=n_splits, test_size=test_size
    )
    final_model = models[-1]
    new_avg_auc = float(scores_df["auc"].mean())

    # Save over the "live" model files
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    feat_path = os.path.join(DATA_DIR, f"{safe_name}_features.parquet")
    scores_path = os.path.join(DATA_DIR, f"{safe_name}_fold_scores.csv")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")

    joblib.dump(final_model, model_path)
    feat_df.to_parquet(feat_path)
    scores_df.to_csv(scores_path, index=False)

    metadata = {
        "ticker": args.ticker,
        "horizon": horizon,
        "period": period,
        "interval": interval,
        "n_splits": n_splits,
        "test_size": test_size,
        "threshold": threshold,
        "feature_cols": feature_cols,
        "avg_fold_auc": new_avg_auc,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows_trained_on": len(feat_df),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved retrained model to: {model_path}")

    # Before/after comparison — the whole point of this script
    print(f"\n{'=' * 50}")
    print("Retrain comparison")
    print(f"{'=' * 50}")
    if old_meta and "avg_fold_auc" in old_meta:
        old_auc = old_meta["avg_fold_auc"]
        delta = new_avg_auc - old_auc
        direction = "improved" if delta > 0.005 else ("worsened" if delta < -0.005 else "about the same")
        print(f"  Previous avg fold AUC: {old_auc:.4f}  (trained {old_meta.get('trained_at', 'unknown')})")
        print(f"  New avg fold AUC:      {new_avg_auc:.4f}")
        print(f"  Change: {delta:+.4f}  ({direction})")
        if delta < -0.02:
            print("  WARNING: new model is meaningfully worse. Consider restoring the")
            print(f"  backup from {BACKUP_DIR} instead of using this version.")
    else:
        print(f"  New avg fold AUC: {new_avg_auc:.4f}  (no previous run to compare against)")
    print(f"{'=' * 50}")
    print("\nRun evaluate_model.py next to check this on a held-out test set.")


if __name__ == "__main__":
    main()