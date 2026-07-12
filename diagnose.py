"""
diagnose.py — Project Ferl: figure out WHY a pair isn't trading or isn't
learning, instead of guessing.

For each trained ticker, prints:
  - barrier_touched breakdown from training (upper/lower/vertical %) —
    if "vertical" dominates, your barriers are too wide / horizon too short,
    and labels are mostly noise (explains AUC ~ 0.5).
  - predicted probability distribution on the most recent data (min/mean/
    max/percentiles) — if everything clusters near 0.50, that's WHY the
    0.55 threshold produces zero trades, not a bug.
  - feature importance ranking from meta.json.

Usage:
    python diagnose.py
    python diagnose.py --tickers EURUSD=X USDJPY=X
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from config import UNIVERSE, MODEL_DIR, PT_MULT, SL_MULT, VOL_SPAN
from features import fetch_data, add_features
from labeling import triple_barrier_labels
from modeling import StackedEnsembleModel  # noqa: F401  (needed to unpickle)


def diagnose_ticker(ticker: str, period: str, interval: str):
    safe_name = ticker.replace("=", "_")
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")

    if not os.path.exists(model_path):
        print(f"\n{ticker}: not trained yet — skipping")
        return

    with open(meta_path) as f:
        meta = json.load(f)
    model = joblib.load(model_path)
    feature_cols = meta["feature_cols"]
    threshold = meta["threshold"]
    lp = meta.get("labeling_params", {"pt_mult": PT_MULT, "sl_mult": SL_MULT, "vol_span": VOL_SPAN})

    print(f"\n{'='*60}\n{ticker}\n{'='*60}")

    # --- 1. Re-run labeling to see the barrier-touch breakdown ---
    df = fetch_data(ticker, period=period, interval=interval)
    feat_df = add_features(df)
    horizon = meta["horizon"]
    labeled = triple_barrier_labels(
        feat_df, horizon=horizon, pt_mult=lp["pt_mult"], sl_mult=lp["sl_mult"], vol_span=lp["vol_span"]
    )
    touch_pct = labeled["barrier_touched"].value_counts(normalize=True) * 100
    print("Barrier touch breakdown (training data):")
    for kind, pct in touch_pct.items():
        print(f"   {kind:10s}: {pct:5.1f}%")
    if touch_pct.get("vertical", 0) > 60:
        print("   -> WARNING: >60% of labels hit the TIME barrier, not TP/SL.")
        print("      Labels are mostly 'sign of a small random move' — hard to")
        print("      learn. Try: wider horizon, or smaller pt_mult/sl_mult so")
        print("      barriers actually get touched more often.")

    # --- 2. Probability distribution on the full labeled set ---
    X = labeled[feature_cols]
    proba = model.predict_proba(X)[:, 1]
    print(f"\nPredicted probability distribution ({len(proba)} bars):")
    qs = [0, 5, 25, 50, 75, 95, 100]
    percentiles = np.percentile(proba, qs)
    for q, v in zip(qs, percentiles):
        print(f"   p{q:3d}: {v:.4f}")
    pct_above_thresh = (proba >= threshold).mean() * 100
    pct_below_inv = (proba <= (1 - threshold)).mean() * 100
    print(f"   % of bars that would trigger LONG (>= {threshold}): {pct_above_thresh:.1f}%")
    print(f"   % of bars that would trigger SHORT (<= {1-threshold:.2f}): {pct_below_inv:.1f}%")
    if pct_above_thresh + pct_below_inv < 2:
        print(f"   -> WARNING: model almost never reaches the {threshold} threshold.")
        print(f"      Its probabilities are clustering near 0.50 — either there's")
        print(f"      genuinely no strong edge, or {threshold} is too strict for")
        print(f"      this pair's actual probability range. Try lowering")
        print(f"      SIGNAL_THRESHOLD for this pair, or treat this as a 'no")
        print(f"      edge yet' result and leave it out of your watchlist.")

    # --- 3. Top features ---
    importances = pd.Series(meta["feature_importances"]).sort_values(ascending=False)
    print(f"\nTop 5 features: {importances.head(5).to_dict()}")
    print(f"AUC={meta['avg_fold_auc']:.4f}  F1={meta['avg_fold_f1']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=None)
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else list(UNIVERSE.keys())
    for ticker in tickers:
        if ticker not in UNIVERSE:
            continue
        settings = UNIVERSE[ticker]
        try:
            diagnose_ticker(ticker, settings["period"], settings["interval"])
        except Exception as e:
            print(f"\n{ticker}: diagnostic failed — {e}")


if __name__ == "__main__":
    main()