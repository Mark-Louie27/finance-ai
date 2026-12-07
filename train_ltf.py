"""
train_ltf.py — Project Ferl: trains the LOWER-TIMEFRAME universe
(config.LTF_UNIVERSE) -- 15m entry bars with a 1h higher-timeframe trend
bias merged in, matching the standard SMC multi-timeframe structure (HTF
gives directional context, LTF gives entry timing).

This is a separate script from train_all.py (not a flag on it) so your
existing 1h pipeline stays untouched -- LTF models save under a distinct
filename tag ("_ltf") so they don't collide with your 1h models for the
same ticker.

Usage:
    python train_ltf.py
    python train_ltf.py --tickers EURUSD=X

Output per ticker (note the _ltf filename tag):
    models/{TICKER}_ltf_lgbm_v1.pkl
    models/{TICKER}_ltf_lgbm_v1.meta.json
    data/{TICKER}_ltf_features.parquet
    data/{TICKER}_ltf_fold_scores.csv
"""

import argparse
import traceback

import pandas as pd

from config import (
    LTF_UNIVERSE, LTF_HORIZON_BARS, SIGNAL_THRESHOLD, MODEL_DIR, DATA_DIR,
    PT_MULT, SL_MULT, VOL_SPAN, FEATURE_TOP_K,
)
from features import fetch_data, add_features, compute_htf_bias, merge_htf_bias
from labeling import triple_barrier_labels
from modeling import train_walk_forward, backtest, save_artifacts


def train_one_ltf(ticker: str, settings: dict) -> dict:
    print(f"\n{'='*60}\n{ticker}  (LTF: {settings['interval']}, HTF bias: {settings['htf_interval']})\n{'='*60}")

    df = fetch_data(ticker, period=settings["period"], interval=settings["interval"])
    feat_df = add_features(df)

    htf_raw = fetch_data(ticker, period=settings["htf_period"], interval=settings["htf_interval"])
    htf_bias = compute_htf_bias(htf_raw)
    feat_df = merge_htf_bias(feat_df, htf_bias)
    print(f"[htf] merged htf_ema_ratio / htf_above_ema50 / htf_rsi_14 -> {len(feat_df)} rows remain")

    labeled_df = triple_barrier_labels(
        feat_df, horizon=LTF_HORIZON_BARS, pt_mult=PT_MULT, sl_mult=SL_MULT, vol_span=VOL_SPAN
    )

    # 15m accumulates far more bars than 1h over the same period, but
    # yfinance's 60d cap on 15m means less total history -- scale test_size down
    test_size = min(300, len(labeled_df) // 8)
    stacked_models, scores_df, feature_cols, n_splits, importances, last_fold_eval = \
        train_walk_forward(labeled_df, n_splits=4, test_size=test_size, feature_top_k=FEATURE_TOP_K)

    test_size_actual = int(scores_df.iloc[-1]["n_test"])
    test_df = labeled_df.iloc[-test_size_actual:]
    final_model = stacked_models[-1]

    market_type = "crypto" if ticker.upper().endswith("-USD") else "fx"
    bt_df, bt_stats = backtest(
        test_df, final_model, feature_cols, threshold=SIGNAL_THRESHOLD,
        interval=settings["interval"], market_type=market_type,
    )

    model_path, meta_path = save_artifacts(
        ticker, final_model, feat_df, scores_df, feature_cols=feature_cols,
        importances=importances, horizon=LTF_HORIZON_BARS, period=settings["period"],
        interval=settings["interval"], n_splits=n_splits, threshold=SIGNAL_THRESHOLD,
        backtest_stats=bt_stats, model_dir=MODEL_DIR, data_dir=DATA_DIR,
        labeling_params={
            "pt_mult": PT_MULT, "sl_mult": SL_MULT, "vol_span": VOL_SPAN,
            "htf_interval": settings["htf_interval"], "htf_period": settings["htf_period"],
        },
        classification_report=last_fold_eval["classification_report"],
        labeled_data_end=labeled_df.index.max(), file_tag="_ltf",
    )
    print(f"[saved] {model_path}")
    print(last_fold_eval["classification_report"])

    return {
        "ticker": ticker,
        "avg_auc_stacked": float(scores_df["auc"].mean()),
        "avg_f1_stacked": float(scores_df["f1"].mean()),
        "n_rows": len(feat_df),
        **bt_stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=None)
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else list(LTF_UNIVERSE.keys())
    results = []
    for ticker in tickers:
        if ticker not in LTF_UNIVERSE:
            print(f"[skip] {ticker} not in LTF_UNIVERSE (config.py)")
            continue
        try:
            results.append(train_one_ltf(ticker, LTF_UNIVERSE[ticker]))
        except Exception as e:
            print(f"[FAILED] {ticker}: {e}")
            traceback.print_exc()
            results.append({"ticker": ticker, "error": str(e)})

    summary_df = pd.DataFrame(results)
    summary_path = f"{DATA_DIR}/training_summary_ltf.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n{'='*60}\nLTF SUMMARY  ({summary_path})\n{'='*60}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()