"""
train_all.py — Project Ferl: trains one STACKED ensemble model per pair in
your UNIVERSE (config.py) using triple-barrier labels + purged walk-forward
CV, then generates evaluation charts for each pair plus a universe-wide
summary dashboard.

Usage:
    python train_all.py
    python train_all.py --tickers EURUSD=X BTC-USD
    python train_all.py --no-charts     # skip chart generation (faster)

Output per ticker:
    models/{TICKER}_lgbm_v1.pkl        <- StackedEnsembleModel
    models/{TICKER}_lgbm_v1.meta.json  <- features, importances, metrics, backtest
    data/{TICKER}_features.parquet
    data/{TICKER}_fold_scores.csv
    reports/{TICKER}/*.png             <- ROC, PR curve, confusion matrix,
                                           feature importance, equity curve,
                                           per-fold metrics
Also:
    data/training_summary.csv
    reports/summary_dashboard.png      <- cross-pair comparison
"""

import argparse
import traceback

import pandas as pd

from config import (
    UNIVERSE, HORIZON_BARS, SIGNAL_THRESHOLD, MODEL_DIR, DATA_DIR, REPORTS_DIR,
    PT_MULT, SL_MULT, VOL_SPAN, FEATURE_TOP_K,
)
from features import fetch_data, add_features
from labeling import triple_barrier_labels
from modeling import train_walk_forward, backtest, save_artifacts
from visualize import plot_all_for_ticker, plot_universe_summary


def train_one(ticker: str, period: str, interval: str, make_charts: bool) -> dict:
    print(f"\n{'='*60}\n{ticker}  ({period}, {interval})\n{'='*60}")

    df = fetch_data(ticker, period=period, interval=interval)
    feat_df = add_features(df)
    labeled_df = triple_barrier_labels(
        feat_df, horizon=HORIZON_BARS, pt_mult=PT_MULT, sl_mult=SL_MULT, vol_span=VOL_SPAN
    )

    test_size = 500 if interval == "1h" else 60
    stacked_models, scores_df, feature_cols, n_splits, importances, last_fold_eval = \
        train_walk_forward(labeled_df, n_splits=5, test_size=test_size, feature_top_k=FEATURE_TOP_K)

    test_size_actual = scores_df.iloc[-1]["n_test"]
    test_df = labeled_df.iloc[-int(test_size_actual):]
    final_model = stacked_models[-1]

    market_type = "crypto" if ticker.upper().endswith("-USD") else "fx"
    bt_df, bt_stats = backtest(
        test_df, final_model, feature_cols, threshold=SIGNAL_THRESHOLD,
        interval=interval, market_type=market_type,
    )

    model_path, meta_path = save_artifacts(
        ticker, final_model, feat_df, scores_df, feature_cols=feature_cols,
        importances=importances, horizon=HORIZON_BARS, period=period, interval=interval,
        n_splits=n_splits, threshold=SIGNAL_THRESHOLD, backtest_stats=bt_stats,
        model_dir=MODEL_DIR, data_dir=DATA_DIR,
        labeling_params={"pt_mult": PT_MULT, "sl_mult": SL_MULT, "vol_span": VOL_SPAN},
        classification_report=last_fold_eval["classification_report"],
        labeled_data_end=labeled_df.index.max(),
    )
    print(f"[saved] {model_path}")
    print(last_fold_eval["classification_report"])

    if make_charts:
        plot_all_for_ticker(
            ticker, y_test=last_fold_eval["y_test"], proba_dict=last_fold_eval["proba_dict"],
            cm=last_fold_eval["confusion_matrix"], importances=importances,
            bt_df=bt_df, scores_df=scores_df, reports_dir=REPORTS_DIR,
        )

    return {
        "ticker": ticker,
        "avg_auc_stacked": float(scores_df["auc"].mean()),
        "avg_f1_stacked": float(scores_df["f1"].mean()),
        "avg_precision_stacked": float(scores_df["precision"].mean()),
        "avg_recall_stacked": float(scores_df["recall"].mean()),
        "avg_brier_stacked": float(scores_df["brier"].mean()),
        "avg_log_loss_stacked": float(scores_df["log_loss"].mean()),
        "n_rows": len(feat_df),
        **bt_stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else list(UNIVERSE.keys())
    results = []

    for ticker in tickers:
        if ticker not in UNIVERSE:
            print(f"[skip] {ticker} not in UNIVERSE (config.py) — skipping")
            continue
        settings = UNIVERSE[ticker]
        try:
            result = train_one(ticker, settings["period"], settings["interval"], not args.no_charts)
            results.append(result)
        except Exception as e:
            print(f"[FAILED] {ticker}: {e}")
            traceback.print_exc()
            results.append({"ticker": ticker, "error": str(e)})

    summary_df = pd.DataFrame(results)
    summary_path = f"{DATA_DIR}/training_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"\n{'='*60}\nSUMMARY  ({summary_path})\n{'='*60}")
    print(summary_df.to_string(index=False))

    if not args.no_charts and "error" not in summary_df.columns or (
        "error" in summary_df.columns and summary_df["error"].isna().any()
    ):
        try:
            plot_universe_summary(summary_df, f"{REPORTS_DIR}/summary_dashboard.png")
        except Exception as e:
            print(f"[charts] universe summary skipped: {e}")


if __name__ == "__main__":
    main()