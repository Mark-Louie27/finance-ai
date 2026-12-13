"""Train FERL models from already-collected OHLCV data in the local store.

This deliberately uses market-price features only. Macro/news observations
remain stored separately until point-in-time release/publication alignment is
implemented and tested.
"""

from __future__ import annotations

import argparse
import os
import traceback

import pandas as pd

from config import (
    DATA_DIR, FEATURE_TOP_K, HORIZON_BARS, MODEL_DIR, PT_MULT,
    REPORTS_DIR, SIGNAL_THRESHOLD, SL_MULT, VOL_SPAN,
)
from ferl_data.storage import FERLDataStore
from features import add_features
from labeling import triple_barrier_labels
from modeling import backtest, save_artifacts, train_walk_forward


def train_one(
    store: FERLDataStore, ticker: str, interval: str, source: str,
    horizon: int, n_splits: int, test_size: int, feature_top_k: int,
    threshold: float, make_charts: bool,
) -> dict:
    print(f"\n{'=' * 68}\nTraining {ticker} | {interval} | source={source}\n{'=' * 68}")
    raw = store.load_market_bars(ticker, interval, source)
    if raw.empty:
        raise ValueError(f"No stored market bars for {ticker}/{interval}/{source}. Collect data first.")
    if len(raw) < max(250, test_size * 2):
        raise ValueError(
            f"Only {len(raw)} candles available. Collect more history or reduce --test-size; "
            "do not train on a tiny sample just to force a model."
        )

    # Existing FERL session features use Asia/Manila wall-clock time.
    # Source timestamps remain UTC in storage; conversion happens only for feature construction.
    raw.index = raw.index.tz_convert("Asia/Manila")
    feature_frame = add_features(raw)
    labeled = triple_barrier_labels(
        feature_frame, horizon=horizon, pt_mult=PT_MULT,
        sl_mult=SL_MULT, vol_span=VOL_SPAN,
    )
    if labeled["target"].nunique() < 2:
        raise ValueError("Training labels contain only one class; more varied history is required.")

    models, scores, feature_cols, actual_splits, importances, last_eval = train_walk_forward(
        labeled, n_splits=n_splits, test_size=test_size, feature_top_k=feature_top_k
    )
    last_test_size = int(scores.iloc[-1]["n_test"])
    test_frame = labeled.iloc[-last_test_size:]
    final_model = models[-1]

    upper_ticker = ticker.upper()
    if upper_ticker.endswith("-USD"):
        market_type = "crypto"
    elif upper_ticker in {"SPY", "QQQ", "DIA", "IWM"}:
        market_type = "equity"
    elif upper_ticker.endswith("=F"):
        market_type = "commodity"
    else:
        market_type = "fx"

    backtest_frame, backtest_stats = backtest(
        test_frame, final_model, feature_cols, threshold=threshold,
        interval=interval, market_type=market_type,
    )
    model_path, metadata_path = save_artifacts(
        ticker, final_model, feature_frame, scores,
        feature_cols=feature_cols, importances=importances,
        horizon=horizon, period="stored-dataset", interval=interval,
        n_splits=actual_splits, threshold=threshold,
        backtest_stats=backtest_stats, model_dir=MODEL_DIR, data_dir=DATA_DIR,
        labeling_params={"pt_mult": PT_MULT, "sl_mult": SL_MULT, "vol_span": VOL_SPAN},
        classification_report=last_eval["classification_report"],
        labeled_data_end=labeled.index.max(),
        file_tag="" if interval == "1h" else f"_{interval.replace(' ', '')}",
        market_type=market_type,
    )

    if make_charts:
        from visualize import plot_all_for_ticker
        safe_ticker = ticker.replace("=", "_") + f"_{interval.replace(' ', '')}"
        plot_all_for_ticker(
            safe_ticker, y_test=last_eval["y_test"],
            proba_dict=last_eval["proba_dict"],
            cm=last_eval["confusion_matrix"], importances=importances,
            bt_df=backtest_frame, scores_df=scores, reports_dir=REPORTS_DIR,
        )

    return {
        "ticker": ticker, "interval": interval, "source": source,
        "market_type": market_type, "n_market_bars": len(raw),
        "n_feature_rows": len(feature_frame), "n_labeled_rows": len(labeled),
        "avg_auc": float(scores["auc"].mean()),
        "avg_f1": float(scores["f1"].mean()),
        "avg_brier": float(scores["brier"].mean()),
        "avg_log_loss": float(scores["log_loss"].mean()),
        **backtest_stats, "model_path": model_path, "metadata_path": metadata_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/ferl_market.sqlite3")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--source", default="yahoo_finance")
    parser.add_argument("--horizon", type=int, default=HORIZON_BARS)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--feature-top-k", type=int, default=FEATURE_TOP_K)
    parser.add_argument("--threshold", type=float, default=SIGNAL_THRESHOLD)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    if args.horizon < 1 or args.n_splits < 2 or args.test_size < 20:
        parser.error("--horizon must be positive, --n-splits >= 2, and --test-size >= 20")
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")

    store = FERLDataStore(args.db)
    try:
        result = train_one(
            store, args.ticker, args.interval, args.source, args.horizon,
            args.n_splits, args.test_size, args.feature_top_k,
            args.threshold, not args.no_charts,
        )
    except Exception:
        traceback.print_exc()
        return 1

    os.makedirs(DATA_DIR, exist_ok=True)
    summary_path = os.path.join(DATA_DIR, "training_from_store_summary.csv")
    pd.DataFrame([result]).to_csv(summary_path, index=False)
    print("\nTraining summary:")
    print(pd.DataFrame([result]).to_string(index=False))
    print(f"\n[saved] {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
