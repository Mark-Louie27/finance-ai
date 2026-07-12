"""
backtest_all.py — runs backtest.py's logic across every ticker in
config.UNIVERSE (or a subset via --tickers), and writes one summary CSV +
optional summary chart, mirroring how train_all.py aggregates train_one().

Skips tickers that haven't been trained yet (no artifacts on disk) with a
clear message rather than crashing the whole run.

Usage:
    python backtest_all.py
    python backtest_all.py --window fresh
    python backtest_all.py --tickers EURUSD=X BTC-USD --window test
    python backtest_all.py --no-charts
"""

import argparse
import os
import traceback

import pandas as pd

from config import UNIVERSE, DATA_DIR
from backtests import (
    load_artifacts, get_test_window, get_fresh_window,
    run_backtest, print_stats, maybe_plot, NoFreshDataError,
)


def backtest_one(ticker: str, window: str, threshold_override, fee: float,
                  slippage: float, init_cash: float, make_chart: bool) -> dict:
    print(f"\n{'#'*60}\n{ticker}  (window={window})\n{'#'*60}")

    model, metadata, feat_df, scores_df = load_artifacts(ticker)
    feature_cols = metadata["feature_cols"]
    threshold = threshold_override if threshold_override is not None else metadata["threshold"]

    if window == "test":
        bt_input = get_test_window(feat_df, scores_df, metadata)
    elif window == "full":
        bt_input = feat_df
    else:
        bt_input = get_fresh_window(ticker, metadata, feat_df)

    bt_input.attrs["interval"] = metadata["interval"]

    bt, trades_df, stats = run_backtest(
        bt_input, model, feature_cols, threshold,
        fee=fee, slippage=slippage, init_cash=init_cash,
    )
    print_stats(ticker, window, stats, len(bt_input))

    safe_name = ticker.replace("=", "_")
    trades_path = os.path.join(DATA_DIR, f"{safe_name}_backtest_{window}_trades.csv")
    equity_path = os.path.join(DATA_DIR, f"{safe_name}_backtest_{window}_equity.csv")
    trades_df.to_csv(trades_path, index=False)
    bt[["close", "position", "proba", "equity", "buy_hold_equity"]].to_csv(equity_path)

    if make_chart:
        maybe_plot(bt, ticker, window, DATA_DIR)

    return {
        "ticker": ticker,
        "window": window,
        "n_rows": len(bt_input),
        "avg_fold_auc": metadata.get("avg_fold_auc"),
        "avg_fold_f1": metadata.get("avg_fold_f1"),
        **stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Backtest every trained ticker in config.UNIVERSE")
    parser.add_argument("--tickers", nargs="*", default=None,
                         help="Subset of UNIVERSE to backtest. Default: all.")
    parser.add_argument("--window", choices=["test", "full", "fresh"], default="test")
    parser.add_argument("--threshold", type=float, default=None,
                         help="Override decision threshold for every ticker "
                              "(default: use each ticker's own saved threshold)")
    parser.add_argument("--fee", type=float, default=0.001)
    parser.add_argument("--slippage", type=float, default=0.0005)
    parser.add_argument("--init_cash", type=float, default=10000.0)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else list(UNIVERSE.keys())
    results = []

    for ticker in tickers:
        if ticker not in UNIVERSE:
            print(f"[skip] {ticker} not in UNIVERSE (config.py) -- skipping")
            continue
        try:
            result = backtest_one(
                ticker, args.window, args.threshold, args.fee,
                args.slippage, args.init_cash, not args.no_charts,
            )
            results.append(result)
        except NoFreshDataError as e:
            print(f"[skip] {ticker}: no fresh data yet (likely market closed) -- {e}")
            results.append({"ticker": ticker, "window": args.window, "error": "no fresh data yet"})
        except FileNotFoundError as e:
            print(f"[skip] {ticker}: not trained yet -- {e}")
            results.append({"ticker": ticker, "window": args.window, "error": "not trained"})
        except Exception as e:
            print(f"[FAILED] {ticker}: {e}")
            traceback.print_exc()
            results.append({"ticker": ticker, "window": args.window, "error": str(e)})

    summary_df = pd.DataFrame(results)
    summary_path = os.path.join(DATA_DIR, f"backtest_summary_{args.window}.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\n{'='*60}\nUNIVERSE BACKTEST SUMMARY  ({summary_path})\n{'='*60}")
    display_cols = [c for c in [
        "ticker", "n_rows", "total_return", "buy_hold_return", "excess_vs_buy_hold",
        "max_drawdown", "sharpe", "n_trades", "win_rate", "avg_fold_auc", "error",
    ] if c in summary_df.columns]
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(summary_df[display_cols].to_string(index=False))

    if "excess_vs_buy_hold" in summary_df.columns:
        beat = (summary_df["excess_vs_buy_hold"] > 0).sum()
        total = summary_df["excess_vs_buy_hold"].notna().sum()
        print(f"\n{beat}/{total} pairs beat buy-and-hold over this window.")


if __name__ == "__main__":
    main()