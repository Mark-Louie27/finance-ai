"""
backtests.py — Standalone backtest for a model trained by train_all.py
(Project Ferl: stacked ensemble + triple-barrier labels + purged
walk-forward CV).

This version is wired directly to your real pipeline instead of
re-implementing a stale copy of it:
    - feature engineering comes from features.py (add_features), so a
      backtest here uses EXACTLY the same columns (incl. PH session /
      SMC-proxy features) the model was trained on
    - the model is unpickled via modeling.StackedEnsembleModel, so
      .predict_proba() calls the real base-model + meta-model stack
    - "test" window is aligned using meta.json's "labeled_data_end" (the
      real end of labeled_df, which is SHORTER than the saved feat_df.parquet
      -- triple_barrier_labels() drops the last ~horizon rows for lack of
      forward data). Older models trained before this field existed fall
      back to tailing feat_df directly, with a warning that the window may
      be shifted by up to ~horizon bars vs. what training actually tested on.

Three modes (--window):
    test  (default) — backtest on the same held-out window train_all.py
                       itself used for its logged backtest stats. Good for
                       reproducing/verifying meta.json's numbers.
    full             — backtest across the ENTIRE saved feature history.
                       WARNING: this includes data the model was trained on,
                       so results are optimistic / in-sample. Sanity check
                       only, never evidence the strategy works.
    fresh            — re-downloads data newer than the model's saved
                       feature history and backtests purely on that unseen
                       stretch. The most honest test of the three.

Position logic matches modeling.py's own backtest() (long-only,
proba > threshold), so numbers here are directly comparable to the
"backtest" block already logged in meta.json for --window test.

Outputs: printed stats, a trade log CSV, an equity curve CSV, and (if
matplotlib is available) a PNG chart comparing strategy vs buy-and-hold.

Usage:
    python backtest.py --ticker EURUSD=X
    python backtest.py --ticker BTC-USD --window fresh
    python backtest.py --ticker XAUUSD=X --window full --threshold 0.6
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from config import MODEL_DIR, DATA_DIR
from features import fetch_data, add_features
from metrics import annualization_periods
import modeling  # noqa: F401 -- required so joblib can unpickle StackedEnsembleModel


class NoFreshDataError(Exception):
    """Raised when there's no new data since training -- e.g. weekend for
    forex pairs, or you just retrained minutes ago. Not a bug; expected and
    routine, so backtest_all.py treats it as a skip, not a failure."""
    pass


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------

def load_artifacts(ticker: str, file_tag: str = ""):
    """file_tag="" loads the standard 1h model; file_tag="_ltf" loads the
    lower-timeframe model saved by train_ltf.py for the same ticker."""
    safe_name = ticker.replace("=", "_") + file_tag
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")
    feat_path = os.path.join(DATA_DIR, f"{safe_name}_features.parquet")
    scores_path = os.path.join(DATA_DIR, f"{safe_name}_fold_scores.csv")

    for path, label in [
        (model_path, "model"), (meta_path, "metadata"),
        (feat_path, "features"), (scores_path, "fold scores"),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {label} file: {path}\n"
                f"Run `python train_all.py --tickers {ticker}` first."
            )

    model = joblib.load(model_path)
    with open(meta_path) as f:
        metadata = json.load(f)
    feat_df = pd.read_parquet(feat_path)  # unlabeled engineered features, full history
    scores_df = pd.read_csv(scores_path)

    missing = [c for c in metadata["feature_cols"] if c not in feat_df.columns]
    if missing:
        raise ValueError(
            f"Saved features.parquet for {ticker} is missing columns the model "
            f"expects: {missing}. features.py has likely changed since this model "
            f"was trained -- retrain with train_all.py before backtesting."
        )

    return model, metadata, feat_df, scores_df


def get_test_window(feat_df: pd.DataFrame, scores_df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Reproduces the exact held-out window train_all.py used for its own
    logged backtest: the tail slice sized by the LAST fold's n_test.

    IMPORTANT: feat_df is the full unlabeled feature history, but
    triple_barrier_labels() drops the last ~horizon rows of that when
    building labeled_df (not enough forward data to resolve a label yet).
    So we must trim feat_df to where labeled_df actually ended BEFORE
    tailing it -- otherwise this grabs a window shifted later than the one
    training actually evaluated on.
    """
    if "n_test" not in scores_df.columns or scores_df.empty:
        raise ValueError("fold_scores.csv has no usable 'n_test' column -- "
                          "was this file generated by train_all.py?")
    test_size = int(scores_df.iloc[-1]["n_test"])

    labeled_data_end = metadata.get("labeled_data_end")
    if labeled_data_end:
        cutoff = pd.Timestamp(labeled_data_end)
        trimmed = feat_df[feat_df.index <= cutoff]
    else:
        print("  WARNING: this model was trained before 'labeled_data_end' was "
              "tracked in meta.json -- falling back to tailing feat_df directly. "
              "This window may be shifted by up to ~horizon bars vs. what "
              "training actually tested on. Retrain with train_all.py to fix.")
        trimmed = feat_df

    if test_size <= 0 or test_size > len(trimmed):
        raise ValueError(f"Computed test_size={test_size} is invalid for "
                          f"{len(trimmed)} rows available up to the labeled-data cutoff.")
    return trimmed.tail(test_size)


def get_fresh_window(ticker: str, metadata: dict, feat_df: pd.DataFrame) -> pd.DataFrame:
    """Download data newer than what the model was trained on, re-run the
    real add_features() pipeline, and return only genuinely new rows."""
    last_trained_date = feat_df.index.max()
    print(f"Model's saved feature history ends {last_trained_date}. Fetching fresh data ...")

    raw = fetch_data(ticker, period=metadata["period"], interval=metadata["interval"])
    fresh_feat = add_features(raw)

    new_window = fresh_feat[fresh_feat.index > last_trained_date]
    if len(new_window) < 20:
        raise NoFreshDataError(
            f"Only {len(new_window)} genuinely new rows available since training ended "
            f"({last_trained_date}). For forex pairs this is normal on weekends -- "
            f"markets are closed, so no new bars exist yet. Try --window test instead, "
            f"or re-run --window fresh once the market reopens. For crypto pairs (24/7 "
            f"trading), seeing this instead means something else is off -- worth checking."
        )
    print(f"  {len(new_window)} new rows found since training cutoff.")

    missing = [c for c in metadata["feature_cols"] if c not in new_window.columns]
    if missing:
        raise ValueError(
            f"Freshly computed features are missing columns the model expects: {missing}. "
            f"features.py may have changed since training -- retrain before backtesting."
        )
    return new_window


# ---------------------------------------------------------------------------
# Backtest core (long-only, proba > threshold -- matches modeling.backtest())
# ---------------------------------------------------------------------------

def run_backtest(bt_df: pd.DataFrame, model, feature_cols: list, threshold: float,
                  fee: float, slippage: float, init_cash: float, exit_buffer: float = 0.05):
    """Backtest close-generated signals with next-bar-open execution.

    A probability computed from bar i's completed features cannot fill at
    that same close. Desired positions are therefore shifted one row and
    executed at bar i+1's open. Returns are measured open-to-open and
    transaction costs are charged when the executed position changes.
    Any position still open at the end is marked at the final open; a signal
    from the final close is intentionally not executed in this window.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if not 0 <= exit_buffer < threshold:
        raise ValueError("exit_buffer must be non-negative and smaller than threshold")
    if not np.isfinite(fee) or not np.isfinite(slippage) or fee < 0 or slippage < 0 or fee + slippage >= 1:
        raise ValueError("fee and slippage must be finite, non-negative and sum to less than 1")
    if not np.isfinite(init_cash) or init_cash <= 0:
        raise ValueError("init_cash must be finite and positive")

    required = {"open", "close", *feature_cols}
    missing = sorted(required.difference(bt_df.columns))
    if missing:
        raise ValueError(f"Backtest dataframe is missing required columns: {missing}")
    bt = bt_df.copy()
    if bt.empty:
        raise ValueError("Cannot backtest an empty dataframe")
    if not bt.index.is_monotonic_increasing or bt.index.has_duplicates:
        raise ValueError("Backtest dataframe index must be sorted and unique")
    prices = bt[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Backtest open and close prices must be finite and positive")

    probabilities = np.asarray(model.predict_proba(bt[feature_cols])[:, 1], dtype=float)
    if len(probabilities) != len(bt) or not np.isfinite(probabilities).all():
        raise ValueError("Model probabilities must be finite and match the backtest rows")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model probabilities must be between 0 and 1")

    bt["proba"] = probabilities
    exit_thresh = threshold - exit_buffer
    desired_positions = np.zeros(len(bt), dtype=int)
    current = 0
    for i, probability in enumerate(probabilities):
        if current == 0 and probability >= threshold:
            current = 1
        elif current == 1 and probability < exit_thresh:
            current = 0
        desired_positions[i] = current

    bt["signal_position"] = desired_positions
    # A signal formed after bar i closes is first tradable at bar i+1 open.
    bt["position"] = bt["signal_position"].shift(1).fillna(0).astype(int)
    bt["position_change"] = bt["position"].diff().fillna(bt["position"].iloc[0])
    bt["open_return"] = bt["open"].pct_change().fillna(0.0)

    trade_cost = fee + slippage
    turnover = bt["position_change"].abs()
    # Position active at open[i-1] earns the open[i-1] -> open[i] move.
    # This includes the exit-bar gap but excludes the pre-entry gap.
    held_return = bt["position"].shift(1).fillna(0) * bt["open_return"]
    bt["strategy_return"] = (1 + held_return) * (1 - trade_cost) ** turnover - 1
    bt["equity"] = init_cash * (1 + bt["strategy_return"]).cumprod()
    bt["buy_hold_equity"] = init_cash * (1 + bt["open_return"]).cumprod()

    trades = []
    in_position = False
    entry_date = entry_price = None
    for date, row in bt.iterrows():
        if row["position"] == 1 and not in_position:
            in_position = True
            entry_date, entry_price = date, float(row["open"])
        elif row["position"] == 0 and in_position:
            exit_price = float(row["open"])
            gross_return = exit_price / entry_price - 1
            trades.append({
                "entry_date": entry_date, "exit_date": date,
                "entry_price": entry_price, "exit_price": exit_price,
                "gross_return": gross_return,
                "net_return": (1 + gross_return) * (1 - trade_cost) ** 2 - 1,
                "status": "closed",
                "hold_bars": bt.index.get_loc(date) - bt.index.get_loc(entry_date),
            })
            in_position = False
    if in_position:
        last_row = bt.iloc[-1]
        mark_price = float(last_row["open"])
        gross_return = mark_price / entry_price - 1
        trades.append({
            "entry_date": entry_date, "exit_date": None,
            "entry_price": entry_price, "mark_price": mark_price,
            "gross_return": gross_return,
            "net_return": (1 + gross_return) * (1 - trade_cost) - 1,
            "status": "open_mark_to_market",
            "hold_bars": len(bt) - 1 - bt.index.get_loc(entry_date),
        })
    trades_df = pd.DataFrame(trades)

    total_return = bt["equity"].iloc[-1] / init_cash - 1
    bh_return = bt["buy_hold_equity"].iloc[-1] / init_cash - 1
    running_max = bt["equity"].cummax()
    max_drawdown = ((bt["equity"] - running_max) / running_max).min()
    strategy_returns = bt["strategy_return"]
    periods_per_year = annualization_periods(
        bt.attrs.get("interval", "1h"),
        bt.attrs.get("market_type", "fx"),
    )
    volatility = strategy_returns.std()
    sharpe = (
        strategy_returns.mean() / volatility * np.sqrt(periods_per_year)
        if pd.notna(volatility) and volatility > 0 else 0.0
    )

    win_rate = (trades_df["net_return"] > 0).mean() if len(trades_df) else 0.0
    avg_win = trades_df.loc[trades_df["net_return"] > 0, "net_return"].mean() if len(trades_df) and (trades_df["net_return"] > 0).any() else 0.0
    avg_loss = trades_df.loc[trades_df["net_return"] <= 0, "net_return"].mean() if len(trades_df) and (trades_df["net_return"] <= 0).any() else 0.0

    stats = {
        "total_return": total_return,
        "buy_hold_return": bh_return,
        "excess_vs_buy_hold": total_return - bh_return,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "n_trades": len(trades_df),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
    }
    return bt, trades_df, stats

def print_stats(ticker: str, window_label: str, stats: dict, n_rows: int):
    print(f"\n{'=' * 55}")
    print(f"Backtest: {ticker}  (window={window_label}, n_rows={n_rows})")
    print(f"{'=' * 55}")
    print(f"  Strategy total return : {stats['total_return']:.2%}")
    print(f"  Buy & hold return     : {stats['buy_hold_return']:.2%}")
    print(f"  Excess vs buy & hold  : {stats['excess_vs_buy_hold']:+.2%}")
    print(f"  Max drawdown          : {stats['max_drawdown']:.2%}")
    print(f"  Sharpe (rough, ann.)  : {stats['sharpe']:.2f}"
          + ("  [low sample -- treat as noisy]" if stats["n_trades"] < 10 else ""))
    print(f"  Trades                : {stats['n_trades']}")
    print(f"  Win rate              : {stats['win_rate']:.2%}")
    print(f"  Avg win / avg loss    : {stats['avg_win']:+.2%} / {stats['avg_loss']:+.2%}")
    print(f"{'-' * 55}")
    if stats["excess_vs_buy_hold"] <= 0:
        print("  NOTE: strategy did not beat simply buying and holding over this")
        print("  window. That's a common, informative outcome -- it means the")
        print("  model's edge (if any) isn't yet large enough to overcome the")
        print("  cost of trading in and out, at least in this period.")
    print(f"{'=' * 55}\n")


def maybe_plot(bt: pd.DataFrame, ticker: str, window_label: str, data_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed -- skipping chart. `pip install matplotlib` to enable it.)")
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bt.index, bt["equity"], label="Strategy")
    ax.plot(bt.index, bt["buy_hold_equity"], label="Buy & Hold", linestyle="--")
    ax.set_title(f"{ticker} backtest ({window_label} window)")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    fig.tight_layout()

    safe_name = ticker.replace("=", "_")
    out_path = os.path.join(data_dir, f"{safe_name}_backtest_{window_label}.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Equity curve chart saved to: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Backtest a model trained by train_all.py")
    parser.add_argument("--ticker", type=str, required=True)
    parser.add_argument("--window", choices=["test", "full", "fresh"], default="test")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--fee", type=float, default=0.001)
    parser.add_argument("--slippage", type=float, default=0.0005)
    parser.add_argument("--init_cash", type=float, default=10000.0)
    parser.add_argument("--exit_buffer", type=float, default=0.05,
                         help="Hysteresis band: exit only when proba drops below "
                              "(threshold - exit_buffer), not the instant it dips under threshold")
    args = parser.parse_args()

    model, metadata, feat_df, scores_df = load_artifacts(args.ticker)
    feature_cols = metadata["feature_cols"]
    threshold = args.threshold if args.threshold is not None else metadata["threshold"]

    if args.window == "test":
        bt_input = get_test_window(feat_df, scores_df, metadata)
    elif args.window == "full":
        bt_input = feat_df
        print("WARNING: 'full' window includes data the model was trained on -- "
              "results are in-sample and will look better than reality.")
    else:
        bt_input = get_fresh_window(args.ticker, metadata, feat_df)

    bt_input.attrs["interval"] = metadata["interval"]
    bt_input.attrs["market_type"] = metadata.get(
        "market_type", "crypto" if args.ticker.upper().endswith("-USD") else "fx"
    )

    bt, trades_df, stats = run_backtest(
        bt_input, model, feature_cols, threshold,
        fee=args.fee, slippage=args.slippage, init_cash=args.init_cash,
        exit_buffer=args.exit_buffer,
    )
    print_stats(args.ticker, args.window, stats, len(bt_input))

    print(f"[compare] meta.json's own logged backtest (from training's held-out fold):")
    trained_bt = metadata.get("backtest", {})
    for k in ("total_return", "n_trades", "max_drawdown", "sharpe"):
        if k in trained_bt:
            v = trained_bt[k]
            print(f"    {k:<15}: {v:.4f}" if isinstance(v, float) else f"    {k:<15}: {v}")
    if args.window != "test":
        print("    (not directly comparable -- different window than 'test')")
    print()

    safe_name = args.ticker.replace("=", "_")
    trades_path = os.path.join(DATA_DIR, f"{safe_name}_backtest_{args.window}_trades.csv")
    equity_path = os.path.join(DATA_DIR, f"{safe_name}_backtest_{args.window}_equity.csv")
    trades_df.to_csv(trades_path, index=False)
    bt[["close", "position", "proba", "equity", "buy_hold_equity"]].to_csv(equity_path)
    print(f"Trade log saved to:    {trades_path}")
    print(f"Equity curve saved to: {equity_path}")

    maybe_plot(bt, args.ticker, args.window, DATA_DIR)


if __name__ == "__main__":
    main()