"""
backtest.py — Standalone backtest for a model trained by train_local.py.

Three modes (--window):
    test  (default) — backtest on the held-out test_size window saved in the
                       model's metadata (same window train_local.py itself used)
    full             — backtest across the ENTIRE saved feature history.
                       WARNING: this includes data the model was trained on,
                       so results are optimistic / in-sample. Useful only as
                       a sanity check, never as evidence the strategy works.
    fresh            — re-downloads data newer than what the model was
                       trained on and backtests purely on that unseen stretch.
                       This is the most honest test of the three.

Outputs: printed stats, a trade log CSV, an equity curve CSV, and (if
matplotlib is available) a PNG chart comparing strategy vs buy-and-hold.

Usage:
    python backtest.py --ticker SPY
    python backtest.py --ticker SPY --window fresh
    python backtest.py --ticker GC=F --window full --threshold 0.6
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import pandas_ta_classic as ta
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


# ---------------------------------------------------------------------------
# Shared pipeline steps (self-contained, matches train_local.py exactly)
# ---------------------------------------------------------------------------

def fetch_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for '{ticker}'.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    return df.dropna()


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


def load_artifacts(ticker: str):
    safe_name = ticker.replace("=", "_")
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")
    feat_path = os.path.join(DATA_DIR, f"{safe_name}_features.parquet")

    for path, label in [(model_path, "model"), (meta_path, "metadata"), (feat_path, "features")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {label} file: {path}\nRun train_local.py --ticker {ticker} first.")

    model = joblib.load(model_path)
    with open(meta_path) as f:
        metadata = json.load(f)
    feat_df = pd.read_parquet(feat_path)
    return model, metadata, feat_df


# ---------------------------------------------------------------------------
# Backtest core
# ---------------------------------------------------------------------------

def run_backtest(bt_df: pd.DataFrame, model, feature_cols: list, threshold: float,
                  fee: float, slippage: float, init_cash: float):
    bt = bt_df.copy()
    bt["proba"] = model.predict_proba(bt[feature_cols])[:, 1]
    bt["position"] = (bt["proba"] > threshold).astype(int)
    bt["position_change"] = bt["position"].diff().fillna(bt["position"].iloc[0])

    trade_cost = fee + slippage
    bt["daily_return"] = bt["close"].pct_change().fillna(0)
    bt["strategy_return"] = bt["position"].shift(1).fillna(0) * bt["daily_return"]
    bt.loc[bt["position_change"] != 0, "strategy_return"] -= trade_cost

    bt["equity"] = init_cash * (1 + bt["strategy_return"]).cumprod()
    bt["buy_hold_equity"] = init_cash * (1 + bt["daily_return"]).cumprod()

    # Trade log: one row per entry/exit pair
    trades = []
    in_position = False
    entry_date = entry_price = None
    for date, row in bt.iterrows():
        if row["position"] == 1 and not in_position:
            in_position = True
            entry_date, entry_price = date, row["close"]
        elif row["position"] == 0 and in_position:
            in_position = False
            exit_price = row["close"]
            gross_return = exit_price / entry_price - 1
            trades.append({
                "entry_date": entry_date, "exit_date": date,
                "entry_price": entry_price, "exit_price": exit_price,
                "gross_return": gross_return,
                "net_return": gross_return - 2 * trade_cost,
                "hold_days": (date - entry_date).days,
            })
    if in_position:  # still holding at the end of the window
        last_row = bt.iloc[-1]
        gross_return = last_row["close"] / entry_price - 1
        trades.append({
            "entry_date": entry_date, "exit_date": bt.index[-1],
            "entry_price": entry_price, "exit_price": last_row["close"],
            "gross_return": gross_return, "net_return": gross_return - trade_cost,
            "hold_days": (bt.index[-1] - entry_date).days,
        })
    trades_df = pd.DataFrame(trades)

    # Summary stats
    total_return = bt["equity"].iloc[-1] / init_cash - 1
    bh_return = bt["buy_hold_equity"].iloc[-1] / init_cash - 1
    running_max = bt["equity"].cummax()
    max_drawdown = ((bt["equity"] - running_max) / running_max).min()
    daily_ret = bt["strategy_return"]
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0

    win_rate = (trades_df["net_return"] > 0).mean() if len(trades_df) else 0.0
    avg_win = trades_df.loc[trades_df["net_return"] > 0, "net_return"].mean() if (trades_df["net_return"] > 0).any() else 0.0
    avg_loss = trades_df.loc[trades_df["net_return"] <= 0, "net_return"].mean() if (trades_df["net_return"] <= 0).any() else 0.0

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
    print(f"  Sharpe (rough, ann.)  : {stats['sharpe']:.2f}")
    print(f"  Trades                : {stats['n_trades']}")
    print(f"  Win rate              : {stats['win_rate']:.2%}")
    print(f"  Avg win / avg loss    : {stats['avg_win']:+.2%} / {stats['avg_loss']:+.2%}")
    print(f"{'-' * 55}")
    if stats["excess_vs_buy_hold"] <= 0:
        print("  NOTE: strategy did not beat simply buying and holding over this")
        print("  window. That's a common, informative outcome — it means the")
        print("  model's edge (if any) isn't yet large enough to overcome the")
        print("  cost of trading in and out, at least in this period.")
    print(f"{'=' * 55}\n")


def get_fresh_window(ticker: str, metadata: dict, feat_df: pd.DataFrame) -> pd.DataFrame:
    """Download data newer than what the model was trained on, for a true
    out-of-sample backtest. Pulls extra lookback so indicators (EMA-50 etc.)
    have room to warm up before the actual new-data window starts."""
    last_trained_date = feat_df.index.max()
    print(f"Model's training data ends {last_trained_date.date()}. Fetching fresh data ...")

    raw = fetch_data(ticker, period="2y", interval=metadata["interval"])
    fresh_feat = add_features(raw)  # needs the lookback padding to compute EMA-50 etc. correctly
    fresh_labeled = add_labels(fresh_feat, horizon=metadata["horizon"])

    new_window = fresh_labeled[fresh_labeled.index > last_trained_date]
    if len(new_window) < 20:
        raise ValueError(
            f"Only {len(new_window)} genuinely new rows available since training ended "
            f"({last_trained_date.date()}). Not enough for a meaningful fresh backtest yet — "
            f"try --window test instead, or wait for more recent data to accumulate."
        )
    print(f"  {len(new_window)} new rows found since training cutoff.")
    return new_window


def maybe_plot(bt: pd.DataFrame, ticker: str, window_label: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed — skipping chart. `pip install matplotlib` to enable it.)")
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bt.index, bt["equity"], label="Strategy")
    ax.plot(bt.index, bt["buy_hold_equity"], label="Buy & Hold", linestyle="--")
    ax.set_title(f"{ticker} backtest ({window_label} window)")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(DATA_DIR, f"{ticker.replace('=', '_')}_backtest_{window_label}.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Equity curve chart saved to: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Backtest a model trained by train_local.py")
    parser.add_argument("--ticker", type=str, required=True)
    parser.add_argument("--window", choices=["test", "full", "fresh"], default="test",
                         help="test = saved held-out window, full = entire saved history "
                              "(in-sample, optimistic), fresh = re-downloaded unseen data")
    parser.add_argument("--threshold", type=float, default=None, help="Override decision threshold")
    parser.add_argument("--fee", type=float, default=0.001, help="Per-trade fee, as a fraction")
    parser.add_argument("--slippage", type=float, default=0.0005, help="Per-trade slippage, as a fraction")
    parser.add_argument("--init_cash", type=float, default=10000.0)
    args = parser.parse_args()

    model, metadata, feat_df = load_artifacts(args.ticker)
    labeled_df = add_labels(feat_df, horizon=metadata["horizon"])
    feature_cols = metadata["feature_cols"]
    threshold = args.threshold if args.threshold is not None else metadata["threshold"]

    if args.window == "test":
        bt_input = labeled_df.tail(metadata["test_size"])
    elif args.window == "full":
        bt_input = labeled_df
        print("WARNING: 'full' window includes data the model was trained on — "
              "results are in-sample and will look better than reality.")
    else:  # fresh
        bt_input = get_fresh_window(args.ticker, metadata, feat_df)

    bt, trades_df, stats = run_backtest(
        bt_input, model, feature_cols, threshold,
        fee=args.fee, slippage=args.slippage, init_cash=args.init_cash,
    )
    print_stats(args.ticker, args.window, stats, len(bt_input))

    safe_name = args.ticker.replace("=", "_")
    trades_path = os.path.join(DATA_DIR, f"{safe_name}_backtest_{args.window}_trades.csv")
    equity_path = os.path.join(DATA_DIR, f"{safe_name}_backtest_{args.window}_equity.csv")
    trades_df.to_csv(trades_path, index=False)
    bt[["close", "position", "proba", "equity", "buy_hold_equity"]].to_csv(equity_path)
    print(f"Trade log saved to:   {trades_path}")
    print(f"Equity curve saved to: {equity_path}")

    maybe_plot(bt, args.ticker, args.window)


if __name__ == "__main__":
    main()