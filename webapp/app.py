"""
webapp/app.py — Project Ferl dashboard backend.

Serves two things:
    /api/tickers            -> list of pairs in your UNIVERSE
    /api/backtest/<ticker>  -> OHLC candles + entry/exit trade markers from
                                your saved test-window backtest (reuses
                                backtests.load_artifacts/get_test_window/
                                run_backtest directly -- no re-implementation)
    /api/live/<ticker>      -> recent OHLC candles + current paper position
                                (entry/stop/target) from paper_trading/portfolio.json

Run from the project root (one level up from webapp/):
    python webapp/app.py

Then open http://127.0.0.1:5000 in a browser.
"""

import os
import sys

# Allow running as `python webapp/app.py` from the project root by adding
# the project root to sys.path (so `import config`, `import features`, etc.
# resolve the same way they do for train_all.py / paper_trade.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, render_template, request

import pandas as pd

from config import UNIVERSE, LTF_UNIVERSE, ACCOUNT_EQUITY
from features import fetch_data
from backtests import load_artifacts, get_test_window, run_backtest
from portfolio import load_state

STATE_PATH = "paper_trading/portfolio.json"

app = Flask(__name__)


def universe_for(tf: str) -> dict:
    return LTF_UNIVERSE if tf == "ltf" else UNIVERSE


def file_tag_for(tf: str) -> str:
    return "_ltf" if tf == "ltf" else ""


def to_jsonable(value):
    """Coerce numpy/pandas scalars to plain Python types for jsonify."""
    if hasattr(value, "item"):
        return value.item()
    return value


def candles_from_df(df: pd.DataFrame) -> list:
    out = []
    for ts, row in df.iterrows():
        out.append({
            "time": int(pd.Timestamp(ts).timestamp()),
            "open": float(row["open"]), "high": float(row["high"]),
            "low": float(row["low"]), "close": float(row["close"]),
        })
    return out


@app.route("/")
def index():
    return render_template("index.html", tickers=list(UNIVERSE.keys()))


@app.route("/api/tickers")
def api_tickers():
    tf = request.args.get("tf", "1h")
    return jsonify(list(universe_for(tf).keys()))


@app.route("/api/backtest/<ticker>")
def api_backtest(ticker):
    tf = request.args.get("tf", "1h")
    universe = universe_for(tf)
    if ticker not in universe:
        return jsonify({"error": f"{ticker} not in {'LTF_UNIVERSE' if tf == 'ltf' else 'UNIVERSE'}"}), 404
    try:
        model, metadata, feat_df, scores_df = load_artifacts(ticker, file_tag=file_tag_for(tf))
    except FileNotFoundError:
        train_cmd = "train_ltf.py" if tf == "ltf" else "train_all.py"
        return jsonify({"error": f"{ticker} ({tf}) hasn't been trained yet -- "
                                  f"run `python {train_cmd} --tickers {ticker}`"}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    feature_cols = metadata["feature_cols"]
    threshold = metadata["threshold"]

    try:
        bt_input = get_test_window(feat_df, scores_df, metadata)
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    bt_input.attrs["interval"] = metadata["interval"]
    bt, trades_df, stats = run_backtest(
        bt_input, model, feature_cols, threshold, fee=0.001, slippage=0.0005, init_cash=10000.0
    )

    markers = []
    for _, t in trades_df.iterrows():
        entry_time = int(pd.Timestamp(t["entry_date"]).timestamp())
        exit_time = int(pd.Timestamp(t["exit_date"]).timestamp())
        won = t["net_return"] > 0
        markers.append({
            "time": entry_time, "position": "belowBar", "color": "#C9A227",
            "shape": "arrowUp", "text": "IN",
        })
        markers.append({
            "time": exit_time, "position": "aboveBar",
            "color": "#2FBF71" if won else "#E5484D", "shape": "arrowDown",
            "text": f"{t['net_return']:+.1%}",
        })
    markers.sort(key=lambda m: m["time"])

    return jsonify({
        "ticker": ticker,
        "timeframe": tf,
        "candles": candles_from_df(bt),
        "markers": markers,
        "stats": {k: to_jsonable(v) for k, v in stats.items()},
        "avg_fold_auc": metadata.get("avg_fold_auc"),
        "avg_fold_f1": metadata.get("avg_fold_f1"),
        "n_trades_total": len(trades_df),
    })


@app.route("/api/live/<ticker>")
def api_live(ticker):
    tf = request.args.get("tf", "1h")
    universe = universe_for(tf)
    if ticker not in universe:
        return jsonify({"error": f"{ticker} not in {'LTF_UNIVERSE' if tf == 'ltf' else 'UNIVERSE'}"}), 404
    settings = universe[ticker]

    try:
        lookback = "5d" if settings["interval"] not in ("1d",) and tf == "ltf" else (
            "14d" if settings["interval"] != "1d" else "6mo"
        )
        df = fetch_data(ticker, period=lookback, interval=settings["interval"])
    except Exception as e:
        return jsonify({"error": f"couldn't fetch live data: {e}"}), 502

    if tf == "ltf":
        # paper_trade.py only trades the 1h UNIVERSE right now -- LTF has no
        # live positions to show yet. Candles still render; position is just None.
        position, closed_trades, account_cash = None, [], None
    else:
        state = load_state(STATE_PATH, ACCOUNT_EQUITY)
        position = state["positions"].get(ticker)
        closed_trades = [t for t in state["closed_trades"] if t["ticker"] == ticker][-10:]
        account_cash = state.get("cash")

    return jsonify({
        "ticker": ticker,
        "timeframe": tf,
        "candles": candles_from_df(df.tail(300)),
        "position": position,
        "closed_trades": closed_trades,
        "account_cash": account_cash,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)