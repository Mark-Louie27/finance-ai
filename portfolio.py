"""
portfolio.py — Project Ferl paper trading: persistent virtual portfolio.

State lives in a JSON file (paper_trading/portfolio.json) so running
paper_trade.py repeatedly picks up where it left off, instead of starting
fresh each time.

Position exits are checked against every OHLC bar since entry (not just the
latest price) -- so even if you only run this once a day, a stop or target
touched mid-way won't be missed, and you get the exit price/time it actually
happened at rather than "wherever price is when I next happened to check."
"""

import json
import os
from datetime import datetime, timezone

import pandas as pd

from features import fetch_data

TRADE_FEE = 0.001
TRADE_SLIPPAGE = 0.0005
ROUND_TRIP_COST_PCT = TRADE_FEE + TRADE_SLIPPAGE  # applied once on entry, once on exit


def default_state(starting_equity: float) -> dict:
    return {
        "cash": starting_equity,
        "starting_equity": starting_equity,
        "positions": {},       # ticker -> position dict
        "closed_trades": [],   # list of closed trade dicts
        "equity_curve": [],    # list of {"time": iso, "equity": float}
    }


def load_state(path: str, starting_equity: float) -> dict:
    if not os.path.exists(path):
        return default_state(starting_equity)
    with open(path) as f:
        return json.load(f)


def save_state(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=2, default=str)


def evaluate_position(ticker: str, position: dict, period: str, interval: str) -> dict:
    """Walks every bar since entry to find the first stop/target touch.
    Returns either {"status": "closed", "exit_price", "exit_time", "reason"}
    or {"status": "open", "latest_price"}."""
    df = fetch_data(ticker, period=period, interval=interval)
    entry_time = pd.Timestamp(position["entry_time"])
    subsequent = df[df.index > entry_time]

    if len(subsequent) == 0:
        return {"status": "open", "latest_price": float(df["close"].iloc[-1])}

    direction = position["direction"]
    stop_price = position["stop_price"]
    target_price = position["target_price"]

    for ts, row in subsequent.iterrows():
        if direction == "LONG":
            if row["high"] >= target_price:
                return {"status": "closed", "exit_price": target_price, "exit_time": ts, "reason": "target"}
            if row["low"] <= stop_price:
                return {"status": "closed", "exit_price": stop_price, "exit_time": ts, "reason": "stop"}
        else:  # SHORT
            if row["low"] <= target_price:
                return {"status": "closed", "exit_price": target_price, "exit_time": ts, "reason": "target"}
            if row["high"] >= stop_price:
                return {"status": "closed", "exit_price": stop_price, "exit_time": ts, "reason": "stop"}

    return {"status": "open", "latest_price": float(subsequent["close"].iloc[-1])}


def close_position(state: dict, ticker: str, position: dict, exit_price: float,
                    exit_time, reason: str) -> dict:
    direction = position["direction"]
    entry_price = position["entry_price"]
    gross_return_pct = (exit_price / entry_price - 1) * (1 if direction == "LONG" else -1)
    net_return_pct = gross_return_pct - 2 * ROUND_TRIP_COST_PCT
    notional = position["size_units"] * entry_price
    net_pnl = notional * net_return_pct

    state["cash"] += net_pnl
    closed_trade = {
        "ticker": ticker, "direction": direction,
        "entry_time": position["entry_time"], "entry_price": entry_price,
        "exit_time": str(exit_time), "exit_price": exit_price, "reason": reason,
        "size_units": position["size_units"], "kelly_fraction": position.get("kelly_fraction"),
        "gross_return_pct": gross_return_pct, "net_return_pct": net_return_pct,
        "net_pnl": net_pnl,
    }
    state["closed_trades"].append(closed_trade)
    del state["positions"][ticker]
    return closed_trade


def mark_to_market(state: dict, latest_prices: dict) -> float:
    """Current equity = cash + unrealized P&L of every open position."""
    equity = state["cash"]
    for ticker, position in state["positions"].items():
        if ticker not in latest_prices:
            continue
        direction = position["direction"]
        entry_price = position["entry_price"]
        latest_price = latest_prices[ticker]
        unrealized_pct = (latest_price / entry_price - 1) * (1 if direction == "LONG" else -1)
        notional = position["size_units"] * entry_price
        equity += notional * unrealized_pct
    return equity


def record_equity(state: dict, equity: float):
    state["equity_curve"].append({
        "time": datetime.now(timezone.utc).isoformat(),
        "equity": equity,
    })