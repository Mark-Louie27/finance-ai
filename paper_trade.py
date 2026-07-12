"""
paper_trade.py — Project Ferl: run this periodically (daily is fine -- see
note below) to simulate trading your models with zero real money at risk.

Each run:
  1. For every OPEN position: fetches fresh OHLC data, walks every bar since
     entry to check if the stop or target was actually touched (not just
     "where's price now") -- so you get a realistic exit price/time even if
     you only run this once a day.
  2. For every FLAT ticker (including ones just closed this run): asks the
     trained model for today's signal, and opens a new paper position if it
     clears the threshold -- sized via the same Kelly logic as
     generate_signals.py, but scaled to your CURRENT paper equity (so
     compounding/drawdown actually affects position size over time, unlike
     generate_signals.py which sizes off the static ACCOUNT_EQUITY in
     config.py).
  3. Marks remaining open positions to market, records an equity curve point,
     saves state, and prints a report.

State persists in paper_trading/portfolio.json -- delete that file to reset.

Usage:
    python paper_trade.py
    python paper_trade.py --tickers EURUSD=X BTC-USD
    python paper_trade.py --reset          # wipe state and start over

Run frequency: exits are checked bar-by-bar since entry, so running this
once a day won't miss a stop/target touch that happened mid-day -- you're
not forced into hourly cron jobs to get realistic fills. Daily is a
reasonable cadence for 1h-bar models; more frequent runs just get you
faster signal reactions, not more accurate exits.
"""

import argparse
import os

import pandas as pd

from config import (
    UNIVERSE, ACCOUNT_EQUITY, RISK_PCT_PER_TRADE, KELLY_MULTIPLIER, KELLY_CAP,
)
from generate_signals import score_ticker
from portfolio import (
    load_state, save_state, evaluate_position, close_position,
    mark_to_market, record_equity,
)
from risk import summarize_trade_plan

STATE_PATH = "paper_trading/portfolio.json"


def process_ticker(ticker: str, settings: dict, state: dict, latest_prices: dict):
    position = state["positions"].get(ticker)

    if position:
        result = evaluate_position(ticker, position, settings["period"], settings["interval"])
        if result["status"] == "closed":
            trade = close_position(state, ticker, position, result["exit_price"],
                                    result["exit_time"], result["reason"])
            print(f"[CLOSED] {ticker} {trade['direction']} @ {trade['exit_price']:.5f} "
                  f"({trade['reason']})  net_pnl={trade['net_pnl']:+.2f}  "
                  f"net_return={trade['net_return_pct']:+.2%}")
            position = None  # now flat -- fall through to check for a new entry
        else:
            latest_prices[ticker] = result["latest_price"]
            print(f"[OPEN]   {ticker} {position['direction']} since {position['entry_time']} "
                  f"@ {position['entry_price']:.5f} -> now {result['latest_price']:.5f} "
                  f"(stop {position['stop_price']:.5f} / target {position['target_price']:.5f})")

    if position is None:
        row = score_ticker(ticker, settings["period"], settings["interval"])
        if row.get("error"):
            print(f"[skip]   {ticker}: {row['error']}")
            return

        latest_prices[ticker] = row["close"]

        if row["signal"] in ("LONG", "SHORT"):
            entry_price = row["close"]
            stop_dist_pct = abs(entry_price - row["stop_price"]) / entry_price
            tp_dist_pct = abs(row["target_price"] - entry_price) / entry_price

            # Size against CURRENT paper equity (cash), not the static
            # config value -- this is what makes compounding/drawdown real.
            plan = summarize_trade_plan(
                direction=row["signal"], entry_price=entry_price, stop_dist_pct=stop_dist_pct,
                tp_dist_pct=tp_dist_pct, win_prob=row["proba_up"], account_equity=state["cash"],
                risk_pct_per_trade=RISK_PCT_PER_TRADE, kelly_multiplier=KELLY_MULTIPLIER,
                kelly_cap=KELLY_CAP,
            )

            if plan["size_units"] <= 0:
                print(f"[no-op]  {ticker}: signal={row['signal']} but Kelly sizing came out "
                      f"to zero (no edge after conviction scaling) -- not opening a position.")
                return

            state["positions"][ticker] = {
                "direction": row["signal"], "entry_time": row["bar_time_iso"],
                "entry_price": entry_price, "stop_price": plan["stop_price"],
                "target_price": plan["target_price"], "size_units": plan["size_units"],
                "kelly_fraction": plan["kelly_fraction"], "proba_up": row["proba_up"],
            }
            print(f"[OPENED] {ticker} {row['signal']} @ {entry_price:.5f}  "
                  f"stop={plan['stop_price']:.5f}  target={plan['target_price']:.5f}  "
                  f"size={plan['size_units']:.4f}  kelly={plan['kelly_fraction']:.4f}")
        else:
            print(f"[flat]   {ticker}: no signal (proba_up={row['proba_up']:.3f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--reset", action="store_true", help="wipe paper trading state and start over")
    args = parser.parse_args()

    if args.reset and os.path.exists(STATE_PATH):
        os.remove(STATE_PATH)
        print(f"[reset] cleared {STATE_PATH}")

    state = load_state(STATE_PATH, ACCOUNT_EQUITY)
    tickers = args.tickers if args.tickers else list(UNIVERSE.keys())

    print(f"\n{'='*70}")
    print(f"Project Ferl — Paper Trading  ({pd.Timestamp.now(tz='Asia/Manila').strftime('%Y-%m-%d %H:%M %Z')})")
    print(f"Starting equity: {state['starting_equity']:.2f}  |  Current cash: {state['cash']:.2f}")
    print(f"{'='*70}")

    latest_prices = {}
    for ticker in tickers:
        if ticker not in UNIVERSE:
            print(f"[skip] {ticker} not in UNIVERSE")
            continue
        try:
            process_ticker(ticker, UNIVERSE[ticker], state, latest_prices)
        except Exception as e:
            print(f"[error] {ticker}: {e}")

    equity = mark_to_market(state, latest_prices)
    record_equity(state, equity)
    save_state(state, STATE_PATH)

    total_return = equity / state["starting_equity"] - 1
    closed = state["closed_trades"]
    win_rate = (sum(1 for t in closed if t["net_pnl"] > 0) / len(closed)) if closed else 0.0

    print(f"\n{'-'*70}")
    print(f"Open positions : {len(state['positions'])}")
    print(f"Closed trades  : {len(closed)}  (win rate: {win_rate:.1%})")
    print(f"Cash           : {state['cash']:.2f}")
    print(f"Equity (mark-to-market): {equity:.2f}")
    print(f"Total return since start: {total_return:+.2%}")
    print(f"{'-'*70}")
    print(f"State saved to {STATE_PATH}")


if __name__ == "__main__":
    main()