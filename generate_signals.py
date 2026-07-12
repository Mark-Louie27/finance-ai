"""
generate_signals.py — Project Ferl: run this to get today's scored watchlist,
now with a full trade plan (stop, target, Kelly-scaled position size) per
signal, not just a probability.

Usage:
    python generate_signals.py
    python generate_signals.py --tickers EURUSD=X BTC-USD

Output:
    signals/signals_{timestamp}.csv
    stdout — ranked, human-readable summary
"""

import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import pandas as pd

from config import (
    UNIVERSE, SIGNAL_THRESHOLD, MODEL_DIR, SIGNALS_DIR,
    PT_MULT, SL_MULT, VOL_SPAN, ACCOUNT_EQUITY, RISK_PCT_PER_TRADE,
    KELLY_MULTIPLIER, KELLY_CAP,
)
from features import fetch_data, add_features
from labeling import get_daily_vol
from risk import summarize_trade_plan

# Needed so joblib can unpickle StackedEnsembleModel objects saved by modeling.py
from modeling import StackedEnsembleModel  # noqa: F401


def score_ticker(ticker: str, period: str, interval: str) -> dict:
    safe_name = ticker.replace("=", "_")
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")

    if not os.path.exists(model_path):
        return {"ticker": ticker, "error": "no trained model found — run train_all.py first"}

    model = joblib.load(model_path)
    with open(meta_path) as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]
    threshold = meta.get("threshold", SIGNAL_THRESHOLD)
    lp = meta.get("labeling_params", {"pt_mult": PT_MULT, "sl_mult": SL_MULT, "vol_span": VOL_SPAN})

    df = fetch_data(ticker, period="60d" if interval != "1d" else "1y", interval=interval)
    feat_df = add_features(df)

    missing = [c for c in feature_cols if c not in feat_df.columns]
    if missing:
        return {"ticker": ticker, "error": f"missing features vs training: {missing}"}

    latest = feat_df.iloc[[-1]]
    proba_up = float(model.predict_proba(latest[feature_cols])[:, 1][0])

    if proba_up >= threshold:
        signal = "LONG"
    elif proba_up <= (1 - threshold):
        signal = "SHORT"
    else:
        signal = "NO TRADE"

    row = latest.iloc[0]
    entry_price = float(row["close"])

    # Recompute current volatility the same way triple-barrier labeling did,
    # so the stop/target distances at inference match what the model was
    # trained against.
    vol_series = get_daily_vol(feat_df["close"], span=lp.get("vol_span", VOL_SPAN))
    current_vol = float(vol_series.iloc[-1])
    stop_dist_pct = lp.get("sl_mult", SL_MULT) * current_vol
    tp_dist_pct = lp.get("pt_mult", PT_MULT) * current_vol

    trade_plan = summarize_trade_plan(
        direction=signal, entry_price=entry_price, stop_dist_pct=stop_dist_pct,
        tp_dist_pct=tp_dist_pct, win_prob=proba_up, account_equity=ACCOUNT_EQUITY,
        risk_pct_per_trade=RISK_PCT_PER_TRADE, kelly_multiplier=KELLY_MULTIPLIER,
        kelly_cap=KELLY_CAP,
    )

    return {
        "ticker": ticker,
        "bar_time_ph": latest.index[0].strftime("%Y-%m-%d %H:%M %Z"),
        "bar_time_iso": latest.index[0].isoformat(),
        "signal": signal,
        "proba_up": round(proba_up, 4),
        "close": round(entry_price, 5),
        **trade_plan,
        "rsi_14": round(float(row["rsi_14"]), 1),
        "session_london": int(row["session_london"]),
        "session_ny": int(row["session_ny"]),
        "liquidity_sweep_up": int(row["liquidity_sweep_up"]),
        "liquidity_sweep_down": int(row["liquidity_sweep_down"]),
        "model_avg_auc": round(meta.get("avg_fold_auc", 0), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=None)
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else list(UNIVERSE.keys())
    rows = []
    for ticker in tickers:
        settings = UNIVERSE[ticker]
        try:
            rows.append(score_ticker(ticker, settings["period"], settings["interval"]))
        except Exception as e:
            rows.append({"ticker": ticker, "error": str(e)})

    df = pd.DataFrame(rows)

    os.makedirs(SIGNALS_DIR, exist_ok=True)
    ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(SIGNALS_DIR, f"signals_{ts}.csv")
    df.to_csv(out_path, index=False)

    print(f"\nProject Ferl — Signal Report ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
    print(f"Account equity: {ACCOUNT_EQUITY}  |  Risk/trade: {RISK_PCT_PER_TRADE:.1%}  "
          f"|  Kelly: {KELLY_MULTIPLIER}x capped at {KELLY_CAP}")
    print("=" * 110)

    tradeable = df[df.get("signal").isin(["LONG", "SHORT"])] if "signal" in df.columns else pd.DataFrame()
    if len(tradeable):
        tradeable = tradeable.sort_values("proba_up", ascending=False)
        cols = ["ticker", "signal", "proba_up", "entry_price", "stop_price",
                "target_price", "kelly_fraction", "size_units", "risk_amount",
                "session_london", "session_ny", "model_avg_auc"]
        print(tradeable[[c for c in cols if c in tradeable.columns]].to_string(index=False))
    else:
        print("No LONG/SHORT signals above threshold right now.")

    no_trade = df[df.get("signal") == "NO TRADE"] if "signal" in df.columns else pd.DataFrame()
    if len(no_trade):
        print(f"\n{len(no_trade)} pair(s) below threshold (NO TRADE): "
              f"{', '.join(no_trade['ticker'].tolist())}")

    errs = df[df.get("error").notna()] if "error" in df.columns else pd.DataFrame()
    if len(errs):
        print("\nSkipped/errors:")
        print(errs[["ticker", "error"]].to_string(index=False))

    print(f"\nSaved full report -> {out_path}")
    print("\nReminder: sizes are Kelly-scaled suggestions based on the model's "
          "own probability estimate, which is itself uncertain — treat this as "
          "one input among several, not an instruction to execute at that size.")


if __name__ == "__main__":
    main()