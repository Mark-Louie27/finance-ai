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
    UNIVERSE, LTF_UNIVERSE, SIGNAL_THRESHOLD, MODEL_DIR, SIGNALS_DIR,
    PT_MULT, SL_MULT, VOL_SPAN, ACCOUNT_EQUITY, RISK_PCT_PER_TRADE,
    KELLY_MULTIPLIER, KELLY_CAP,
)
from features import fetch_data, add_features, compute_htf_bias, merge_htf_bias
from labeling import get_daily_vol
from risk import summarize_trade_plan
from notify import send_telegram, format_signal_message
from forecast_tracking import (
    evaluate_forecasts, horizon_duration, record_forecast, resolve_due_forecasts,
)

# Needed so joblib can unpickle StackedEnsembleModel objects saved by modeling.py
from modeling import StackedEnsembleModel  # noqa: F401


def score_ticker(ticker: str, period: str, interval: str, file_tag: str = "") -> dict:
    safe_name = ticker.replace("=", "_") + file_tag
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")

    if not os.path.exists(model_path):
        train_cmd = "train_ltf.py" if file_tag == "_ltf" else "train_all.py"
        return {"ticker": ticker, "error": f"no trained model found — run {train_cmd} first"}

    model = joblib.load(model_path)
    with open(meta_path) as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]
    threshold = meta.get("threshold", SIGNAL_THRESHOLD)
    lp = meta.get("labeling_params", {"pt_mult": PT_MULT, "sl_mult": SL_MULT, "vol_span": VOL_SPAN})

    df = fetch_data(ticker, period="60d" if interval != "1d" else "1y", interval=interval)
    feat_df = add_features(df)

    # If this model was trained with an HTF bias (train_ltf.py stores
    # htf_interval/htf_period inside labeling_params), re-fetch and re-merge
    # it here too -- the model expects htf_* columns to be present.
    if lp.get("htf_interval"):
        htf_raw = fetch_data(ticker, period=lp.get("htf_period", "730d"), interval=lp["htf_interval"])
        htf_bias = compute_htf_bias(htf_raw)
        feat_df = merge_htf_bias(feat_df, htf_bias)

    missing = [c for c in feature_cols if c not in feat_df.columns]
    if missing:
        return {"ticker": ticker, "error": f"missing features vs training: {missing}"}

    # yfinance timestamps intraday candles at their opening time. Exclude
    # the currently forming candle so features and labels use closed bars only.
    bar_duration = horizon_duration(1, interval)
    closed_feat_df = feat_df.loc[
        feat_df.index + bar_duration <= pd.Timestamp.now(tz=feat_df.index.tz)
    ]
    if closed_feat_df.empty:
        raise ValueError("No fully closed market candle is available for forecasting")

    latest = closed_feat_df.iloc[[-1]]
    proba_up = float(model.predict_proba(latest[feature_cols])[:, 1][0])

    # Resolve only forecasts for this exact sampling interval. The evaluator
    # counts future bars, not wall-clock hours, so FX session gaps are handled.
    resolve_due_forecasts(
        ticker, closed_feat_df[["open", "high", "low", "close"]],
        interval=interval, as_of=latest.index[-1],
    )
    forecast_horizon = horizon_duration(meta.get("horizon", 8), interval)
    model_version = meta.get("trained_at", "unknown")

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
    vol_series = get_daily_vol(closed_feat_df["close"], span=lp.get("vol_span", VOL_SPAN))
    current_vol = float(vol_series.iloc[-1])
    stop_dist_pct = lp.get("sl_mult", SL_MULT) * current_vol
    tp_dist_pct = lp.get("pt_mult", PT_MULT) * current_vol

    forecast_id = record_forecast(
        ticker=ticker,
        forecast_at=latest.index[-1],
        horizon_bars=int(meta.get("horizon", 8)),
        interval=interval,
        probability_up=proba_up,
        reference_price=entry_price,
        stop_dist_pct=stop_dist_pct,
        tp_dist_pct=tp_dist_pct,
        model_version=model_version,
    )
    evaluation = evaluate_forecasts(ticker=ticker, model_version=model_version)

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
        "forecast_id": forecast_id,
        "forecast_horizon": str(forecast_horizon),
        "forecast_resolved_count": evaluation["n_resolved"],
        "forecast_classification_accuracy": evaluation["directional_accuracy"],
        "forecast_brier_score": evaluation["brier_score"],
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
    parser.add_argument("--tf", choices=["1h", "ltf"], default="1h",
                         help="1h = config.UNIVERSE (default), ltf = config.LTF_UNIVERSE (15m + HTF bias)")
    args = parser.parse_args()

    universe = LTF_UNIVERSE if args.tf == "ltf" else UNIVERSE
    file_tag = "_ltf" if args.tf == "ltf" else ""

    tickers = args.tickers if args.tickers else list(universe.keys())
    rows = []
    for ticker in tickers:
        if ticker not in universe:
            rows.append({"ticker": ticker, "error": f"not in {'LTF_UNIVERSE' if args.tf == 'ltf' else 'UNIVERSE'}"})
            continue
        settings = universe[ticker]
        try:
            rows.append(score_ticker(ticker, settings["period"], settings["interval"], file_tag=file_tag))
        except Exception as e:
            rows.append({"ticker": ticker, "error": str(e)})

    df = pd.DataFrame(rows)

    os.makedirs(SIGNALS_DIR, exist_ok=True)
    ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(SIGNALS_DIR, f"signals_{args.tf}_{ts}.csv")
    df.to_csv(out_path, index=False)

    print(f"\nProject Ferl — Signal Report [{args.tf}]  ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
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
        for _, row in tradeable.iterrows():
            send_telegram(format_signal_message(row.to_dict()))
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