"""Print out-of-sample forecast evaluation metrics from the local FERL ledger.

Examples:
    python evaluate_forecasts.py
    python evaluate_forecasts.py --ticker XAUUSD=X
    python evaluate_forecasts.py --ticker BTC-USD --model-version 2026-12-07T...
"""
import argparse
import json

from forecast_tracking import DEFAULT_STORE, evaluate_forecasts


def main():
    parser = argparse.ArgumentParser(description="Evaluate resolved FERL forecasts")
    parser.add_argument("--ticker", default=None, help="Optional market ticker filter")
    parser.add_argument("--model-version", default=None, help="Optional model version filter")
    parser.add_argument("--db", default=DEFAULT_STORE, help="SQLite forecast ledger path")
    args = parser.parse_args()

    metrics = evaluate_forecasts(
        ticker=args.ticker,
        model_version=args.model_version,
        store_path=args.db,
    )
    print(json.dumps({
        "ticker": args.ticker or "ALL",
        "model_version": args.model_version or "ALL",
        "metrics": metrics,
    }, indent=2))
    if metrics["n_resolved"] == 0:
        print("\nNo resolved forecasts yet. Run generate_signals.py regularly; "
              "forecasts are scored only after their full bar horizon is available.")


if __name__ == "__main__":
    main()
