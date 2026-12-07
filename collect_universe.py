"""Bulk collection entry point for FERL's configured research universe."""

from __future__ import annotations

import argparse
import os
import traceback

from config import UNIVERSE
from ferl_data.pipeline import ingest_fred, ingest_gdelt, ingest_world_bank, ingest_yahoo
from ferl_data.storage import FERLDataStore

FRED_SERIES = ("CPIAUCSL", "FEDFUNDS", "UNRATE", "DGS10")
WORLD_BANK_INDICATORS = ("NY.GDP.MKTP.CD", "FP.CPI.TOTL.ZG")
WORLD_BANK_COUNTRIES = ("USA", "JPN", "CHN", "PHL", "DEU")
NEWS_QUERY = '"gold" OR "Federal Reserve" OR inflation OR forex OR cryptocurrency'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/ferl_market.sqlite3")
    parser.add_argument("--markets", action="store_true", help="Collect all tickers in config.UNIVERSE")
    parser.add_argument("--macro", action="store_true", help="Collect FRED and World Bank indicators")
    parser.add_argument("--news", action="store_true", help="Collect GDELT news metadata")
    parser.add_argument("--all", action="store_true", help="Collect markets, macro data, and news")
    parser.add_argument("--news-timespan", default="1d")
    parser.add_argument("--news-limit", type=int, default=100)
    args = parser.parse_args()

    run_markets = args.all or args.markets or not (args.macro or args.news)
    run_macro = args.all or args.macro
    run_news = args.all or args.news
    store = FERLDataStore(args.db)
    failures = []

    def attempt(label, operation):
        try:
            count = operation()
            print(f"[saved] {label}: {count} records")
        except Exception as exc:
            failures.append((label, str(exc)))
            print(f"[failed] {label}: {exc}")
            traceback.print_exc()

    if run_markets:
        for ticker, settings in UNIVERSE.items():
            attempt(
                f"market {ticker} {settings['interval']}",
                lambda ticker=ticker, settings=settings: ingest_yahoo(
                    store, ticker, settings["period"], settings["interval"]
                ),
            )

    if run_macro:
        if not os.getenv("FRED_API_KEY"):
            failures.append(("FRED", "FRED_API_KEY is not set"))
            print("[skip] FRED: set FRED_API_KEY to enable macro collection")
        else:
            for series_id in FRED_SERIES:
                attempt(f"FRED {series_id}", lambda series_id=series_id: ingest_fred(
                    store, series_id, observation_start="2000-01-01"
                ))
        for country in WORLD_BANK_COUNTRIES:
            for indicator in WORLD_BANK_INDICATORS:
                attempt(
                    f"World Bank {country} {indicator}",
                    lambda country=country, indicator=indicator: ingest_world_bank(
                        store, indicator, country, start_year=2000
                    ),
                )

    if run_news:
        attempt("GDELT news", lambda: ingest_gdelt(
            store, NEWS_QUERY, args.news_timespan, args.news_limit
        ))

    print("\nFinal database status:")
    print(f"  {store.database_path}")
    print(f"  {store.counts()}")
    if failures:
        print(f"\nCompleted with {len(failures)} failed/omitted collection tasks:")
        for label, error in failures:
            print(f"  - {label}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
