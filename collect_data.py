"""Command-line entry point for FERL Data Foundation 1.0."""

from __future__ import annotations

import argparse
import json

from ferl_data.pipeline import ingest_fred, ingest_gdelt, ingest_world_bank, ingest_yahoo
from ferl_data.storage import FERLDataStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect external datasets into FERL's local SQLite store.")
    parser.add_argument("--db", default="data/ferl_market.sqlite3", help="SQLite database path")
    commands = parser.add_subparsers(dest="command", required=True)

    market = commands.add_parser("market", help="Collect Yahoo Finance OHLCV history")
    market.add_argument("--ticker", required=True)
    market.add_argument("--period", default="1y")
    market.add_argument("--interval", default="1d")

    fred = commands.add_parser("fred", help="Collect a FRED economic series")
    fred.add_argument("--series-id", required=True)
    fred.add_argument("--start")
    fred.add_argument("--end")

    world = commands.add_parser("world-bank", help="Collect a World Bank indicator")
    world.add_argument("--indicator", required=True)
    world.add_argument("--country", default="US")
    world.add_argument("--start-year", type=int)
    world.add_argument("--end-year", type=int)

    news = commands.add_parser("news", help="Collect GDELT news articles")
    news.add_argument("--query", required=True)
    news.add_argument("--timespan", default="1d")
    news.add_argument("--max-records", type=int, default=100)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    store = FERLDataStore(args.db)
    if args.command == "market":
        saved = ingest_yahoo(store, args.ticker, args.period, args.interval)
    elif args.command == "fred":
        saved = ingest_fred(store, args.series_id, observation_start=args.start, observation_end=args.end)
    elif args.command == "world-bank":
        saved = ingest_world_bank(store, args.indicator, args.country, args.start_year, args.end_year)
    else:
        saved = ingest_gdelt(store, args.query, args.timespan, args.max_records)
    print(json.dumps({"command": args.command, "records_saved": saved, "database": str(store.database_path), "counts": store.counts()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
