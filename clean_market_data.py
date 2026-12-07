"""Create conservative cleaned exports and quality reports from FERL's store."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ferl_data.quality import clean_market_frame, market_quality_report
from ferl_data.storage import FERLDataStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/ferl_market.sqlite3")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--source", default="yahoo_finance")
    parser.add_argument("--output-dir", default="data/quality")
    args = parser.parse_args()

    store = FERLDataStore(args.db)
    frame = store.load_market_bars(args.ticker, args.interval, args.source)
    cleaned, audit = clean_market_frame(frame)
    report = market_quality_report(frame, args.ticker, args.interval)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.ticker.replace('/', '_')}_{args.interval}"
    csv_path = output_dir / f"{stem}_clean.csv"
    report_path = output_dir / f"{stem}_quality.json"
    cleaned.to_csv(csv_path, index_label="timestamp")
    report["cleaning_audit"] = audit
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "ticker": args.ticker, "interval": args.interval,
        "rows": len(cleaned), "clean_csv": str(csv_path),
        "quality_report": str(report_path), "audit": audit,
        "missing_interval_count": report["missing_interval_count"],
        "stale": report["stale"],
        "outlier_candidates": len(report["outlier_candidates"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
