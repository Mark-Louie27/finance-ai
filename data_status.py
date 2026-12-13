"""Show the datasets currently available in FERL's local research database."""

import argparse
import json

from ferl_data.storage import FERLDataStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/ferl_market.sqlite3")
    args = parser.parse_args()
    store = FERLDataStore(args.db)
    print(json.dumps({
        "database": str(store.database_path),
        "counts": store.counts(),
        "market_datasets": store.market_dataset_summary(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
