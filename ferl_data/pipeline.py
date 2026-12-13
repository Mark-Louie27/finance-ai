"""Provider-to-storage orchestration for FERL Data Foundation 1.0."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from .collectors import (
    collect_fred_series, collect_gdelt_articles,
    collect_world_bank_indicator, collect_yahoo_history,
)
from .storage import FERLDataStore


def _run_ingestion(
    store: FERLDataStore, source: str, dataset: str, collector: Callable[[], Any],
    saver: Callable[[Any], int],
) -> int:
    started = datetime.now(timezone.utc).isoformat()
    try:
        result = collector()
        records = result.to_dict(orient="records") if hasattr(result, "to_dict") else result

        # Archive the collector output before normalization and database upserts.
        # This is a structured snapshot, not the provider's original HTTP bytes.
        snapshot_hash = store.save_raw_snapshot(source, dataset, started, records)
        saved = saver(records)
        store.record_ingestion(
            source, dataset, started, datetime.now(timezone.utc).isoformat(),
            len(records), saved,
            details={"outcome": "completed", "raw_snapshot_sha256": snapshot_hash},
        )
        return saved
    except Exception as exc:
        store.record_ingestion(
            source, dataset, started, datetime.now(timezone.utc).isoformat(),
            0, 0, status="failed", details={"error": str(exc)},
        )
        raise


def ingest_yahoo(store: FERLDataStore, ticker: str, period: str = "1y", interval: str = "1d") -> int:
    return _run_ingestion(
        store, "yahoo_finance", f"{ticker}:{interval}",
        lambda: collect_yahoo_history(ticker, period, interval),
        store.save_market_bars,
    )


def ingest_fred(
    store: FERLDataStore, series_id: str, api_key: str | None = None,
    observation_start: str | None = None, observation_end: str | None = None,
) -> int:
    return _run_ingestion(
        store, "fred", series_id,
        lambda: collect_fred_series(series_id, api_key, observation_start, observation_end),
        store.save_economic_observations,
    )


def ingest_world_bank(
    store: FERLDataStore, indicator: str, country: str = "US",
    start_year: int | None = None, end_year: int | None = None,
) -> int:
    return _run_ingestion(
        store, "world_bank", f"{country}:{indicator}",
        lambda: collect_world_bank_indicator(indicator, country, start_year, end_year),
        store.save_economic_observations,
    )


def ingest_gdelt(
    store: FERLDataStore, query: str, timespan: str = "1d", max_records: int = 100,
) -> int:
    return _run_ingestion(
        store, "gdelt", query,
        lambda: collect_gdelt_articles(query, timespan, max_records),
        store.save_news_articles,
    )
