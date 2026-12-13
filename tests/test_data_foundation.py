import json
import sqlite3

import pandas as pd
import pytest

from ferl_data.storage import FERLDataStore
from ferl_data.validation import (
    normalize_market_frame,
    validate_economic_observation,
    validate_news_article,
)


def _market_frame():
    index = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    return pd.DataFrame({
        "Open": [100, 101, 102],
        "High": [102, 103, 104],
        "Low": [99, 100, 101],
        "Close": [101, 102, 103],
        "Volume": [10, 11, 12],
    }, index=index)


def test_market_normalization_outputs_canonical_utc_rows():
    result = normalize_market_frame(_market_frame(), "BTC-USD", "1h", "test")
    assert list(result.columns) == [
        "ticker", "interval", "timestamp", "open", "high", "low", "close",
        "volume", "source", "collected_at",
    ]
    assert len(result) == 3
    assert result.iloc[0]["timestamp"].endswith("+00:00")
    assert result.iloc[0]["ticker"] == "BTC-USD"


def test_market_normalization_deduplicates_timestamps_and_sorts():
    frame = _market_frame().iloc[[2, 0, 0]]
    result = normalize_market_frame(frame, "BTC-USD", "1h", "test")
    assert len(result) == 2
    assert result["timestamp"].is_monotonic_increasing


def test_market_normalization_rejects_naive_timestamps():
    frame = _market_frame()
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        normalize_market_frame(frame, "BTC-USD", "1h", "test")


def test_market_normalization_rejects_invalid_ohlc_relationships():
    frame = _market_frame()
    frame.loc[frame.index[0], "High"] = 90
    with pytest.raises(ValueError, match="high/low"):
        normalize_market_frame(frame, "BTC-USD", "1h", "test")


def test_market_normalization_handles_yfinance_multiindex_columns():
    frame = _market_frame()
    frame.columns = pd.MultiIndex.from_product([frame.columns, ["BTC-USD"]])
    result = normalize_market_frame(frame, "BTC-USD", "1h", "test")
    assert len(result) == 3
    assert result.iloc[0]["close"] == 101


def test_economic_observation_requires_finite_value_and_normalizes_date():
    row = validate_economic_observation({
        "source": "fred", "series_id": "CPIAUCSL",
        "observation_date": "2026-01-01", "value": "321.4",
    })
    assert row["observation_date"] == "2026-01-01"
    assert row["value"] == 321.4
    with pytest.raises(ValueError):
        validate_economic_observation({
            "source": "fred", "series_id": "X", "observation_date": "2026-01-01", "value": float("nan"),
        })


def test_news_requires_timezone_aware_publication_time():
    article = {
        "source": "gdelt", "url": "https://example.com/a",
        "title": "Example", "published_at": "2026-01-01T12:00:00Z",
    }
    assert validate_news_article(article)["published_at"].endswith("+00:00")
    article["published_at"] = "2026-01-01T12:00:00"
    with pytest.raises(ValueError, match="timezone"):
        validate_news_article(article)


def test_storage_upserts_market_and_economic_records(tmp_path):
    store = FERLDataStore(tmp_path / "ferl.sqlite3")
    bars = normalize_market_frame(_market_frame(), "BTC-USD", "1h", "test").to_dict(orient="records")
    assert store.save_market_bars(bars) == 3
    assert store.save_market_bars(bars) == 3
    store.save_economic_observations([{
        "source": "fred", "series_id": "CPIAUCSL", "country_code": "US",
        "observation_date": "2026-01-01", "value": 321.4,
    }])
    store.save_economic_observations([{
        "source": "fred", "series_id": "CPIAUCSL", "country_code": "US",
        "observation_date": "2026-01-01", "value": 322.0,
    }])
    counts = store.counts()
    assert counts["market_bars"] == 3
    assert counts["economic_observations"] == 1
    with sqlite3.connect(store.database_path) as connection:
        value = connection.execute("SELECT value FROM economic_observations").fetchone()[0]
    assert value == 322.0


def test_storage_persists_news_and_ingestion_history(tmp_path):
    store = FERLDataStore(tmp_path / "ferl.sqlite3")
    store.save_news_articles([{
        "source": "gdelt", "url": "https://example.com/article",
        "title": "Market update", "published_at": "2026-01-01T12:00:00Z",
        "language": "English", "domain": "example.com",
    }])
    store.record_ingestion(
        "gdelt", "markets", "2026-01-01T12:00:00+00:00",
        "2026-01-01T12:00:01+00:00", 1, 1,
    )
    assert store.counts() == {
        "market_bars": 0, "economic_observations": 0,
        "news_articles": 1, "ingestion_runs": 1, "raw_provider_snapshots": 0,
    }


def test_raw_snapshots_are_hashed_deduplicated_and_preserved(tmp_path):
    store = FERLDataStore(tmp_path / "ferl.sqlite3")
    collected_at = "2026-12-11T00:00:00+00:00"
    original = [{"ticker": "BTC-USD", "close": 90000.0, "provider_field": "kept"}]
    digest = store.save_raw_snapshot("yahoo_finance", "BTC-USD:1h", collected_at, original)
    repeated = store.save_raw_snapshot("yahoo_finance", "BTC-USD:1h", collected_at, original)
    assert digest == repeated
    changed = [{"ticker": "BTC-USD", "close": 90001.0, "provider_field": "kept"}]
    store.save_raw_snapshot("yahoo_finance", "BTC-USD:1h", "2026-12-11T01:00:00+00:00", changed)

    with sqlite3.connect(store.database_path) as connection:
        rows = connection.execute(
            "SELECT payload_sha256, payload_json FROM raw_provider_snapshots ORDER BY id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0][0] == digest
    assert json.loads(rows[0][1]) == original
    assert json.loads(rows[1][1]) == changed
    assert store.counts()["raw_provider_snapshots"] == 2


def test_empty_market_data_is_a_valid_empty_result():
    empty = normalize_market_frame(pd.DataFrame(), "BTC-USD", "1h", "test")
    assert empty.empty
