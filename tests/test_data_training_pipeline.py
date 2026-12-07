import pandas as pd
import pytest

from ferl_data.storage import FERLDataStore
from ferl_data.validation import normalize_market_frame


def _bars():
    index = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "Open": [100, 101, 102, 103],
        "High": [102, 103, 104, 105],
        "Low": [99, 100, 101, 102],
        "Close": [101, 102, 103, 104],
        "Volume": [10, 11, 12, 13],
    }, index=index)
    return normalize_market_frame(frame, "BTC-USD", "1h", "yahoo_finance")


def test_market_store_loads_ordered_utc_training_frame(tmp_path):
    store = FERLDataStore(tmp_path / "market.sqlite3")
    records = _bars().to_dict(orient="records")
    store.save_market_bars(records)
    loaded = store.load_market_bars("BTC-USD", "1h")
    assert len(loaded) == 4
    assert loaded.index.tz is not None
    assert str(loaded.index.tz) == "UTC"
    assert loaded.index.is_monotonic_increasing
    assert list(loaded.columns) == ["open", "high", "low", "close", "volume"]


def test_market_store_filters_provider_and_returns_empty_when_missing(tmp_path):
    store = FERLDataStore(tmp_path / "market.sqlite3")
    store.save_market_bars(_bars().to_dict(orient="records"))
    assert store.load_market_bars("BTC-USD", "1h", "another_provider").empty
    assert store.load_market_bars("ETH-USD", "1h").empty


def test_market_dataset_summary_reports_coverage(tmp_path):
    store = FERLDataStore(tmp_path / "market.sqlite3")
    store.save_market_bars(_bars().to_dict(orient="records"))
    summary = store.market_dataset_summary()
    assert len(summary) == 1
    assert summary[0]["ticker"] == "BTC-USD"
    assert summary[0]["rows"] == 4
