import sqlite3

import numpy as np
import pandas as pd
import pytest

from forecast_tracking import evaluate_forecasts, record_forecast, resolve_due_forecasts


def _prices():
    index = pd.date_range("2026-01-01 00:00", periods=6, freq="h", tz="UTC")
    return pd.DataFrame({"close": [100, 101, 102, 99, 100, 100]}, index=index)


def test_record_forecast_is_idempotent(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    kwargs = dict(
        ticker="XAUUSD=X", forecast_at="2026-01-01T00:00:00+00:00",
        horizon="2h", probability_up=0.8, reference_price=100,
        model_version="model-v1", store_path=db,
    )
    first = record_forecast(**kwargs)
    second = record_forecast(**kwargs)
    assert first == second
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 1


def test_resolve_only_after_target_time_using_first_eligible_bar(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    record_forecast("BTC-USD", "2026-01-01T00:00:00+00:00", "2h", 0.75, 100, "v1", db)
    prices = _prices()
    assert resolve_due_forecasts("BTC-USD", prices, as_of="2026-01-01T01:00:00+00:00", store_path=db) == 0
    assert resolve_due_forecasts("BTC-USD", prices, as_of="2026-01-01T02:00:00+00:00", store_path=db) == 1
    metrics = evaluate_forecasts("BTC-USD", "v1", db)
    assert metrics["n_resolved"] == 1
    assert metrics["n_directional"] == 1
    assert metrics["directional_accuracy"] == 1.0
    assert np.isclose(metrics["brier_score"], (0.75 - 1) ** 2)


def test_late_data_uses_first_bar_after_target_not_before(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    record_forecast("EURUSD=X", "2026-01-01T00:00:00+00:00", "90min", 0.2, 100, "v1", db)
    assert resolve_due_forecasts("EURUSD=X", _prices(), store_path=db) == 1
    metrics = evaluate_forecasts("EURUSD=X", "v1", db)
    assert metrics["directional_accuracy"] == 0.0
    assert np.isclose(metrics["brier_score"], 0.04)


def test_flat_outcomes_are_reported_but_not_scored(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    record_forecast("ETH-USD", "2026-01-01T00:00:00+00:00", "1h", 0.5, 100, "v1", db)
    prices = _prices()
    prices.loc[prices.index[1], "close"] = 100
    assert resolve_due_forecasts("ETH-USD", prices, store_path=db) == 1
    metrics = evaluate_forecasts("ETH-USD", "v1", db)
    assert metrics["n_resolved"] == 1
    assert metrics["n_flat"] == 1
    assert metrics["n_directional"] == 0
    assert metrics["brier_score"] is None


@pytest.mark.parametrize(
    "probability,price",
    [(float("nan"), 100), (1.1, 100), (0.5, 0), (0.5, float("inf"))],
)
def test_record_forecast_rejects_invalid_inputs(tmp_path, probability, price):
    with pytest.raises(ValueError):
        record_forecast(
            "XAUUSD=X", "2026-01-01T00:00:00+00:00", "1h",
            probability, price, store_path=str(tmp_path / "bad.sqlite3"),
        )


def test_resolver_rejects_naive_or_unsorted_timestamps(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    naive = pd.DataFrame({"close": [100]}, index=pd.DatetimeIndex(["2026-01-01"]))
    with pytest.raises(ValueError, match="timezone-aware"):
        resolve_due_forecasts("XAUUSD=X", naive, store_path=db)
    unsorted = _prices().iloc[::-1]
    with pytest.raises(ValueError, match="sorted and unique"):
        resolve_due_forecasts("XAUUSD=X", unsorted, store_path=db)
