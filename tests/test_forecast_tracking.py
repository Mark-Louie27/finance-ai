import sqlite3

import numpy as np
import pandas as pd
import pytest

from forecast_tracking import (
    evaluate_forecasts,
    horizon_duration,
    record_forecast,
    resolve_due_forecasts,
)


def _prices():
    index = pd.date_range("2026-01-01 00:00", periods=6, freq="h", tz="UTC")
    return pd.DataFrame({
        "open": [100, 100, 100, 100, 100, 100],
        "high": [100, 101, 103, 100, 100, 100],
        "low": [100, 99, 99, 99, 99, 99],
        "close": [100, 101, 102, 99, 100, 100],
    }, index=index)


def _record(db, ticker="XAUUSD=X", probability=0.8,
            stop=0.02, target=0.02, version="model-v1"):
    return record_forecast(
        ticker=ticker, forecast_at="2026-01-01T00:00:00+00:00",
        horizon_bars=2, interval="1h", probability_up=probability, reference_price=100,
        stop_dist_pct=stop, tp_dist_pct=target,
        model_version=version, store_path=db,
    )


def test_horizon_duration_converts_bar_count_to_elapsed_time():
    assert horizon_duration(8, "1h") == pd.Timedelta("8h")
    assert horizon_duration(8, "15m") == pd.Timedelta("2h")
    with pytest.raises(ValueError):
        horizon_duration(0, "1h")
    with pytest.raises(ValueError):
        horizon_duration(8, "7x")


def test_record_forecast_is_idempotent(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    first = _record(db)
    second = _record(db)
    assert first == second
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 1


def test_resolve_only_after_target_time_and_score_upper_barrier(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    _record(db, ticker="BTC-USD", probability=0.75)
    prices = _prices()
    assert resolve_due_forecasts("BTC-USD", prices, interval="1h", as_of="2026-01-01T01:00:00+00:00", store_path=db) == 0
    assert resolve_due_forecasts("BTC-USD", prices, interval="1h", as_of="2026-01-01T02:00:00+00:00", store_path=db) == 1
    metrics = evaluate_forecasts("BTC-USD", "model-v1", db)
    assert metrics["n_resolved"] == 1
    assert metrics["classification_accuracy"] == 1.0
    assert metrics["barrier_counts"] == {"upper": 1}
    assert np.isclose(metrics["brier_score"], (0.75 - 1) ** 2)


def test_gap_through_stop_is_scored_as_class_zero_at_open(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    _record(db, ticker="EURUSD=X", probability=0.2, stop=0.01)
    prices = _prices()
    prices.loc[prices.index[1], ["open", "high", "low", "close"]] = [97, 98, 96, 97]
    assert resolve_due_forecasts("EURUSD=X", prices, interval="1h", store_path=db) == 1
    metrics = evaluate_forecasts("EURUSD=X", "model-v1", db)
    assert metrics["classification_accuracy"] == 1.0
    assert metrics["barrier_counts"] == {"lower": 1}
    assert np.isclose(metrics["brier_score"], 0.04)


def test_same_bar_double_touch_uses_conservative_stop_first_rule(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    _record(db, ticker="ETH-USD", stop=0.01, target=0.01)
    prices = _prices()
    prices.loc[prices.index[1], ["open", "high", "low", "close"]] = [100, 102, 98, 100]
    assert resolve_due_forecasts("ETH-USD", prices, interval="1h", store_path=db) == 1
    metrics = evaluate_forecasts("ETH-USD", "model-v1", db)
    assert metrics["barrier_counts"] == {"both_stop_first": 1}
    assert metrics["classification_accuracy"] == 0.0
    assert np.isclose(metrics["brier_score"], 0.64)


def test_vertical_barrier_uses_end_close_direction(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    _record(db, ticker="SOL-USD", stop=0.2, target=0.2, probability=0.8)
    prices = _prices()
    prices.loc[prices.index[1:3], ["open", "high", "low", "close"]] = [
        [100, 101, 99, 100],
        [100, 101, 99, 99],
    ]
    assert resolve_due_forecasts("SOL-USD", prices, interval="1h", store_path=db) == 1
    metrics = evaluate_forecasts("SOL-USD", "model-v1", db)
    assert metrics["barrier_counts"] == {"vertical": 1}
    assert metrics["classification_accuracy"] == 0.0


@pytest.mark.parametrize(
    "probability,price,stop,target",
    [
        (float("nan"), 100, 0.01, 0.01),
        (1.1, 100, 0.01, 0.01),
        (0.5, 0, 0.01, 0.01),
        (0.5, 100, 0, 0.01),
        (0.5, 100, 0.01, float("inf")),
    ],
)
def test_record_forecast_rejects_invalid_inputs(tmp_path, probability, price, stop, target):
    with pytest.raises(ValueError):
        record_forecast(
            "XAUUSD=X", "2026-01-01T00:00:00+00:00", 1, "1h",
            probability, price, stop, target,
            store_path=str(tmp_path / "bad.sqlite3"),
        )


def test_resolver_rejects_naive_or_unsorted_timestamps(tmp_path):
    db = str(tmp_path / "forecasts.sqlite3")
    naive = pd.DataFrame(
        {"open": [100], "high": [100], "low": [100], "close": [100]},
        index=pd.DatetimeIndex(["2026-01-01"]),
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        resolve_due_forecasts("XAUUSD=X", naive, interval="1h", store_path=db)
    unsorted = _prices().iloc[::-1]
    with pytest.raises(ValueError, match="sorted and unique"):
        resolve_due_forecasts("XAUUSD=X", unsorted, interval="1h", store_path=db)
