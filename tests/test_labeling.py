import numpy as np
import pandas as pd

import labeling


def _bars():
    index = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "open": [100, 100, 100, 100, 100],
            "high": [100, 103, 100, 103, 100],
            "low": [100, 99.5, 97, 97, 100],
            "close": [100, 100, 100, 100, 100],
        },
        index=index,
    )


def _fixed_vol(close, span=50):
    return pd.Series(0.01, index=close.index)


def test_triple_barrier_uses_intrabar_high_for_profit_touch(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    result = labeling.triple_barrier_labels(_bars(), horizon=2, pt_mult=1, sl_mult=1)

    first = result.iloc[0]
    assert first["target"] == 1
    assert first["barrier_touched"] == "upper"
    assert first["t1_offset"] == 1


def test_triple_barrier_uses_intrabar_low_for_stop_touch(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    result = labeling.triple_barrier_labels(_bars(), horizon=2, pt_mult=1, sl_mult=1)

    second = result.iloc[1]
    assert second["target"] == 0
    assert second["barrier_touched"] == "lower"
    assert second["t1_offset"] == 1


def test_same_bar_double_touch_is_resolved_conservatively(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    result = labeling.triple_barrier_labels(_bars(), horizon=2, pt_mult=1, sl_mult=1)

    third = result.iloc[2]
    assert third["target"] == 0
    assert third["barrier_touched"] == "both_stop_first"


def test_opening_gap_through_take_profit_is_filled_at_open(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    bars = _bars()
    bars.loc[bars.index[1], ["open", "high", "low", "close"]] = [104, 105, 103, 104]
    result = labeling.triple_barrier_labels(bars, horizon=2, pt_mult=1, sl_mult=1)

    first = result.iloc[0]
    assert first["target"] == 1
    assert first["barrier_touched"] == "upper"
    assert np.isclose(first["fwd_return"], 0.04)


def test_opening_gap_through_stop_is_filled_at_open(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    bars = _bars()
    bars.loc[bars.index[1], ["open", "high", "low", "close"]] = [96, 97, 95, 96]
    result = labeling.triple_barrier_labels(bars, horizon=2, pt_mult=1, sl_mult=1)

    first = result.iloc[0]
    assert first["target"] == 0
    assert first["barrier_touched"] == "lower"
    assert np.isclose(first["fwd_return"], -0.04)


def test_opening_gap_takes_precedence_over_later_intrabar_double_touch(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    bars = _bars()
    bars.loc[bars.index[1], ["open", "high", "low", "close"]] = [104, 105, 97, 100]
    result = labeling.triple_barrier_labels(bars, horizon=2, pt_mult=1, sl_mult=1)

    first = result.iloc[0]
    assert first["target"] == 1
    assert first["barrier_touched"] == "upper"
    assert np.isclose(first["fwd_return"], 0.04)


def test_triple_barrier_rejects_invalid_ohlc_and_unsorted_index(monkeypatch):
    monkeypatch.setattr(labeling, "get_daily_vol", _fixed_vol)
    bars = _bars()
    bars.loc[bars.index[1], "high"] = 98
    with np.testing.assert_raises_regex(ValueError, "Invalid OHLC"):
        labeling.triple_barrier_labels(bars, horizon=2)

    with np.testing.assert_raises_regex(ValueError, "sorted and unique"):
        labeling.triple_barrier_labels(_bars().iloc[::-1], horizon=2)


def test_triple_barrier_rejects_non_integer_horizon():
    with np.testing.assert_raises(ValueError):
        labeling.triple_barrier_labels(_bars(), horizon=1.5)


def test_triple_barrier_rejects_invalid_horizon():
    with np.testing.assert_raises(ValueError):
        labeling.triple_barrier_labels(_bars(), horizon=0)


def test_purged_walk_forward_removes_training_labels_reaching_test_window():
    n = 300
    X = pd.DataFrame({"feature": np.arange(n)})
    offsets = np.full(n, 1)
    offsets[98] = 3

    splitter = labeling.PurgedWalkForwardSplit(n_splits=2, test_size=100)
    splits = splitter.split(X, offsets)

    assert len(splits) == 2
    first_train, first_test = splits[0]
    assert first_test[0] == 100
    assert 98 not in first_train
    assert np.all(first_train + offsets[first_train] < first_test[0])
