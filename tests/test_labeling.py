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
