import pandas as pd
import pytest

from ferl_data.quality import clean_market_frame, market_quality_report


def sample_frame():
    index = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
    return pd.DataFrame({
        "open": [100 + i for i in range(12)],
        "high": [102 + i for i in range(12)],
        "low": [99 + i for i in range(12)],
        "close": [101 + i for i in range(12)],
        "volume": [10] * 12,
    }, index=index)


def test_cleaner_sorts_and_deduplicates_timestamps():
    frame = sample_frame().iloc[[2, 0, 0, 1]]
    cleaned, audit = clean_market_frame(frame)
    assert cleaned.index.is_monotonic_increasing
    assert not cleaned.index.has_duplicates
    assert audit["duplicate_timestamps_removed"] == 1


def test_cleaner_removes_invalid_ohlc_and_keeps_valid_rows():
    frame = sample_frame()
    frame.iloc[0, frame.columns.get_loc("high")] = 1
    cleaned, audit = clean_market_frame(frame)
    assert len(cleaned) == 11
    assert audit["invalid_ohlc_rows_removed"] == 1


def test_cleaner_sets_bad_volume_missing_instead_of_dropping_bar():
    frame = sample_frame()
    frame.iloc[0, frame.columns.get_loc("volume")] = -1
    cleaned, audit = clean_market_frame(frame)
    assert len(cleaned) == 12
    assert pd.isna(cleaned.iloc[0]["volume"])
    assert audit["invalid_volume_values_set_missing"] == 1


def test_cleaner_refuses_naive_timestamps():
    frame = sample_frame()
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        clean_market_frame(frame)


def test_quality_report_detects_missing_hour_without_deleting_spike():
    frame = sample_frame().drop(pd.Timestamp("2026-01-01 04:00", tz="UTC"))
    frame.loc[pd.Timestamp("2026-01-01 05:00", tz="UTC"), "close"] = 180
    frame.loc[pd.Timestamp("2026-01-01 05:00", tz="UTC"), "high"] = 181
    report = market_quality_report(frame, "TEST", "1h")
    assert report["missing_interval_count"] == 1
    assert report["audit"]["output_rows"] == len(frame)
    assert report["audit"]["outlier_policy"] == "flag_only_never_automatically_remove"
