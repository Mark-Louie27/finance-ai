"""Market-data cleaning and quality diagnostics for FERL.

Cleaning is deliberately conservative: malformed records are removed, but
unusual price moves are flagged rather than silently deleted.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def clean_market_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize an OHLCV frame, remove unusable rows, and return an audit."""
    original_count = len(frame)
    data = frame.copy()
    data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]
    required = ["open", "high", "low", "close"]
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required OHLC columns: {', '.join(missing_columns)}")
    if "volume" not in data.columns:
        data["volume"] = np.nan

    index = pd.DatetimeIndex(pd.to_datetime(data.index, errors="coerce"))
    invalid_timestamps = int(index.isna().sum())
    data = data.loc[~index.isna()].copy()
    index = index[~index.isna()]
    if index.tz is None:
        raise ValueError("Market timestamps must be timezone-aware; refusing to guess a timezone.")
    data.index = index.tz_convert("UTC")

    for column in required + ["volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.sort_index()
    duplicate_count = int(data.index.duplicated(keep="last").sum())
    data = data.loc[~data.index.duplicated(keep="last")]

    prices = data[required]
    finite = np.isfinite(prices.to_numpy(dtype=float)).all(axis=1)
    positive = (prices > 0).all(axis=1).to_numpy()
    consistent = (
        (data["high"] >= data[["open", "close", "low"]].max(axis=1))
        & (data["low"] <= data[["open", "close", "high"]].min(axis=1))
    ).to_numpy()
    valid = finite & positive & consistent
    invalid_ohlc_count = int((~valid).sum())
    data = data.loc[valid].copy()

    invalid_volume = (~np.isfinite(data["volume"].to_numpy(dtype=float))) | (data["volume"] < 0)
    invalid_volume_count = int(invalid_volume.sum())
    data.loc[invalid_volume, "volume"] = np.nan

    audit = {
        "input_rows": original_count,
        "output_rows": len(data),
        "removed_rows": original_count - len(data),
        "invalid_timestamps": invalid_timestamps,
        "duplicate_timestamps_removed": duplicate_count,
        "invalid_ohlc_rows_removed": invalid_ohlc_count,
        "invalid_volume_values_set_missing": invalid_volume_count,
        "outlier_policy": "flag_only_never_automatically_remove",
    }
    return data, audit


def _interval_delta(interval: str) -> pd.Timedelta | None:
    aliases = {"1d": "1D", "5d": "5D", "1wk": "7D", "1mo": "30D"}
    try:
        return pd.Timedelta(aliases.get(interval.lower(), interval))
    except (ValueError, TypeError):
        return None


def market_quality_report(
    frame: pd.DataFrame,
    ticker: str,
    interval: str,
    stale_after_intervals: float = 2.5,
    max_gap_examples: int = 100,
) -> dict[str, Any]:
    """Report coverage, gaps, stale data, and robust return outlier candidates."""
    data, audit = clean_market_frame(frame)
    report: dict[str, Any] = {
        "ticker": ticker,
        "interval": interval,
        "audit": audit,
        "row_count": len(data),
        "first_timestamp": data.index.min().isoformat() if len(data) else None,
        "last_timestamp": data.index.max().isoformat() if len(data) else None,
        "missing_values": {column: int(data[column].isna().sum()) for column in data.columns},
        "missing_intervals": [],
        "missing_interval_count": 0,
        "stale": False,
        "stale_after_intervals": stale_after_intervals,
        "outlier_candidates": [],
        "notes": [],
    }
    if data.empty:
        report["notes"].append("No valid market rows available.")
        return report

    delta = _interval_delta(interval)
    if delta is None:
        report["notes"].append(f"Unsupported interval '{interval}'; gap detection skipped.")
    elif len(data) > 1:
        diffs = data.index.to_series().diff()
        gaps = diffs[diffs > delta * 1.5]
        missing = []
        for timestamp, gap in gaps.items():
            count = max(int(round(gap / delta)) - 1, 0)
            missing.extend((timestamp - delta * step).isoformat() for step in range(count, 0, -1))
            if len(missing) >= max_gap_examples:
                break
        report["missing_intervals"] = missing[:max_gap_examples]
        report["missing_interval_count"] = sum(max(int(round(gap / delta)) - 1, 0) for gap in gaps)

    if delta is not None:
        age = pd.Timestamp.now(tz="UTC") - data.index.max()
        report["age_seconds"] = max(age.total_seconds(), 0.0)
        report["stale"] = age > delta * stale_after_intervals

    returns = data["close"].pct_change().dropna()
    if len(returns) >= 8:
        median = float(returns.median())
        mad = float((returns - median).abs().median())
        if mad > 0:
            candidates = returns[(returns - median).abs() > 10 * 1.4826 * mad]
            report["outlier_candidates"] = [
                {"timestamp": timestamp.isoformat(), "return": float(value)}
                for timestamp, value in candidates.head(100).items()
            ]
    if report["outlier_candidates"]:
        report["notes"].append("Large returns are flagged for review, not removed; they may be genuine market events.")
    return report
