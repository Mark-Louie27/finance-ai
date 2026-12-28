"""Canonical schemas and validation for FERL external data."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

MARKET_COLUMNS = ["ticker", "interval", "timestamp", "open", "high", "low", "close", "volume", "source", "collected_at"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError("Market timestamps must be timezone-aware; refusing to guess a timezone.")
    return timestamp.tz_convert("UTC")


def normalize_market_frame(frame: pd.DataFrame, ticker: str, interval: str, source: str) -> pd.DataFrame:
    """Convert provider OHLCV data into FERL's canonical UTC schema."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=MARKET_COLUMNS)
    data = frame.copy()

    if isinstance(data.columns, pd.MultiIndex):
        flattened = None
        required = {"open", "high", "low", "close"}
        for level in range(data.columns.nlevels):
            candidate = [str(value).strip().lower() for value in data.columns.get_level_values(level)]
            if required.issubset(set(candidate)):
                flattened = candidate
                break
        if flattened is None:
            raise ValueError("Could not identify OHLC columns in provider MultiIndex data.")
        data.columns = flattened
    else:
        data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]

    aliases = {"adj_close": "adjusted_close"}
    data = data.rename(columns=aliases)
    required = ["open", "high", "low", "close"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Market data is missing required columns: {', '.join(missing)}")

    for column in required + (["volume"] if "volume" in data.columns else []):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if "volume" not in data.columns:
        data["volume"] = np.nan

    timestamps = pd.DatetimeIndex([_utc_timestamp(value) for value in data.index])
    data.index = timestamps
    data = data.sort_index()
    data = data.loc[~data.index.duplicated(keep="last")]

    if data[required].isna().any().any():
        raise ValueError("Market OHLC data contains missing or non-numeric prices.")
    prices = data[required].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Market OHLC prices must be finite and greater than zero.")
    invalid = (
        (data["high"] < data[["open", "close", "low"]].max(axis=1))
        | (data["low"] > data[["open", "close", "high"]].min(axis=1))
        | (data["high"] < data["low"])
    )
    if invalid.any():
        raise ValueError("Market OHLC values violate high/low price consistency.")
    if data["volume"].notna().any():
        volume = data["volume"].dropna().to_numpy(dtype=float)
        if not np.isfinite(volume).all() or (volume < 0).any():
            raise ValueError("Volume must be finite and non-negative.")

    collected_at = utc_now_iso()
    result = pd.DataFrame({
        "ticker": ticker,
        "interval": interval,
        "timestamp": data.index,
        "open": data["open"].astype(float).to_numpy(),
        "high": data["high"].astype(float).to_numpy(),
        "low": data["low"].astype(float).to_numpy(),
        "close": data["close"].astype(float).to_numpy(),
        "volume": data["volume"].to_numpy(),
        "source": source,
        "collected_at": collected_at,
    })
    result["timestamp"] = result["timestamp"].map(lambda value: value.isoformat())
    return result[MARKET_COLUMNS]


def validate_economic_observation(record: dict[str, Any]) -> dict[str, Any]:
    required = ("source", "series_id", "observation_date", "value")
    missing = [key for key in required if record.get(key) is None]
    if missing:
        raise ValueError(f"Economic observation is missing: {', '.join(missing)}")
    date_value = pd.Timestamp(record["observation_date"])
    normalized_date = date_value.date().isoformat()
    value = float(record["value"])
    if not np.isfinite(value):
        raise ValueError("Economic observation value must be finite.")
    return {
        "source": str(record["source"]),
        "series_id": str(record["series_id"]),
        "country_code": record.get("country_code"),
        "observation_date": normalized_date,
        "value": value,
        "unit": record.get("unit"),
        "collected_at": record.get("collected_at") or utc_now_iso(),
    }


def validate_news_article(record: dict[str, Any]) -> dict[str, Any]:
    required = ("source", "url", "title", "published_at")
    missing = [key for key in required if not record.get(key)]
    if missing:
        raise ValueError(f"News article is missing: {', '.join(missing)}")
    published = pd.Timestamp(record["published_at"])
    if published.tzinfo is None:
        raise ValueError("News publication timestamps must include a timezone.")
    return {
        "source": str(record["source"]),
        "url": str(record["url"]),
        "title": str(record["title"]).strip(),
        "published_at": published.tz_convert("UTC").isoformat(),
        "language": record.get("language"),
        "domain": record.get("domain"),
        "source_country": record.get("source_country"),
        "collected_at": record.get("collected_at") or utc_now_iso(),
    }
