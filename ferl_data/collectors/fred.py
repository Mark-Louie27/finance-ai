"""FRED economic time-series collector."""

from __future__ import annotations

import os
from urllib.parse import urlencode

from .http import get_json
from ..validation import utc_now_iso


def collect_fred_series(
    series_id: str, api_key: str | None = None, observation_start: str | None = None,
    observation_end: str | None = None,
) -> list[dict]:
    key = api_key or os.getenv("FRED_API_KEY")
    if not key:
        raise ValueError("FRED_API_KEY is required. Set it as an environment variable.")
    if not series_id or not series_id.strip():
        raise ValueError("series_id is required")
    params = {"series_id": series_id, "api_key": key, "file_type": "json", "sort_order": "asc"}
    if observation_start:
        params["observation_start"] = observation_start
    if observation_end:
        params["observation_end"] = observation_end
    payload = get_json("https://api.stlouisfed.org/fred/series/observations?" + urlencode(params))
    collected_at = utc_now_iso()
    records = []
    for observation in payload.get("observations", []):
        raw_value = observation.get("value")
        if raw_value in (None, "."):
            continue
        records.append({
            "source": "fred",
            "series_id": series_id,
            "country_code": "US",
            "observation_date": observation["date"],
            "value": float(raw_value),
            "unit": None,
            "collected_at": collected_at,
        })
    return records
