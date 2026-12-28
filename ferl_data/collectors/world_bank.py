"""World Bank Indicators API collector."""

from __future__ import annotations

from urllib.parse import quote

from .http import get_json
from ..validation import utc_now_iso


def collect_world_bank_indicator(
    indicator: str, country: str = "US", start_year: int | None = None,
    end_year: int | None = None, per_page: int = 1000,
) -> list[dict]:
    if not indicator or not indicator.strip():
        raise ValueError("indicator is required")
    if not country or not country.strip():
        raise ValueError("country is required")
    if not 1 <= per_page <= 1000:
        raise ValueError("per_page must be between 1 and 1000")

    url = f"https://api.worldbank.org/v2/country/{quote(country)}/indicator/{quote(indicator)}"
    params = {"format": "json", "per_page": per_page}
    if start_year is not None:
        params["date"] = f"{int(start_year)}:{int(end_year if end_year is not None else start_year)}"

    query = "&".join(f"{key}={value}" for key, value in params.items())
    first = get_json(f"{url}?{query}")
    if not isinstance(first, list) or len(first) < 2:
        raise RuntimeError("World Bank returned an unexpected response format.")
    metadata, observations = first[0], first[1] or []
    collected_at = utc_now_iso()
    records = []
    for item in observations:
        if item.get("value") is None:
            continue
        country_info = item.get("country") or {}
        records.append({
            "source": "world_bank",
            "series_id": indicator,
            "country_code": (item.get("countryiso3code") or country_info.get("id") or country).upper(),
            "observation_date": f"{item['date']}-01-01",
            "value": float(item["value"]),
            "unit": None,
            "collected_at": collected_at,
        })

    total_pages = int(metadata.get("pages", 1) or 1)
    for page in range(2, total_pages + 1):
        page_data = get_json(f"{url}?{query}&page={page}")
        if not isinstance(page_data, list) or len(page_data) < 2:
            continue
        for item in page_data[1] or []:
            if item.get("value") is None:
                continue
            country_info = item.get("country") or {}
            records.append({
                "source": "world_bank",
                "series_id": indicator,
                "country_code": (item.get("countryiso3code") or country_info.get("id") or country).upper(),
                "observation_date": f"{item['date']}-01-01",
                "value": float(item["value"]),
                "unit": None,
                "collected_at": collected_at,
            })
    return records
