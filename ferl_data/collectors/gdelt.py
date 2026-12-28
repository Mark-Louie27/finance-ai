"""GDELT DOC 2.0 article-list collector."""

from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlencode

from .http import get_json
from ..validation import utc_now_iso


def collect_gdelt_articles(query: str, timespan: str = "1d", max_records: int = 100) -> list[dict]:
    if not query or not query.strip():
        raise ValueError("query is required")
    if not 1 <= max_records <= 250:
        raise ValueError("max_records must be between 1 and 250")
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "timespan": timespan,
        "maxrecords": max_records,
        "sort": "HybridRel",
    }
    payload = get_json("https://api.gdeltproject.org/api/v2/doc/doc?" + urlencode(params))
    collected_at = utc_now_iso()
    records = []
    for article in payload.get("articles", []):
        raw_date = article.get("seendate")
        if not raw_date:
            continue
        try:
            published_at = datetime.strptime(raw_date, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            continue
        url = article.get("url")
        title = article.get("title")
        if not url or not title:
            continue
        records.append({
            "source": "gdelt",
            "url": url,
            "title": title,
            "published_at": published_at,
            "language": article.get("language"),
            "domain": article.get("domain"),
            "source_country": article.get("sourcecountry"),
            "collected_at": collected_at,
        })
    return records
