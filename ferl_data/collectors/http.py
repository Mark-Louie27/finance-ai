"""Minimal JSON HTTP helper using only the Python standard library."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def get_json(url: str, timeout: int = 30):
    request = Request(url, headers={"User-Agent": "FERL/1.0 (financial research data client)"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Data provider returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach data provider: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Data provider returned invalid JSON.") from exc
