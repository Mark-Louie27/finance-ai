"""Yahoo Finance market-history collector (via the yfinance package)."""

from __future__ import annotations

import pandas as pd

from ..validation import normalize_market_frame


def collect_yahoo_history(
    ticker: str, period: str = "1y", interval: str = "1d"
) -> pd.DataFrame:
    """Fetch Yahoo history and return canonical FERL OHLCV rows.

    yfinance is an unofficial Yahoo Finance interface. Respect Yahoo's terms
    and data-use restrictions; this collector is intended for research use.
    """
    if not ticker or not ticker.strip():
        raise ValueError("ticker is required")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install project requirements to use the Yahoo collector.") from exc

    history = yf.Ticker(ticker).history(
        period=period, interval=interval, auto_adjust=False, actions=False
    )
    if history is None or history.empty:
        return normalize_market_frame(pd.DataFrame(), ticker, interval, "yahoo_finance")
    return normalize_market_frame(history, ticker, interval, "yahoo_finance")
