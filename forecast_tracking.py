"""Persistent, triple-barrier-aligned forecast ledger for Project FERL."""
from __future__ import annotations

import math
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_STORE = os.path.join("data", "forecast_history.sqlite3")


def _utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return ts.tz_convert("UTC")


def _connect(store_path: str) -> sqlite3.Connection:
    path = Path(store_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("""
        CREATE TABLE IF NOT EXISTS forecasts (
            forecast_id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            model_version TEXT NOT NULL,
            forecast_at TEXT NOT NULL,
            horizon_bars INTEGER NOT NULL,
            interval TEXT NOT NULL,
            reference_price REAL NOT NULL,
            probability_up REAL NOT NULL,
            stop_dist_pct REAL NOT NULL,
            tp_dist_pct REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            resolved_at TEXT,
            actual_price REAL,
            actual_return REAL,
            outcome_label INTEGER,
            barrier_touched TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(ticker, model_version, forecast_at, horizon_bars, interval)
        )
    """)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_forecasts_pending "
        "ON forecasts(ticker, interval, status, forecast_at)"
    )
    return connection


@contextmanager
def _database(store_path: str):
    connection = _connect(store_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def horizon_duration(horizon_bars: int, interval: str) -> pd.Timedelta:
    """Convert a positive bar horizon and market interval into elapsed time."""
    if not isinstance(horizon_bars, int) or isinstance(horizon_bars, bool) or horizon_bars < 1:
        raise ValueError("horizon_bars must be a positive integer")
    units = {"m": "minutes", "h": "hours", "d": "days"}
    if not isinstance(interval, str) or len(interval) < 2 or interval[-1] not in units:
        raise ValueError(f"unsupported market interval: {interval!r}")
    try:
        amount = int(interval[:-1])
    except ValueError as exc:
        raise ValueError(f"unsupported market interval: {interval!r}") from exc
    if amount < 1:
        raise ValueError(f"unsupported market interval: {interval!r}")
    return pd.Timedelta(amount * horizon_bars, unit=units[interval[-1]])


def record_forecast(
    ticker: str,
    forecast_at,
    horizon_bars: int,
    interval: str,
    probability_up: float,
    reference_price: float,
    stop_dist_pct: float,
    tp_dist_pct: float,
    model_version: str = "unknown",
    store_path: str = DEFAULT_STORE,
) -> str:
    """Persist one forecast and its ex-ante barrier distances.

    Probability class 1 means the upper triple barrier is reached (or the
    vertical-barrier close is positive), matching labeling.py. Duplicate
    signal-generation runs for the same candle/model/horizon are idempotent.
    """
    if not ticker or not model_version:
        raise ValueError("ticker and model_version must be non-empty")
    probability_up = float(probability_up)
    reference_price = float(reference_price)
    stop_dist_pct = float(stop_dist_pct)
    tp_dist_pct = float(tp_dist_pct)
    if not math.isfinite(probability_up) or not 0 <= probability_up <= 1:
        raise ValueError("probability_up must be finite and between 0 and 1")
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")
    if not math.isfinite(stop_dist_pct) or not 0 < stop_dist_pct < 1:
        raise ValueError("stop_dist_pct must be finite and between 0 and 1")
    if not math.isfinite(tp_dist_pct) or not 0 < tp_dist_pct:
        raise ValueError("tp_dist_pct must be finite and positive")

    start = _utc_timestamp(forecast_at)
    if not isinstance(horizon_bars, int) or isinstance(horizon_bars, bool) or horizon_bars < 1:
        raise ValueError("horizon_bars must be a positive integer")
    if not isinstance(interval, str) or not interval:
        raise ValueError("interval must be a non-empty market interval")
    forecast_id = str(uuid.uuid4())

    with _database(store_path) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO forecasts (
                forecast_id, ticker, model_version, forecast_at,
                horizon_bars, interval, reference_price, probability_up,
                stop_dist_pct, tp_dist_pct, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                forecast_id, ticker, model_version, start.isoformat(),
                horizon_bars, interval, reference_price, probability_up,
                stop_dist_pct, tp_dist_pct,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        row = connection.execute(
            """SELECT forecast_id FROM forecasts
               WHERE ticker=? AND model_version=? AND forecast_at=?
                 AND horizon_bars=? AND interval=?""",
            (ticker, model_version, start.isoformat(), horizon_bars, interval),
        ).fetchone()
        return row["forecast_id"]


def resolve_due_forecasts(
    ticker: str,
    price_df: pd.DataFrame,
    interval: str,
    as_of=None,
    store_path: str = DEFAULT_STORE,
) -> int:
    """Resolve after the configured number of future bars, matching labeling.py.

    Bar-count horizons are essential for session-based markets: eight FX bars
    can span a weekend, so wall-clock arithmetic would misalign the label.
    """
    required = {"open", "high", "low", "close"}
    missing = required.difference(price_df.columns)
    if missing:
        raise ValueError(f"price_df is missing OHLC columns: {sorted(missing)}")
    if not isinstance(price_df.index, pd.DatetimeIndex):
        raise ValueError("price_df must have a DatetimeIndex")
    if price_df.index.tz is None:
        raise ValueError("price_df index must be timezone-aware")
    if not price_df.index.is_monotonic_increasing or price_df.index.has_duplicates:
        raise ValueError("price_df index must be sorted and unique")
    ohlc = price_df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(ohlc).all() or (ohlc <= 0).any():
        raise ValueError("OHLC prices must be finite and positive")
    opens, highs, lows, closes = ohlc.T

    index = price_df.index.tz_convert("UTC")
    cutoff = _utc_timestamp(as_of) if as_of is not None else index.max()
    resolved = 0
    with _database(store_path) as connection:
        pending = connection.execute(
            """SELECT forecast_id, forecast_at, horizon_bars, interval,
                      reference_price, stop_dist_pct, tp_dist_pct
               FROM forecasts
               WHERE ticker=? AND interval=? AND status='pending'
               ORDER BY forecast_at""",
            (ticker, interval),
        ).fetchall()

        for forecast in pending:
            start = _utc_timestamp(forecast["forecast_at"])
            source_pos = int(index.searchsorted(start, side="left"))
            if source_pos >= len(index) or index[source_pos] != start:
                # Do not guess the source candle if the caller supplied a
                # truncated or differently sampled history window.
                continue
            start_pos = source_pos + 1
            end_pos = source_pos + int(forecast["horizon_bars"])
            if end_pos >= len(index) or index[end_pos] > cutoff:
                continue

            reference = float(forecast["reference_price"])
            upper = reference * (1 + float(forecast["tp_dist_pct"]))
            lower = reference * (1 - float(forecast["stop_dist_pct"]))
            outcome = None
            barrier_touched = "vertical"
            exit_price = float(closes[end_pos])
            resolution_pos = end_pos

            for j in range(start_pos, end_pos + 1):
                if opens[j] >= upper:
                    outcome, barrier_touched, exit_price = 1, "upper", float(opens[j])
                    resolution_pos = j
                    break
                if opens[j] <= lower:
                    outcome, barrier_touched, exit_price = 0, "lower", float(opens[j])
                    resolution_pos = j
                    break
                hit_upper = highs[j] >= upper
                hit_lower = lows[j] <= lower
                if hit_upper and hit_lower:
                    outcome, barrier_touched = 0, "both_stop_first"
                    exit_price = min(float(opens[j]), lower)
                    resolution_pos = j
                    break
                if hit_lower:
                    outcome, barrier_touched = 0, "lower"
                    exit_price = min(float(opens[j]), lower)
                    resolution_pos = j
                    break
                if hit_upper:
                    outcome, barrier_touched = 1, "upper"
                    exit_price = max(float(opens[j]), upper)
                    resolution_pos = j
                    break
            if outcome is None:
                outcome = int(closes[end_pos] > reference)

            actual_return = exit_price / reference - 1
            cursor = connection.execute(
                """UPDATE forecasts
                   SET status='resolved', resolved_at=?, actual_price=?,
                       actual_return=?, outcome_label=?, barrier_touched=?
                   WHERE forecast_id=? AND status='pending'""",
                (
                    index[resolution_pos].isoformat(), exit_price, actual_return,
                    outcome, barrier_touched, forecast["forecast_id"],
                ),
            )
            resolved += cursor.rowcount
    return resolved


def evaluate_forecasts(
    ticker: str | None = None,
    model_version: str | None = None,
    store_path: str = DEFAULT_STORE,
) -> dict:
    """Return metrics against the same binary target definition as labeling.py."""
    clauses = ["status='resolved'"]
    params = []
    if ticker is not None:
        clauses.append("ticker=?")
        params.append(ticker)
    if model_version is not None:
        clauses.append("model_version=?")
        params.append(model_version)

    with _database(store_path) as connection:
        rows = connection.execute(
            "SELECT probability_up, outcome_label, actual_return, barrier_touched "
            "FROM forecasts WHERE " + " AND ".join(clauses),
            params,
        ).fetchall()

    if not rows:
        return {
            "n_resolved": 0, "classification_accuracy": None,
            "brier_score": None, "log_loss": None,
            "mean_actual_return": None, "barrier_counts": {},
        }

    probabilities = np.asarray([row["probability_up"] for row in rows], dtype=float)
    actual = np.asarray([row["outcome_label"] for row in rows], dtype=int)
    safe = np.clip(probabilities, 1e-7, 1 - 1e-7)
    predicted = probabilities >= 0.5
    returns = np.asarray([row["actual_return"] for row in rows], dtype=float)
    barrier_counts = {}
    for row in rows:
        name = row["barrier_touched"]
        barrier_counts[name] = barrier_counts.get(name, 0) + 1
    return {
        "n_resolved": len(rows),
        "classification_accuracy": float(np.mean(predicted == actual)),
        "brier_score": float(np.mean((probabilities - actual) ** 2)),
        "log_loss": float(-np.mean(actual * np.log(safe) + (1 - actual) * np.log(1 - safe))),
        "mean_actual_return": float(np.mean(returns)),
        "barrier_counts": barrier_counts,
    }
