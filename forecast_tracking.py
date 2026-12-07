"""Persistent forecast ledger and out-of-sample evaluation for Project FERL."""
from __future__ import annotations

import math
import os
import sqlite3
import uuid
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
            target_at TEXT NOT NULL,
            horizon TEXT NOT NULL,
            reference_price REAL NOT NULL,
            probability_up REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            resolved_at TEXT,
            actual_price REAL,
            actual_return REAL,
            actual_direction TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(ticker, model_version, forecast_at, horizon)
        )
    """)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_forecasts_pending "
        "ON forecasts(ticker, status, target_at)"
    )
    return connection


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
    horizon,
    probability_up: float,
    reference_price: float,
    model_version: str = "unknown",
    store_path: str = DEFAULT_STORE,
) -> str:
    """Persist one forecast and return its stable ID.

    Duplicate runs for the same ticker/model/candle/horizon are idempotent.
    Horizon accepts a pandas Timedelta-compatible value such as '8h'.
    """
    if not ticker or not model_version:
        raise ValueError("ticker and model_version must be non-empty")
    probability_up = float(probability_up)
    reference_price = float(reference_price)
    if not math.isfinite(probability_up) or not 0 <= probability_up <= 1:
        raise ValueError("probability_up must be finite and between 0 and 1")
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")

    start = _utc_timestamp(forecast_at)
    duration = pd.Timedelta(horizon)
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError("horizon must be a positive duration")
    target = start + duration
    horizon_text = str(duration)
    forecast_id = str(uuid.uuid4())

    with _connect(store_path) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO forecasts (
                forecast_id, ticker, model_version, forecast_at, target_at,
                horizon, reference_price, probability_up, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                forecast_id, ticker, model_version, start.isoformat(),
                target.isoformat(), horizon_text, reference_price,
                probability_up, datetime.now(timezone.utc).isoformat(),
            ),
        )
        row = connection.execute(
            """SELECT forecast_id FROM forecasts
               WHERE ticker=? AND model_version=? AND forecast_at=? AND horizon=?""",
            (ticker, model_version, start.isoformat(), horizon_text),
        ).fetchone()
        return row["forecast_id"]


def resolve_due_forecasts(
    ticker: str,
    price_df: pd.DataFrame,
    as_of=None,
    store_path: str = DEFAULT_STORE,
) -> int:
    """Resolve due forecasts at the first observed close at/after target time."""
    if "close" not in price_df.columns:
        raise ValueError("price_df must contain a close column")
    if not isinstance(price_df.index, pd.DatetimeIndex):
        raise ValueError("price_df must have a DatetimeIndex")
    if price_df.index.tz is None:
        raise ValueError("price_df index must be timezone-aware")
    if not price_df.index.is_monotonic_increasing or price_df.index.has_duplicates:
        raise ValueError("price_df index must be sorted and unique")
    closes = price_df["close"].to_numpy(dtype=float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("close prices must be finite and positive")

    index = price_df.index.tz_convert("UTC")
    cutoff = _utc_timestamp(as_of) if as_of is not None else index.max()
    resolved = 0
    with _connect(store_path) as connection:
        pending = connection.execute(
            """SELECT forecast_id, target_at, reference_price
               FROM forecasts
               WHERE ticker=? AND status='pending' AND target_at<=?
               ORDER BY target_at""",
            (ticker, cutoff.isoformat()),
        ).fetchall()

        for forecast in pending:
            target = _utc_timestamp(forecast["target_at"])
            position = int(index.searchsorted(target, side="left"))
            if position >= len(index) or index[position] > cutoff:
                continue
            actual_price = float(closes[position])
            reference_price = float(forecast["reference_price"])
            actual_return = actual_price / reference_price - 1
            direction = "UP" if actual_return > 0 else "DOWN" if actual_return < 0 else "FLAT"
            cursor = connection.execute(
                """UPDATE forecasts
                   SET status='resolved', resolved_at=?, actual_price=?,
                       actual_return=?, actual_direction=?
                   WHERE forecast_id=? AND status='pending'""",
                (
                    index[position].isoformat(), actual_price, actual_return,
                    direction, forecast["forecast_id"],
                ),
            )
            resolved += cursor.rowcount
    return resolved


def evaluate_forecasts(
    ticker: str | None = None,
    model_version: str | None = None,
    store_path: str = DEFAULT_STORE,
) -> dict:
    """Return directional accuracy, Brier score and log loss for resolved rows.

    Flat outcomes are reported separately and excluded from binary metrics.
    """
    clauses = ["status='resolved'"]
    params = []
    if ticker is not None:
        clauses.append("ticker=?")
        params.append(ticker)
    if model_version is not None:
        clauses.append("model_version=?")
        params.append(model_version)

    with _connect(store_path) as connection:
        rows = connection.execute(
            "SELECT probability_up, actual_direction, actual_return "
            "FROM forecasts WHERE " + " AND ".join(clauses),
            params,
        ).fetchall()

    flat_count = sum(row["actual_direction"] == "FLAT" for row in rows)
    directional = [row for row in rows if row["actual_direction"] in ("UP", "DOWN")]
    if not directional:
        return {
            "n_resolved": len(rows), "n_directional": 0, "n_flat": flat_count,
            "directional_accuracy": None, "brier_score": None,
            "log_loss": None, "mean_actual_return": None,
        }

    probabilities = np.asarray([row["probability_up"] for row in directional], dtype=float)
    actual = np.asarray([row["actual_direction"] == "UP" for row in directional], dtype=int)
    safe = np.clip(probabilities, 1e-7, 1 - 1e-7)
    predicted = probabilities >= 0.5
    returns = np.asarray([row["actual_return"] for row in directional], dtype=float)
    return {
        "n_resolved": len(rows),
        "n_directional": len(directional),
        "n_flat": flat_count,
        "directional_accuracy": float(np.mean(predicted == actual)),
        "brier_score": float(np.mean((probabilities - actual) ** 2)),
        "log_loss": float(-np.mean(actual * np.log(safe) + (1 - actual) * np.log(1 - safe))),
        "mean_actual_return": float(np.mean(returns)),
    }
