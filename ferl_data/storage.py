"""SQLite persistence for FERL market, economic, news, and raw snapshots."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .validation import validate_economic_observation, validate_news_article


class FERLDataStore:
    """Small local store; designed to be replaceable by PostgreSQL later."""

    def __init__(self, database_path: str | Path = "data/ferl_market.sqlite3") -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS market_bars (
                    source TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    interval TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL,
                    collected_at TEXT NOT NULL,
                    PRIMARY KEY (source, ticker, interval, timestamp)
                );
                CREATE INDEX IF NOT EXISTS idx_market_ticker_time
                    ON market_bars(ticker, interval, timestamp);
                CREATE TABLE IF NOT EXISTS economic_observations (
                    source TEXT NOT NULL,
                    series_id TEXT NOT NULL,
                    country_code TEXT NOT NULL DEFAULT '',
                    observation_date TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT,
                    collected_at TEXT NOT NULL,
                    PRIMARY KEY (source, series_id, country_code, observation_date)
                );
                CREATE TABLE IF NOT EXISTS news_articles (
                    source TEXT NOT NULL,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    language TEXT,
                    domain TEXT,
                    source_country TEXT,
                    collected_at TEXT NOT NULL,
                    PRIMARY KEY (source, url)
                );
                CREATE INDEX IF NOT EXISTS idx_news_published_at
                    ON news_articles(published_at);
                CREATE TABLE IF NOT EXISTS ingestion_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    records_received INTEGER NOT NULL DEFAULT 0,
                    records_saved INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    details TEXT
                );
                CREATE TABLE IF NOT EXISTS raw_provider_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    collected_at TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    UNIQUE(source, dataset, collected_at, payload_sha256)
                );
                CREATE INDEX IF NOT EXISTS idx_raw_snapshots_source_dataset
                    ON raw_provider_snapshots(source, dataset, collected_at);
            """)

    def save_raw_snapshot(
        self, source: str, dataset: str, collected_at: str, records: Any
    ) -> str:
        """Append a deterministic collector-output snapshot and return its SHA-256.

        This preserves the data returned by FERL's collector before normalized
        database validation/upserts. It is not a byte-for-byte HTTP response archive.
        """
        payload = json.dumps(
            records, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO raw_provider_snapshots
                (source, dataset, collected_at, payload_sha256, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source, dataset, collected_at, digest, payload),
            )
        return digest

    def save_market_bars(self, records: Iterable[dict[str, Any]]) -> int:
        rows = [(
            str(row["source"]), str(row["ticker"]), str(row["interval"]),
            str(row["timestamp"]), float(row["open"]), float(row["high"]),
            float(row["low"]), float(row["close"]),
            None if row.get("volume") is None else float(row["volume"]),
            str(row["collected_at"]),
        ) for row in records]
        if not rows:
            return 0
        with self._connect() as connection:
            connection.executemany("""
                INSERT INTO market_bars
                (source, ticker, interval, timestamp, open, high, low, close, volume, collected_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, ticker, interval, timestamp) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, volume=excluded.volume,
                    collected_at=excluded.collected_at
            """, rows)
        return len(rows)

    def save_economic_observations(self, records: Iterable[dict[str, Any]]) -> int:
        normalized = [validate_economic_observation(record) for record in records]
        rows = [(
            row["source"], row["series_id"], row.get("country_code") or "",
            row["observation_date"], row["value"], row.get("unit"), row["collected_at"],
        ) for row in normalized]
        if not rows:
            return 0
        with self._connect() as connection:
            connection.executemany("""
                INSERT INTO economic_observations
                (source, series_id, country_code, observation_date, value, unit, collected_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, series_id, country_code, observation_date) DO UPDATE SET
                    value=excluded.value, unit=excluded.unit, collected_at=excluded.collected_at
            """, rows)
        return len(rows)

    def save_news_articles(self, records: Iterable[dict[str, Any]]) -> int:
        normalized = [validate_news_article(record) for record in records]
        rows = [(
            row["source"], row["url"], row["title"], row["published_at"],
            row.get("language"), row.get("domain"), row.get("source_country"),
            row["collected_at"],
        ) for row in normalized]
        if not rows:
            return 0
        with self._connect() as connection:
            connection.executemany("""
                INSERT INTO news_articles
                (source, url, title, published_at, language, domain, source_country, collected_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, url) DO UPDATE SET
                    title=excluded.title, published_at=excluded.published_at,
                    language=excluded.language, domain=excluded.domain,
                    source_country=excluded.source_country, collected_at=excluded.collected_at
            """, rows)
        return len(rows)

    def record_ingestion(
        self, source: str, dataset: str, started_at: str, completed_at: str,
        received: int, saved: int, status: str = "success", details: dict[str, Any] | None = None,
    ) -> int:
        with self._connect() as connection:
            cursor = connection.execute("""
                INSERT INTO ingestion_runs
                (source, dataset, started_at, completed_at, records_received, records_saved, status, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (source, dataset, started_at, completed_at, received, saved, status,
                  json.dumps(details or {}, sort_keys=True)))
            return int(cursor.lastrowid)

    def load_market_bars(
        self, ticker: str, interval: str, source: str = "yahoo_finance"
    ):
        """Load one ordered OHLCV series with a UTC-aware DatetimeIndex."""
        import pandas as pd

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT timestamp, open, high, low, close, volume
                FROM market_bars
                WHERE ticker = ? AND interval = ? AND source = ?
                ORDER BY timestamp ASC
                """,
                (ticker, interval, source),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        frame = pd.DataFrame([dict(row) for row in rows])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
        frame = frame.set_index("timestamp").sort_index()
        if frame.index.has_duplicates:
            raise ValueError(f"Stored market bars contain duplicate timestamps for {ticker}/{interval}.")
        return frame

    def market_dataset_summary(self) -> list[dict[str, Any]]:
        """Return coverage metadata for each stored provider/ticker/interval."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source, ticker, interval, COUNT(*) AS rows,
                       MIN(timestamp) AS first_timestamp,
                       MAX(timestamp) AS last_timestamp
                FROM market_bars
                GROUP BY source, ticker, interval
                ORDER BY ticker, interval, source
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._connect() as connection:
            return {
                table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in (
                    "market_bars", "economic_observations", "news_articles",
                    "ingestion_runs", "raw_provider_snapshots",
                )
            }
