# FERL Data Foundation 1.0

FERL Data Foundation provides a small provider-neutral ingestion layer for market prices, macroeconomic observations, and financial news. It is deliberately local-first: SQLite is the initial store, while the repository can migrate to PostgreSQL/TimescaleDB when concurrent workloads and data volume justify it.

## Providers

| Provider | Dataset | Authentication |
| --- | --- | --- |
| Yahoo Finance via yfinance | Historical OHLCV | No API key; unofficial interface, subject to provider terms |
| FRED | US economic time series | Free API key in `FRED_API_KEY` |
| World Bank Indicators API | Country-level annual indicators | No API key |
| GDELT DOC 2.0 | News article metadata | No API key |

This release stores news metadata (headline, URL, publication timestamp, language, domain, source country), not article bodies. It does not infer article sentiment.

## Installation

```bash
python -m pip install -r requirements.txt
```

Set the FRED key only if using FRED:

PowerShell:
```powershell
$env:FRED_API_KEY = "your_fred_api_key"
```

macOS/Linux:
```bash
export FRED_API_KEY="your_fred_api_key"
```

Do not commit API keys. The collector reads the key from the environment; no secret is needed for Yahoo, World Bank, or GDELT.

## Usage

All commands run from the repository root. The default database is `data/ferl_market.sqlite3`, which is ignored by Git.

Market OHLCV:
```bash
python collect_data.py market --ticker BTC-USD --period 1y --interval 1d
python collect_data.py market --ticker EURUSD=X --period 730d --interval 1h
python collect_data.py market --ticker GC=F --period 2y --interval 1d
```

FRED:
```bash
python collect_data.py fred --series-id CPIAUCSL --start 2010-01-01
python collect_data.py fred --series-id DGS10 --start 2010-01-01
```

World Bank:
```bash
python collect_data.py world-bank --indicator NY.GDP.MKTP.CD --country US --start-year 2000
python collect_data.py world-bank --indicator FP.CPI.TOTL.ZG --country JPN --start-year 2000
```

GDELT:
```bash
python collect_data.py news --query '"Federal Reserve" OR inflation OR gold' --timespan 1d --max-records 100
```

Use `--db path/to/file.sqlite3` before the subcommand to select another database.

## Storage contract

- `market_bars`: source, ticker, interval, UTC timestamp, OHLCV, collection timestamp.
- `economic_observations`: source, series ID, country, observation date, value, unit, collection timestamp.
- `news_articles`: source, URL, title, UTC publication timestamp, language, domain, source country, collection timestamp.
- `ingestion_runs`: source, dataset, start/end timestamps, record counts, status, and error details.
- `raw_provider_snapshots`: source, dataset key, collection timestamp, SHA-256, and structured JSON collector-output snapshot.

Raw snapshots are written before normalized validation/upserts and linked to the ingestion-run details by hash. Identical writes for the same source, dataset, timestamp, and hash are deduplicated; later collection attempts are retained separately. This is an append-only application workflow, not tamper-proof storage. Back up the SQLite database and use external immutable/object-lock storage if stronger retention guarantees are required.

Important boundary: the archive stores FERL's structured collector output. It is not a byte-for-byte archive of original HTTP response bodies/headers, and some provider adapters may already transform their responses. Provider-native wire-response capture is a later enhancement.

Natural keys make normalized records idempotent. Re-downloading an observation updates its normalized value and collection timestamp rather than creating duplicate rows; the separate raw snapshot preserves the collected version for audit.

## Data integrity and limitations

- Market timestamps must be timezone-aware and are normalized to UTC. Naive timestamps are rejected rather than assigned an assumed timezone.
- OHLC prices must be finite, positive, and internally consistent. Duplicate bars are collapsed by timestamp.
- FRED missing values (represented by a period) and World Bank null values are skipped.
- GDELT's `seendate` is used as the provider's article-seen timestamp; it should not be treated as a guaranteed original publication timestamp.
- Yahoo Finance's yfinance package is an unofficial interface; check terms, coverage, rate limits, and symbol availability. For production/live feeds, use a licensed provider.
- API limits, market coverage, historical depth, and redistribution rights vary by provider.
- Collection is currently manual/CLI-driven. Scheduling, retries with backoff, provider health monitoring, exact HTTP response archiving, point-in-time macro vintages, and sentiment analysis are future phases.
- Data collection does not imply predictive value. Validate any feature using time-aware out-of-sample tests and point-in-time availability rules.

## Tests

```bash
pytest -q
```

## Bulk collection and training from the local store

```bash
python collect_universe.py --markets
python data_status.py
python train_from_data.py --ticker EURUSD=X --interval 1h --test-size 500
python train_from_data.py --ticker BTC-USD --interval 1h --test-size 500
```

Set `FRED_API_KEY` before using `python collect_universe.py --all` to include FRED macro series. World Bank and GDELT collection are included in the bulk collector. The bulk collector continues after an individual provider/ticker failure and reports a non-zero exit code if any task fails. It is safe to rerun: normalized observations are upserted using their natural keys, while each run's collector output is archived.

The training command loads the selected provider/ticker/interval series, converts timestamps to Asia/Manila for the existing session features, builds indicators, creates triple-barrier labels, runs the existing purged walk-forward stacked-ensemble evaluation, backtests the final fold, and saves model/metadata/fold-score/feature artifacts. Use `--no-charts` for a faster run.

### Training safety boundary

The initial training-from-store command uses market OHLCV only. FRED, World Bank, and GDELT records are collected and stored, but are not yet joined to candle rows as model features. This is intentional: macro observations need release timestamps and revision/vintage handling, and news needs reliable publication/event timestamps. Joining either by observation date alone can leak information that was not yet public at the forecast time.

Inspect fold metrics and realistic backtest costs; an ML score is not evidence of a tradable edge. Yahoo Finance data availability and licensing restrictions also apply.
