# FERL Data Quality Foundation

This layer runs after ingestion and before feature engineering/training.

## Conservative cleaning rules

- Require timezone-aware market timestamps; normalize them to UTC.
- Sort records chronologically and keep the last copy of duplicate timestamps.
- Remove rows with missing/non-numeric/non-finite/non-positive OHLC prices.
- Remove rows with impossible OHLC relationships.
- Convert invalid or negative volume values to missing; do not discard an otherwise valid price bar.
- Detect gaps relative to the requested interval.
- Flag statistically unusual close-to-close returns for review. Never automatically delete a price spike: it may represent a genuine market event.
- Report stale data using a configurable multiple of the bar interval.

The current source database is the normalized ingestion store. The cleaning command creates separate CSV and JSON outputs; it does not overwrite stored records.

## Run

```bash
python collect_universe.py --markets
python data_status.py
python clean_market_data.py --ticker XAUUSD=X --interval 1h
python clean_market_data.py --ticker EURUSD=X --interval 1h
python clean_market_data.py --ticker BTC-USD --interval 1h
```

Outputs are written under `data/quality/` by default:

- `*_clean.csv`: cleaned market series.
- `*_quality.json`: quality diagnostics and cleaning audit.

Use `--db` and `--output-dir` to select alternate paths.

## Important limitations

- Gap detection is a simple interval-based check. Forex and exchange-traded instruments have legitimate market closures; interpret weekend/session gaps using each instrument's trading calendar before treating them as missing data.
- Outlier detection is a review aid, not proof of bad data.
- The current database does not yet preserve provider-native raw payloads. Keep original downloaded files separately if you need exact provider-response replay; a dedicated immutable raw archive is a follow-up.
- This command does not train a model or claim that collected data is predictive or profitable.
