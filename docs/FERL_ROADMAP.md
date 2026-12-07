# FERL Development Roadmap

FERL is an integrated financial intelligence platform spanning market forecasting, trading research, and macroeconomic analysis.

## Delivery principles

- Work on ferl/* development branches; merge through pull requests.
- Keep market data, forecasts, realized outcomes, and model versions traceable.
- Prevent look-ahead leakage in training, backtesting, and live forecast evaluation.
- Compare models with simple baselines; do not equate classification scores with profitability.
- Add data providers behind normalized interfaces with source and timestamp metadata.

## Milestones

| Stage | Scope | Acceptance criteria |
|---|---|---|
| 1. Research integrity | Next-bar execution, costs, OHLC validation | Regression tests; repeatable out-of-sample results |
| 2. Forecast evaluation | Persistent ledger, delayed resolution, calibration metrics | Idempotent records; no early resolution; Brier/log loss and classification accuracy |
| 3. Validation quality | Expanding walk-forward evaluation, purging/embargo review, baseline comparison | No future leakage; fold-level and aggregate reports |
| 4. Forecast calibration | Reliability bins and calibration curves, fitted only on prior validation data | Out-of-sample calibration report by asset/horizon |
| 5. Market data foundation | Normalized OHLCV schema, provider adapters, freshness and gap checks | UTC timestamps, duplicate/gap detection, provenance |
| 6. Macro intelligence | Rates, inflation, labor, GDP, central-bank and economic-calendar data | Release timestamps, revisions/vintages, source citations |
| 7. News intelligence | Ingestion, deduplication, entity/asset mapping, sentiment and event tags | Timestamp-aware event store; no future article leakage |
| 8. Regime and scenario engine | Volatility/trend regimes, correlations and macro scenarios | Stable regimes and documented assumptions |
| 9. Portfolio research | Exposure, correlation, drawdown, stress tests and sizing | Costs and risk limits included; paper validation first |
| 10. Platformization | API, database, scheduler, dashboard and monitoring | Reproducible deployment, health checks and audit logs |

## Current implementation sequence

1. Forecast ledger and delayed evaluation (implemented in this branch).
2. Signal-generation integration with closed-candle checks (implemented).
3. CLI evaluation/report workflow (implemented as evaluate_forecasts.py).
4. Review training/backtest splits and benchmark naive baselines.
5. Add calibration diagnostics and per-horizon reporting.
6. Expand macro and news ingestion after the data contracts are stable.

Run the evaluator with:
- python evaluate_forecasts.py
- python evaluate_forecasts.py --ticker XAUUSD=X
- python evaluate_forecasts.py --ticker BTC-USD --model-version <trained_at-value>

## Current limitations

The forecast ledger stores the model version, source candle timestamp, horizon, reference close, and ex-ante stop/take-profit distances. It resolves only after the vertical horizon is available, applies the same opening-gap and ambiguous intrabar rules as labeling.py, and evaluates against the matching binary triple-barrier target. Forecast generation excludes the currently forming candle. The first implementation uses SQLite locally; multi-provider macro/news storage and production database migration remain later milestones.
