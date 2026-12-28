# Project Ferl

Trains a per-pair LightGBM direction-classifier over your SMC/PH-session
watchlist (forex majors + gold + top crypto), then scores today's bar into a
manual-review watchlist. No auto-execution — signals only.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Train (do this first, and re-run weekly/monthly to keep models fresh)

```bash
python train_all.py
```

Trains every ticker in `config.py:UNIVERSE`. Each pair gets:

- `models/{TICKER}_lgbm_v1.pkl` — the model
- `models/{TICKER}_lgbm_v1.meta.json` — features used, walk-forward AUC, backtest stats
- `data/{TICKER}_features.parquet` — the training data with all features
- `data/{TICKER}_fold_scores.csv` — per-fold accuracy/AUC
- `data/training_summary.csv` — one row per ticker, so you can see which pairs
  actually have predictive edge (AUC meaningfully > 0.5) vs which don't yet.

Train a subset only:

```bash
python train_all.py --tickers EURUSD=X BTC-USD
```

## 2. Generate today's signals

```bash
python generate_signals.py
```

Prints a ranked table (highest probability-up first) and saves the full
report to `signals/signals_{timestamp}.csv`. Columns include the model's
probability, RSI, EMA50 position, which PH session the bar falls in, and
whether a liquidity sweep just fired — enough context to cross-check against
your Pine Script indicators before deciding anything.

## Quant upgrade (v2)

Three additions on top of v1, in the order you asked for:

1. **Triple-barrier labeling** (`labeling.py`) — replaces "up after N bars?"
   with take-profit / stop-loss / time barriers sized off each pair's current
   volatility (EWMA of returns). Matches how you'd actually exit a trade, and
   fixes label-overlap leakage via `PurgedWalkForwardSplit`, which drops any
   training sample whose outcome window bleeds into the test period.
2. **Position sizing & risk** (`risk.py`) — every LONG/SHORT signal now comes
   with a stop price, target price, payoff ratio, half-Kelly conviction
   score, and a suggested size in base units, scaled to `ACCOUNT_EQUITY` and
   `RISK_PCT_PER_TRADE` in `config.py`. **Set `ACCOUNT_EQUITY` to your real
   balance before trusting the sizes.**
3. **Ensemble + feature selection** (`modeling.py`) — each pair now trains a
   LightGBM + Logistic Regression ensemble (averaged probabilities), with
   features pre-pruned to the top-K most important (via `FEATURE_TOP_K`) using
   only the earliest training fold, so selection itself can't leak future
   information.

`meta.json` per pair now also stores `avg_fold_auc_lgbm` /
`avg_fold_auc_logreg` / `avg_fold_auc_ensemble` and the full feature
importance ranking, so you can see whether the ensemble is actually adding
anything over either model alone for a given pair.

## Dashboard (web frontend)

A local dashboard at `webapp/` — charts your pairs with
[TradingView Lightweight Charts](https://github.com/tradingview/lightweight-charts),
toggling between your historical backtest (with entry/exit markers) and your
live paper trading position (entry/stop/target lines).

```bash
pip install -r requirements.txt   # now includes flask
python webapp/app.py              # run from the project ROOT, not from webapp/
```

Then open **http://127.0.0.1:5000**.

- **Backtest mode** — replays the exact test-window backtest from
  `backtests.py` (same window-alignment fix as the CLI), with gold "IN"
  markers and green/red "OUT" markers showing each trade's return, plus a
  stats card (return, drawdown, win rate, walk-forward AUC/F1).
- **Live mode** — recent candles plus your current open paper position from
  `paper_trading/portfolio.json`, with entry/stop/target drawn as price
  lines, and your 10 most recent closed paper trades.
- The strip under the top bar shows the PH session killzones (Asian/London/
  NY) from `config.py:SESSIONS_PH` with a marker for the current time, so you
  can eyeball whether a signal lines up with a session your SMC approach
  cares about.

This reuses your real backend code directly (`backtests.py`,
`portfolio.py`, `features.py`) — nothing here re-implements the pipeline, so
what you see on the chart is exactly what the CLI tools computed.

## Paper trading

Once you've trained models and reviewed the diagnostics, `paper_trade.py`
simulates trading them with zero real money at risk — a persistent virtual
portfolio that picks up where it left off each time you run it.

```bash
python paper_trade.py              # process every pair in UNIVERSE
python paper_trade.py --tickers EURUSD=X BTC-USD
python paper_trade.py --reset      # wipe state and start fresh
```

Each run:

1. For every **open** position, walks every OHLC bar since entry to check
   if the stop or target was actually touched — so even running this once a
   day gets you a realistic exit price/time, not just "wherever price
   happens to be when you next check."
2. For every **flat** ticker, asks the model for today's signal and opens a
   new paper position if it clears the threshold, sized via Kelly against
   your **current paper equity** (not the static `ACCOUNT_EQUITY` in
   `config.py`) — so compounding and drawdowns actually affect position size
   over time, same as real trading would.
3. Saves everything to `paper_trading/portfolio.json` — open positions,
   closed trade log with real P&L, and an equity curve.

**Run frequency:** daily is fine. Exits are checked bar-by-bar since entry,
not just at the moment you run the script, so you won't miss a stop/target
touch by running infrequently — you'll just react to new signals a bit
slower. No need for hourly cron jobs unless you want faster reactions.

**Before trusting any of this with real money:** paper trading validates
that your infrastructure works (does it open/close positions at the prices
it says it will, does sizing behave sensibly) — it does NOT prove the
underlying model has edge. Check `avg_fold_auc`/`avg_fold_f1` in `meta.json`
and the diagnostics from `diagnose.py` first; a model with no real signal
will "paper trade" without crashing just as easily as one that works.

## Automation: Telegram alerts + scheduled retraining

**One-time setup:**

1. Message `@BotFather` on Telegram → `/newbot` → follow prompts → copy the
   bot token.
2. Message your new bot anything, then visit
   `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser — find
   `"chat":{"id": ...}` in the response, that's your chat ID.
3. Copy `secrets_local.example.py` → `secrets_local.py`, fill in both
   values. **Add `secrets_local.py` to your `.gitignore`** — it's your real
   bot token, never share/commit it (this is why it's a separate file from
   `config.py`).

**What sends alerts automatically, once configured:**

- `generate_signals.py` — one Telegram message per LONG/SHORT signal found
- `paper_trade.py` — one message when a paper position opens, another when
  it closes (with real net P&L)
- `notify_weekly_summary.py` — one consolidated message after a retrain:
  AUC/F1 per pair (✅ ≥0.55, 〰️ 0.52-0.55, ❌ below), and how many pairs beat
  buy-and-hold in the backtest

If `secrets_local.py` isn't set up yet, every alert call just prints a
skip message and returns `False` — nothing crashes, alerts just don't send.

**Scheduled automation (Windows Task Scheduler):**

- `run_weekly_retrain.bat` — runs `train_all.py` → `backtest_all.py` →
  `notify_weekly_summary.py`, logs to `logs\train.log` / `logs\backtest.log`
- `run_daily_paper_trade.bat` — runs `paper_trade.py`, logs to
  `logs\paper_trade.log`

Set each one up as a Basic Task in Task Scheduler (weekly / daily trigger,
action = run the `.bat` file) — full instructions are in the comments at
the top of each `.bat` file.

## Lower timeframe entries + exit hysteresis fix

Two related additions after a real backtest (GBPUSD/EURUSD) showed a
concrete failure pattern: win rate far BELOW what AUC~0.50 alone should
produce (0-5.6% instead of ~50%), caused by trade whipsaw.

**Root cause:** exit used the SAME threshold as entry, so a probability
oscillating right around 0.55 caused constant open/close cycles, each
paying `fee+slippage` twice. Verified via synthetic test: a flickering
signal produced 108 trades / -15.04% under the old logic vs. **17 trades /
-1.95%** with the fix — 84% fewer trades, same underlying (lack of) edge.

**Fix — exit hysteresis** (`modeling.py`, `backtests.py`): position now
exits only once probability drops below `threshold - EXIT_THRESHOLD_BUFFER`
(default buffer 0.05), not the instant it dips back under threshold.
Requires genuine reversal, not noise. Tune via `--exit_buffer` on
`backtests.py`/`backtest_all.py`, or `EXIT_THRESHOLD_BUFFER` in `config.py`
for `train_all.py`/`train_ltf.py`.

**Lower timeframe universe** (`train_ltf.py`, `config.LTF_UNIVERSE`) — 15m
entry bars with a 1h higher-timeframe trend bias merged in
(`htf_ema_ratio`, `htf_above_ema50`, `htf_rsi_14`), matching the standard
SMC multi-timeframe structure: HTF gives directional context, LTF gives
entry timing. The merge uses `pd.merge_asof(..., direction="backward")` —
verified via direct lookahead test that each 15m bar only ever sees the
most recent COMPLETED 1h bar, never a future one.

```bash
python train_ltf.py                    # trains config.LTF_UNIVERSE (EURUSD, GBPUSD, BTC to start)
python train_ltf.py --tickers EURUSD=X
```

Saves under a `_ltf` filename tag (`models/EURUSD_X_ltf_lgbm_v1.pkl`) so it
never collides with your existing 1h models for the same ticker.

**Scope boundary — not yet wired up:** `generate_signals.py`,
`paper_trade.py`, and the web dashboard only know about the 1h universe
right now. `train_ltf.py` and its models are a standalone starting point —
extending the rest of the pipeline to also serve LTF signals is a
reasonable next step once `train_ltf.py`'s results look worth pursuing
(smaller `--tickers` list to start, since 15m history is capped at ~60 days
by yfinance — much less data than the 1h universe gets).

## Model comparison + charts (v3)

Two more additions, aimed at making this presentable if you're sharing it
externally (e.g. posting for quant trading help):

1. **Real stacking, not averaging** (`modeling.py: StackedEnsembleModel`) —
   three diverse base models (LightGBM, Random Forest, Logistic Regression)
   feed into a meta-model (Logistic Regression) trained on their **out-of-fold**
   predictions. The meta-model learns how much to trust each base model,
   which is a genuine "combine many models into one decision model," not a
   fixed 50/50 average.
2. **Full metrics + charts** (`metrics.py`, `visualize.py`) — every fold now
   reports accuracy, precision, recall, F1, AUC, and a confusion matrix (see
   `data/{TICKER}_fold_scores.csv` and the `classification_report` field in
   each `meta.json`). `train_all.py` also generates, per pair, under
   `reports/{TICKER}/`:
   - `roc_curve.png` — ROC for each base model + the stacked ensemble
   - `precision_recall_curve.png`
   - `confusion_matrix.png`
   - `feature_importance.png`
   - `equity_curve.png` — from the backtest
   - `fold_metrics.png` — AUC/F1/precision/recall stability across folds

   Plus one cross-pair chart: `reports/summary_dashboard.png` — a single
   image comparing AUC/F1/return across every trained pair, useful as a
   one-glance attachment if you're posting this for feedback or collaborators.

   Skip chart generation for a faster run: `python train_all.py --no-charts`

## Tuning notes

- **`config.py:UNIVERSE`** — add/remove pairs, change interval/period per pair.
- **`config.py:HORIZON_BARS`** — how many bars ahead "up" is measured (default
  8 bars on 1h data ≈ looking ~1 session ahead).
- **`config.py:SIGNAL_THRESHOLD`** — probability cutoff for LONG/SHORT. Start
  conservative (0.55+) and only loosen it after checking `training_summary.csv`
  — a pair with AUC near 0.50 has no real edge regardless of threshold.
- **Check `data/training_summary.csv` before trusting any pair.** AUC ≈ 0.5
  means the model found no usable signal in these features for that pair —
  that's a real, useful result telling you to leave it out of the watchlist,
  not a bug to work around.

## What this is / isn't

This is a decision-support tool: it turns your indicator + SMC-structure
features into a probability score you review manually, same as you'd read an
indicator on a chart. It is not a portfolio manager and doesn't place trades.
Treat the probabilities the same way you'd treat any single indicator —
confluence with your own analysis, not a signal to act on alone.

## FERL Data Foundation 1.0

FERL now includes a provider-neutral ingestion layer for historical market prices, macroeconomic indicators, and financial news metadata.

Supported collectors:
- **Yahoo Finance** via `yfinance` for OHLCV history.
- **FRED** for US macroeconomic time series (set `FRED_API_KEY`).
- **World Bank Indicators API** for country-level economic indicators.
- **GDELT DOC 2.0** for global news article metadata.

Quick start (run from the repository root):

```bash
python collect_data.py market --ticker BTC-USD --period 1y --interval 1d
python collect_data.py fred --series-id CPIAUCSL --start 2010-01-01
python collect_data.py world-bank --indicator NY.GDP.MKTP.CD --country US --start-year 2000
python collect_data.py news --query '"Federal Reserve" OR inflation OR gold' --timespan 1d
```

The default SQLite store is `data/ferl_market.sqlite3`. Use `--db path/to/file.sqlite3` before the subcommand to select another file. Repeated imports upsert by provider-specific natural keys and ingestion attempts are logged.

See [FERL Data Foundation documentation](docs/FERL_DATA_FOUNDATION.md) for API setup, examples, schema, and data-quality limitations. The collectors do not run automatically yet; scheduling, point-in-time macroeconomic vintages, raw payload archiving, and sentiment analysis remain future work.

### Collect and train from your own local datasets

```bash
# Download all configured market symbols
python collect_universe.py --markets

# Check stored data coverage
python data_status.py

# Train from stored candles (no second download)
python train_from_data.py --ticker BTC-USD --interval 1h --test-size 500
```

Set `FRED_API_KEY` before using `python collect_universe.py --all` to include FRED macro series. World Bank and GDELT collection are included in the bulk collector. Macro/news observations are stored separately until point-in-time-safe feature alignment is available. See [FERL Data Foundation](docs/FERL_DATA_FOUNDATION.md).
