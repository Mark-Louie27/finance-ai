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
