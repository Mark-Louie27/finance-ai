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
