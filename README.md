# Finance AI Pipeline — Usage & Improvement Guide

A local, CPU-friendly pipeline for training, evaluating, retraining, and backtesting
a direction-prediction model on financial time series (stocks, gold, forex, crypto —
anything Yahoo Finance covers).

**Read this first if you're new to the project**: this predicts direction (up/down)
over a fixed horizon using technical indicators and gradient-boosted trees
(LightGBM). It is a research/learning tool, not a proven trading system. Treat every
result as a hypothesis to test, not a signal to trade on, until it survives months
of honest forward testing.

---

## 1. The four scripts and what each one does

| Script              | Purpose                                                                                                       | When to run it                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `train_local.py`    | Trains a new model from scratch on historical data                                                            | First time for a ticker, or when you want a clean restart         |
| `evaluate_model.py` | Scores a saved model: accuracy, precision, recall, F1, AUC, confusion matrix, feature importance              | After every training/retraining run                               |
| `backtest.py`       | Simulates trading with the model: equity curve, trade log, buy-and-hold comparison                            | After evaluation looks reasonable, before trusting a model at all |
| `retrain_latest.py` | Re-trains an existing model on the freshest available data, with automatic backup and before/after comparison | Periodically (weekly/monthly), to keep a model current            |

All four write to two shared folders:

- `models/` — trained model files (`.pkl`), metadata (`.meta.json`), and backups
- `data/` — feature data, fold scores, backtest logs, evaluation predictions, charts

---

## 2. Setup (one time)

```powershell
python -m venv venv
venv\Scripts\activate          # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

If you hit install errors, see the [Troubleshooting](#7-troubleshooting-issues-weve-actually-hit) section — the most common ones (numpy wheel mismatches, missing parquet engine) are already documented there with fixes baked into `requirements.txt`.

---

## 3. The standard workflow, start to finish

```powershell
# 1. Train a first model
python train_local.py --ticker SPY --n_splits 4 --test_size 120

# 2. Evaluate it properly
python evaluate_model.py --ticker SPY

# 3. Backtest on the honest, unseen window
python backtest.py --ticker SPY --window fresh

# 4. Periodically, keep it current
python retrain_latest.py --ticker SPY
python evaluate_model.py --ticker SPY
python backtest.py --ticker SPY --window fresh
```

Repeat this loop for every ticker you're interested in (`GC=F` for gold futures,
`EURUSD=X` for forex, individual stock tickers, etc.).

---

## 4. Reading the numbers — what actually matters

This is the part most people skip, and it's the most important section in this guide.

### 4.1 AUC is the number to trust, not accuracy

Financial data is usually class-imbalanced (e.g. SPY goes up more often than down
over most windows). A model can hit 60% accuracy just by always guessing "up" —
that's not skill. **`evaluate_model.py` prints a majority-class baseline
specifically so you can check this.** If your model's accuracy isn't clearly above
that baseline, ignore the accuracy number and look at ROC-AUC instead, which
measures ranking quality independent of class balance.

Rough calibration for AUC on financial direction prediction:

- **~0.50** — no edge. This is the normal, expected result for a first pass with
  a small technical-indicator feature set. Not a bug, not a failure — it's
  information.
- **0.52–0.57** — weak, possibly real signal. Worth investigating further, not
  worth trading.
- **0.58–0.65** — a genuine, modest edge by industry standards. Still needs to
  survive costs, slippage, and forward testing before it means anything.
- **0.65+** — either a real and unusually strong edge, or (more likely,
  statistically) a leak, overfit, or lookahead bug somewhere. Be more suspicious
  of a great result than a mediocre one — go looking for what's wrong before you
  celebrate.

### 4.2 Check fold-to-fold _consistency_, not just the average

Look at `data/{ticker}_fold_scores.csv`. An average AUC of 0.55 built from folds
of [0.54, 0.56, 0.55, 0.53, 0.56] is trustworthy. The same average built from
[0.68, 0.42, 0.61, 0.38, 0.66] is not — that's a model that only works in some
market regimes, which means it's fitting noise or a specific historical period,
not a durable pattern.

### 4.3 Beating buy-and-hold is the real bar

`backtest.py` prints "excess vs buy & hold" for exactly this reason. A strategy
that returns 8% while buy-and-hold returned 12% is not a working strategy, even
though the total return number alone might look fine at a glance. Trading costs
money (fees, slippage) every time you're wrong about direction — doing nothing
is a genuinely strong baseline to beat, especially on assets that trend upward
over time like broad equity indices.

### 4.4 Feature importance tells you if the model is learning something sane

Run `evaluate_model.py` and look at the importance list. Red flags:

- One feature dominates (>50% of total importance) — usually means the model
  found a shortcut rather than a real pattern, or that feature is leaking
  information it shouldn't have.
- Importance is roughly random / doesn't match any intuitive story — the model
  may be fitting noise.

Good sign: importance spread across a handful of related, explainable features
(e.g. trend indicators like EMA ratio clustering near the top together).

---

## 5. How to actually improve the model

In rough order of expected value — try things earlier in this list before later
ones, since they're more likely to matter and cheaper to test.

### 5.1 Try different prediction horizons first

```powershell
python train_local.py --ticker SPY --horizon 1
python train_local.py --ticker SPY --horizon 10
python train_local.py --ticker SPY --horizon 20
```

Some instruments show structure at very short horizons (1-3 days) and pure noise
at 5-day horizons, or vice versa. This is a cheap experiment — always try it
before touching features or hyperparameters.

### 5.2 Revisit labeling — binary up/down is a noisy target

The current `add_labels()` in every script predicts "did price rise at all in
N bars," which treats a +0.1% move identically to a +5% move. Two better
alternatives to try, in order of implementation effort:

- **Minimum-move threshold**: only label "up" if the forward return exceeds
  some threshold (e.g. +0.5%), otherwise "flat/down." This filters out noise
  around zero that the current binary split can't distinguish.
- **Triple-barrier labeling**: define a profit target, a stop-loss, and a
  time limit; label based on which barrier is hit first. This is much closer
  to how you'd actually trade and tends to produce more learnable labels than
  a fixed-horizon lookahead. (Ask me to implement this when you're ready — it's
  a meaningful rewrite of `add_labels()`.)

### 5.3 Feature engineering — quality over quantity

With ~1200 rows of daily data, adding many more features increases overfitting
risk faster than it adds signal. Better moves:

- Add features that capture **regime** (e.g. realized volatility over different
  windows, whether the market is trending vs. choppy) rather than more variations
  of the same momentum indicators you already have.
- Port your Pine Script indicator logic (liquidity swings, absorption bubbles)
  into `add_features()` — domain-specific features you already understand and
  trust are often more valuable than generic technical indicators everyone uses.
- Try **removing** low-importance features rather than only adding new ones —
  fewer, cleaner features often generalize better on small datasets.

### 5.4 Try more/less training history

```powershell
python train_local.py --ticker SPY --period 3y
python train_local.py --ticker SPY --period 10y
```

More history gives the model more to learn from, but very old data may reflect
market conditions that no longer apply. There's no universally right answer —
test both and compare AUC.

### 5.5 Model comparison — CatBoost as a robustness check

Once the feature/label setup is producing a real, stable edge, it's worth
training a CatBoost model on the exact same features/folds and comparing.
CatBoost's ordered-boosting approach sometimes generalizes better on small
datasets with less tuning. This is a later-stage experiment — don't reach for
it before steps 5.1–5.3 are exhausted.

### 5.6 Hyperparameter tuning — last, not first

Only tune `n_estimators`, `max_depth`, `learning_rate`, etc. once you already
have a feature/label setup that shows a real, stable edge across folds.
Tuning hyperparameters on a feature set with no signal just overfits noise more
precisely — it will not create signal that isn't there.

---

## 6. Keeping a model current over time

```powershell
python retrain_latest.py --ticker SPY
```

This automatically:

1. Backs up your current model to `models/backups/` (timestamped, never lost)
2. Re-downloads data up through today
3. Retrains using the same settings as before (unless you override them)
4. Prints a before/after AUC comparison so you can see if the retrain helped

A sensible cadence is weekly or monthly retraining — daily is usually overkill
for a daily-bar model and just adds noise to the comparison.

If a retrain comes back meaningfully worse (the script will warn you), restore
the backup rather than keep the degraded version:

```powershell
copy models\backups\SPY_lgbm_v1_20260709_120000.pkl models\SPY_lgbm_v1.pkl
copy models\backups\SPY_lgbm_v1_20260709_120000.meta.json models\SPY_lgbm_v1.meta.json
```

---

## 7. Troubleshooting issues we've actually hit

**`AttributeError: 'tuple' object has no attribute 'lower'`**
yfinance sometimes returns MultiIndex columns even for a single ticker. Already
fixed in all scripts — if you see this again elsewhere, the fix is checking
`isinstance(df.columns, pd.MultiIndex)` before flattening.

**`KeyError: 'BBU_20_2.0'`**
`pandas_ta`'s exact Bollinger Band column names vary by version. Already fixed
by dynamically looking up columns starting with `BBU`/`BBL` instead of
hardcoding the exact name.

**`ImportError: cannot import name '_center' from 'numpy._core.umath'`**
A numpy/scipy version mismatch, usually from installing packages that pull in
incompatible numpy versions. Fix: `pip install --upgrade --force-reinstall numpy
scipy scikit-learn`, then **restart the Python runtime/terminal** (numpy is
loaded into memory once — reinstalling doesn't take effect until restart).

**`ValueError: Too many splits=5 for number of samples=... with test_size=...`**
Not enough data for the requested number of folds. Already fixed — the script
now auto-shrinks `test_size`/`n_splits` to fit whatever data is available and
tells you what it changed.

**`ImportError: Unable to find a usable engine; tried using: 'pyarrow'...`**
Missing parquet library. Fixed by adding `pyarrow>=14.0` to `requirements.txt` —
make sure you've re-run `pip install -r requirements.txt` after pulling the
latest version of this file.

**A ticker returns "possibly delisted; no price data found"**
Yahoo Finance ticker formats are inconsistent and change without notice.
Known-working formats: `SPY` (stocks/ETFs as-is), `GC=F` (gold futures),
`EURUSD=X` (forex pairs). `XAUUSD=X` (gold spot) stopped working as of this
writing — use `GC=F` instead for gold.

**pip install hangs / "backtracking" / building numpy from source**
Usually means your Python version is too new for the pinned package versions to
have pre-built wheels available (this happened with Python 3.13 and an
over-restrictive numpy pin). Check `python --version`; if you're on a very
recent Python release, make sure `requirements.txt` doesn't pin numpy below the
first version that supports your Python version. Use
`pip install --only-binary=:all: -r requirements.txt` to force pip to fail fast
instead of hanging if this happens again.

---

## 8. Honest guardrails — read this before risking real money

- A model that hasn't beaten buy-and-hold in a `--window fresh` backtest has
  not demonstrated an edge, regardless of how good the training AUC looked.
- Backtests systematically overstate real performance — no backtest fully
  captures slippage, partial fills, or the psychological difficulty of
  following a system through a losing streak.
- Before any real capital: paper trade the model via a broker's paper-trading
  API (Alpaca's is free) for weeks to months. This is the step most people skip
  and shouldn't.
- If, after honest iteration, the model never shows a stable edge — that's a
  normal, common outcome for retail technical-indicator models, not a personal
  failure. The same pipeline skills (data engineering, feature engineering,
  backtesting discipline) transfer directly to building analytics/forecasting
  products, which is a more reliable path to income than beating the market.
