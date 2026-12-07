"""
train_local.py — Finance AI training pipeline, built to run on your own machine
(Ryzen 5 / 8GB RAM friendly — no GPU, no Colab dependency).

Pipeline: fetch data -> engineer features -> label -> walk-forward train (LightGBM)
          -> backtest with costs -> save model + features to disk.

Usage:
    python train_local.py --ticker SPY
    python train_local.py --ticker GC=F --horizon 5 --period 5y
    python train_local.py --ticker XAUUSD=X --horizon 10

Output:
    ./models/{TICKER}_lgbm_v1.pkl
    ./data/{TICKER}_features.parquet
    ./data/{TICKER}_fold_scores.csv
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import pandas_ta_classic as ta
import yfinance as yf
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Data ingestion
# ---------------------------------------------------------------------------

def fetch_data(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    print(f"[1/6] Downloading {ticker} ({period}, {interval}) ...")
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)

    if df.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. Yahoo Finance ticker formats vary — "
            f"e.g. gold futures is 'GC=F', gold spot is 'XAUUSD=X', forex pairs use "
            f"'EURUSD=X'. Double check the symbol on finance.yahoo.com first."
        )

    # yfinance sometimes returns MultiIndex columns (field, ticker) even for a
    # single symbol — normalize to flat lowercase columns either way.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]

    df = df.dropna()
    print(f"      Got {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")
    return df


# ---------------------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------------------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Engineering features ...")
    df = df.copy()

    # Momentum
    df["rsi_14"] = ta.rsi(df["close"], length=14)

    macd = ta.macd(df["close"])
    macd_col = [c for c in macd.columns if c.startswith("MACD_")][0]
    macds_col = [c for c in macd.columns if c.startswith("MACDs_")][0]
    df["macd"] = macd[macd_col]
    df["macd_signal"] = macd[macds_col]

    # Trend
    df["ema_20"] = ta.ema(df["close"], length=20)
    df["ema_50"] = ta.ema(df["close"], length=50)
    df["ema_ratio"] = df["ema_20"] / df["ema_50"]

    # Volatility — grab whatever pandas_ta names the bands this version (avoids
    # KeyError when the column-name convention shifts between library versions)
    bb = ta.bbands(df["close"], length=20)
    bbu_col = [c for c in bb.columns if c.startswith("BBU")][0]
    bbl_col = [c for c in bb.columns if c.startswith("BBL")][0]
    df["bb_width"] = (bb[bbu_col] - bb[bbl_col]) / df["close"]

    df["atr_14"] = ta.atr(df["high"], df["low"], df["close"], length=14)

    # Volume
    df["vol_ma_ratio"] = df["volume"] / df["volume"].rolling(20).mean()

    # Lagged returns — only past data, never future
    for lag in [1, 2, 3, 5, 10]:
        df[f"return_{lag}d"] = df["close"].pct_change(lag)

    # Simple regime flag
    df["above_ema50"] = (df["close"] > df["ema_50"]).astype(int)

    df = df.dropna()
    print(f"      {df.shape[1]} columns, {len(df)} usable rows after dropna")
    return df


# ---------------------------------------------------------------------------
# 3. Labeling
# ---------------------------------------------------------------------------

def add_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    print(f"[3/6] Labeling (horizon={horizon} bars) ...")
    df = df.copy()
    fwd_return = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = (fwd_return > 0).astype(int)
    df["fwd_return"] = fwd_return
    df = df.dropna()
    balance = df["target"].value_counts(normalize=True).to_dict()
    print(f"      Class balance: {balance}")
    return df


# ---------------------------------------------------------------------------
# 4. Walk-forward training
# ---------------------------------------------------------------------------

def train_walk_forward(df: pd.DataFrame, n_splits: int = 5, test_size: int = 252):
    exclude = ["open", "high", "low", "close", "volume", "target", "fwd_return"]
    feature_cols = [c for c in df.columns if c not in exclude]

    X = df[feature_cols]
    y = df["target"]

    # TimeSeriesSplit needs roughly (n_splits + 1) * test_size rows to work.
    # Auto-scale down instead of crashing when there isn't enough data —
    # shrink test_size first (keeps more folds), then n_splits if still too big.
    n_rows = len(X)
    required = (n_splits + 1) * test_size
    if required > n_rows:
        max_test_size = n_rows // (n_splits + 1)
        if max_test_size >= 30:  # keep at least ~a month of bars per fold
            print(f"      NOTE: only {n_rows} rows available; shrinking test_size "
                  f"{test_size} -> {max_test_size} to fit {n_splits} folds.")
            test_size = max_test_size
        else:
            # still too tight even with a small test_size — reduce folds instead
            n_splits = max(2, n_rows // 60 - 1)
            test_size = max(30, n_rows // (n_splits + 1))
            print(f"      NOTE: only {n_rows} rows available; reducing to "
                  f"n_splits={n_splits}, test_size={test_size}.")

    print(f"[4/6] Walk-forward training ({n_splits} folds, test_size={test_size}) ...")
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    fold_scores = []
    models = []

    for i, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, proba)

        fold_scores.append({"fold": i, "accuracy": acc, "auc": auc, "n_test": len(test_idx)})
        models.append(model)
        print(f"      Fold {i}: accuracy={acc:.4f}  auc={auc:.4f}")

    scores_df = pd.DataFrame(fold_scores)
    avg_auc = scores_df["auc"].mean()
    print(f"      Average AUC across folds: {avg_auc:.4f}")
    if avg_auc < 0.53:
        print("      NOTE: AUC close to 0.5 means little/no predictive edge in these "
              "features yet. That's a normal, useful result — it tells you to revisit "
              "features/labels before trusting this model with money.")

    return models, scores_df, feature_cols, n_splits, test_size


# ---------------------------------------------------------------------------
# 5. Backtest (simple, dependency-light — no vectorbt needed)
# ---------------------------------------------------------------------------

def backtest(df: pd.DataFrame, model, feature_cols: list, threshold: float = 0.55,
             fee: float = 0.001, slippage: float = 0.0005, init_cash: float = 10000.0):
    print("[5/6] Backtesting on most recent fold's data ...")
    bt = df.copy()
    bt["proba"] = model.predict_proba(bt[feature_cols])[:, 1]
    bt["position"] = (bt["proba"] > threshold).astype(int)

    # Trade only when position changes (enter/exit), apply cost on each change
    bt["position_change"] = bt["position"].diff().fillna(0)
    trade_cost = fee + slippage

    # Strategy return = position held during the period * actual forward return,
    # minus round-trip costs whenever a trade fires
    bt["strategy_return"] = bt["position"].shift(1).fillna(0) * bt["close"].pct_change()
    bt.loc[bt["position_change"] != 0, "strategy_return"] -= trade_cost

    bt["equity"] = init_cash * (1 + bt["strategy_return"]).cumprod()

    total_return = bt["equity"].iloc[-1] / init_cash - 1
    n_trades = int((bt["position_change"] != 0).sum())
    running_max = bt["equity"].cummax()
    drawdown = (bt["equity"] - running_max) / running_max
    max_drawdown = drawdown.min()

    daily_ret = bt["strategy_return"]
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0

    print(f"      Total return: {total_return:.2%}")
    print(f"      Trades: {n_trades}")
    print(f"      Max drawdown: {max_drawdown:.2%}")
    print(f"      Annualized Sharpe (rough): {sharpe:.2f}")

    return bt


# ---------------------------------------------------------------------------
# 6. Save artifacts
# ---------------------------------------------------------------------------

def save_artifacts(ticker: str, model, feat_df: pd.DataFrame, scores_df: pd.DataFrame,
                    feature_cols: list, horizon: int, period: str, interval: str,
                    n_splits: int, test_size: int, threshold: float):
    print("[6/6] Saving artifacts ...")
    safe_name = ticker.replace("=", "_")
    model_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.pkl")
    feat_path = os.path.join(DATA_DIR, f"{safe_name}_features.parquet")
    scores_path = os.path.join(DATA_DIR, f"{safe_name}_fold_scores.csv")
    meta_path = os.path.join(MODEL_DIR, f"{safe_name}_lgbm_v1.meta.json")

    joblib.dump(model, model_path)
    feat_df.to_parquet(feat_path)
    scores_df.to_csv(scores_path, index=False)

    # Metadata needed to reproduce labeling/features for evaluation later —
    # without this, a saved model + raw features can't be re-labeled consistently.
    from datetime import datetime, timezone
    metadata = {
        "ticker": ticker,
        "horizon": horizon,
        "period": period,
        "interval": interval,
        "n_splits": n_splits,
        "test_size": test_size,
        "threshold": threshold,
        "feature_cols": feature_cols,
        "avg_fold_auc": float(scores_df["auc"].mean()),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows_trained_on": len(feat_df),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"      Model:    {model_path}")
    print(f"      Metadata: {meta_path}")
    print(f"      Data:     {feat_path}")
    print(f"      Scores:   {scores_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train a finance direction-prediction model locally.")
    parser.add_argument("--ticker", type=str, default="SPY", help="Yahoo Finance ticker (e.g. SPY, GC=F, XAUUSD=X)")
    parser.add_argument("--period", type=str, default="5y", help="History window, e.g. 2y, 5y, max")
    parser.add_argument("--interval", type=str, default="1d", help="Bar interval, e.g. 1d, 1h")
    parser.add_argument("--horizon", type=int, default=5, help="Bars ahead to predict direction for")
    parser.add_argument("--n_splits", type=int, default=5, help="Walk-forward folds")
    parser.add_argument("--test_size", type=int, default=252, help="Bars per test fold (~1 trading year for daily)")
    parser.add_argument("--threshold", type=float, default=0.55, help="Probability threshold to go long in backtest")
    args = parser.parse_args()

    df = fetch_data(args.ticker, period=args.period, interval=args.interval)
    feat_df = add_features(df)
    labeled_df = add_labels(feat_df, horizon=args.horizon)

    models, scores_df, feature_cols, n_splits, test_size = train_walk_forward(
        labeled_df, n_splits=args.n_splits, test_size=args.test_size
    )

    # Backtest using the most recent (most realistic, most out-of-sample) fold
    # Reuse the (possibly auto-adjusted) n_splits/test_size so this split matches
    # what training actually used.
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    last_test_idx = list(tscv.split(labeled_df[feature_cols]))[-1][1]
    test_df = labeled_df.iloc[last_test_idx]
    final_model = models[-1]

    backtest(test_df, final_model, feature_cols, threshold=args.threshold)
    save_artifacts(
        args.ticker, final_model, feat_df, scores_df,
        feature_cols=feature_cols, horizon=args.horizon, period=args.period,
        interval=args.interval, n_splits=n_splits, test_size=test_size,
        threshold=args.threshold,
    )

    print("\nDone. Load the model later with:")
    print("    import joblib")
    print(f"    model = joblib.load('models/{args.ticker.replace('=', '_')}_lgbm_v1.pkl')")


if __name__ == "__main__":
    main()