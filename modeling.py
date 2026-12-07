"""
modeling.py — Project Ferl: STACKED ensemble (multiple models combined into
one decision model) + full metrics, trained via purged walk-forward CV.

Base models (diverse by design — 2 tree-based, 1 linear):
    - LightGBM (gradient boosted trees)
    - Random Forest (bagged trees)
    - Logistic Regression (linear, scaled features)

Meta-model: Logistic Regression trained on the base models' OUT-OF-FOLD
predictions (an inner holdout within each outer training fold) — this is
what actually "combines many models into one decision model" rather than a
naive average. The meta-model learns how much to trust each base model.
"""

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from labeling import PurgedWalkForwardSplit
from metrics import compute_metrics, classification_report_str, annualization_periods

EXCLUDE_COLS = [
    "open", "high", "low", "close", "volume", "target", "fwd_return",
    "barrier_touched", "stop_dist_pct", "tp_dist_pct", "t1_offset",
]


class MeanProbabilityMetaModel:
    """Safe soft-voting fallback when there is too little history for OOF stacking."""

    classes_ = np.array([0, 1])

    def predict_proba(self, probabilities):
        p1 = np.asarray(probabilities, dtype=float).mean(axis=1)
        return np.column_stack([1 - p1, p1])


class StackedEnsembleModel:
    """Combines LightGBM + RandomForest + LogisticRegression predictions
    through a meta-model (Logistic Regression), instead of a naive average.
    Same .predict_proba(X) interface as a single sklearn model."""

    def __init__(self, base_models: dict, meta_model, scaler, feature_cols):
        self.base_models = base_models  # {"lgbm":..., "rf":..., "logreg":...}
        self.meta_model = meta_model
        self.scaler = scaler
        self.feature_cols = feature_cols

    def base_probas(self, X: pd.DataFrame) -> dict:
        X = X[self.feature_cols]
        Xs = self.scaler.transform(X)
        return {
            "lgbm": self.base_models["lgbm"].predict_proba(X)[:, 1],
            "rf": self.base_models["rf"].predict_proba(X)[:, 1],
            "logreg": self.base_models["logreg"].predict_proba(Xs)[:, 1],
        }

    def predict_proba(self, X: pd.DataFrame):
        base = self.base_probas(X)
        meta_X = np.column_stack([base["lgbm"], base["rf"], base["logreg"]])
        p1 = self.meta_model.predict_proba(meta_X)[:, 1]
        return np.column_stack([1 - p1, p1])


def select_features(X_train: pd.DataFrame, y_train: pd.Series, top_k: int = 15):
    """Rank features using only the EARLIEST training fold (not the full
    dataset), so feature selection itself can't leak later/test info."""
    probe = LGBMClassifier(n_estimators=200, max_depth=5, random_state=42, verbose=-1)
    probe.fit(X_train, y_train)
    importances = pd.Series(probe.feature_importances_, index=X_train.columns)
    importances = importances.sort_values(ascending=False)
    selected = importances.head(top_k).index.tolist()
    print(f"[features] selected top {len(selected)}/{len(X_train.columns)}: {selected}")
    return selected, importances


def _fit_base_models(X, y):
    lgbm = LGBMClassifier(n_estimators=300, max_depth=5, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
    lgbm.fit(X, y)

    rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                 random_state=42, n_jobs=-1)
    rf.fit(X, y)

    scaler = StandardScaler().fit(X)
    logreg = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    logreg.fit(scaler.transform(X), y)

    return {"lgbm": lgbm, "rf": rf, "logreg": logreg}, scaler


def _oof_stack(X_train_outer, y_train_outer, t1_train_outer, feature_cols):
    """Fit the meta-model on multiple chronological, purged validation blocks.

    Every row used to train the meta-model is predicted by base models fitted
    only on earlier rows. The validation predictions are concatenated across
    expanding walk-forward folds; rows without a valid prior training window
    are intentionally not used.
    """
    n_rows = len(X_train_outer)
    inner_test_size = max(30, int(n_rows * 0.15))
    inner_splitter = PurgedWalkForwardSplit(n_splits=3, test_size=inner_test_size)
    inner_splits = inner_splitter.split(X_train_outer, t1_train_outer)

    oof_predictions = []
    oof_targets = []
    for fold_number, (inner_train_idx, inner_val_idx) in enumerate(inner_splits, start=1):
        y_inner_train = y_train_outer.iloc[inner_train_idx]
        y_inner_val = y_train_outer.iloc[inner_val_idx]

        if y_inner_train.nunique() < 2 or y_inner_val.nunique() < 2:
            continue

        inner_base, inner_scaler = _fit_base_models(
            X_train_outer.iloc[inner_train_idx], y_inner_train
        )
        X_val = X_train_outer.iloc[inner_val_idx]
        fold_probas = np.column_stack([
            inner_base["lgbm"].predict_proba(X_val)[:, 1],
            inner_base["rf"].predict_proba(X_val)[:, 1],
            inner_base["logreg"].predict_proba(inner_scaler.transform(X_val))[:, 1],
        ])
        oof_predictions.append(fold_probas)
        oof_targets.append(y_inner_val.to_numpy())
        print(f"       [stack] inner fold {fold_number}: "
              f"train={len(inner_train_idx)} validation={len(inner_val_idx)}")

    if not oof_predictions:
        print("       [stack] insufficient valid OOF folds; using equal-weight "
              "probability averaging for this training fold")
        return MeanProbabilityMetaModel()

    meta_X = np.vstack(oof_predictions)
    meta_y = np.concatenate(oof_targets)
    if np.unique(meta_y).size < 2:
        print("       [stack] OOF targets contain one class; using equal-weight "
              "probability averaging for this training fold")
        return MeanProbabilityMetaModel()

    meta_model = LogisticRegression(max_iter=1000, random_state=42)
    meta_model.fit(meta_X, meta_y)
    return meta_model


def train_walk_forward(df: pd.DataFrame, n_splits: int = 5, test_size: int = None,
                        feature_top_k: int = 15):
    feature_cols_all = [c for c in df.columns if c not in EXCLUDE_COLS]
    X_all = df[feature_cols_all]
    y_all = df["target"]
    t1_offset = df["t1_offset"].values

    splitter = PurgedWalkForwardSplit(n_splits=n_splits, test_size=test_size)
    splits = splitter.split(X_all, t1_offset)
    if len(splits) < 2:
        raise ValueError(f"Not enough data for purged walk-forward CV "
                          f"(got {len(splits)} usable folds from {len(df)} rows). "
                          f"Try a smaller n_splits/test_size or a longer period.")

    print(f"[train] purged walk-forward: {len(splits)} folds (stacked ensemble)")

    first_train_idx = splits[0][0]
    feature_cols, importances = select_features(
        X_all.iloc[first_train_idx], y_all.iloc[first_train_idx], top_k=feature_top_k
    )

    fold_scores = []
    stacked_models = []
    last_fold_eval = None  # kept for charting: y_test, base+stacked probas, cm

    for i, (train_idx, test_idx) in enumerate(splits):
        X_train = X_all.iloc[train_idx][feature_cols]
        y_train = y_all.iloc[train_idx]
        t1_train = t1_offset[train_idx]
        X_test = X_all.iloc[test_idx][feature_cols]
        y_test = y_all.iloc[test_idx]

        meta_model = _oof_stack(X_train, y_train, t1_train, feature_cols)
        base_models, scaler = _fit_base_models(X_train, y_train)
        stacked = StackedEnsembleModel(base_models, meta_model, scaler, feature_cols)

        base_probas_test = stacked.base_probas(X_test)
        proba_stacked = stacked.predict_proba(X_test)[:, 1]
        preds_stacked = (proba_stacked > 0.5).astype(int)

        m = compute_metrics(y_test, preds_stacked, proba_stacked)
        fold_scores.append({
            "fold": i, "n_train": len(train_idx), "n_test": len(test_idx),
            "auc": m["auc"], "f1": m["f1"], "precision": m["precision"],
            "recall": m["recall"], "accuracy": m["accuracy"],
            "brier": m["brier"], "log_loss": m["log_loss"],
        })
        stacked_models.append(stacked)
        print(f"       fold {i}: auc={m['auc']:.4f}  f1={m['f1']:.4f}  "
              f"brier={m['brier']:.4f}  log_loss={m['log_loss']:.4f}  "
              f"precision={m['precision']:.4f}  recall={m['recall']:.4f}")

        last_fold_eval = {
            "y_test": y_test.values,
            "proba_dict": {**base_probas_test, "stacked": proba_stacked},
            "confusion_matrix": m["confusion_matrix"],
            "classification_report": classification_report_str(y_test, preds_stacked),
        }

    scores_df = pd.DataFrame(fold_scores)
    avg_auc = scores_df["auc"].mean()
    avg_f1 = scores_df["f1"].mean()
    avg_brier = scores_df["brier"].mean()
    avg_log_loss = scores_df["log_loss"].mean()
    print(f"      avg stacked AUC={avg_auc:.4f}  avg F1={avg_f1:.4f}  "
          f"avg Brier={avg_brier:.4f}  avg log loss={avg_log_loss:.4f}")
    if avg_auc < 0.53:
        print("      NOTE: AUC near 0.5 = little/no edge yet for this pair with "
              "these features. Useful signal to revisit, not a bug to force past.")

    return stacked_models, scores_df, feature_cols, len(splits), importances, last_fold_eval


def backtest(df: pd.DataFrame, model, feature_cols: list, threshold: float = 0.55,
             exit_buffer: float = 0.05, fee: float = 0.001, slippage: float = 0.0005,
             init_cash: float = 10000.0, interval: str = "1h",
             market_type: str = "fx"):
    """Long-only backtest with HYSTERESIS on exit: enters at proba >= threshold,
    but only exits once proba drops below (threshold - exit_buffer), not the
    instant it dips back under threshold. Without this, a probability that's
    oscillating right around the threshold (which is exactly what AUC~0.5
    looks like) causes constant open/close whipsaw -- each round trip pays
    fee+slippage twice, which is why win rates can come out far BELOW what
    even a coin-flip signal should produce."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if not 0 <= exit_buffer < threshold:
        raise ValueError("exit_buffer must be non-negative and smaller than threshold")
    if fee < 0 or slippage < 0 or fee + slippage >= 1:
        raise ValueError("fee and slippage must be non-negative and sum to less than 1")
    if init_cash <= 0:
        raise ValueError("init_cash must be positive")
    if interval is None or market_type.lower() not in {"fx", "crypto", "equity", "commodity"}:
        raise ValueError("market_type must be fx, crypto, equity, or commodity")

    bt = df.copy()
    if bt.empty:
        raise ValueError("Cannot backtest an empty dataframe")
    if not bt.index.is_monotonic_increasing or bt.index.has_duplicates:
        raise ValueError("Backtest dataframe index must be sorted and unique")
    bt["proba"] = model.predict_proba(bt[feature_cols])[:, 1]

    exit_thresh = threshold - exit_buffer
    proba_vals = bt["proba"].values
    positions = np.zeros(len(bt), dtype=int)
    current = 0
    for i in range(len(bt)):
        p = proba_vals[i]
        if current == 0 and p >= threshold:
            current = 1
        elif current == 1 and p < exit_thresh:
            current = 0
        positions[i] = current
    bt["position"] = positions
    bt["position_change"] = bt["position"].diff().fillna(bt["position"].iloc[0])
    trade_cost = fee + slippage

    held_return = bt["position"].shift(1).fillna(0) * bt["close"].pct_change().fillna(0)
    turnover = bt["position_change"].abs()
    bt["strategy_return"] = (1 + held_return) * (1 - trade_cost) ** turnover - 1
    bt["equity"] = init_cash * (1 + bt["strategy_return"]).cumprod()

    total_return = bt["equity"].iloc[-1] / init_cash - 1
    n_trades = int((bt["position_change"] != 0).sum())
    running_max = bt["equity"].cummax()
    drawdown = (bt["equity"] - running_max) / running_max
    max_drawdown = drawdown.min()

    daily_ret = bt["strategy_return"]
    periods_per_year = annualization_periods(interval, market_type)
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(periods_per_year)) if daily_ret.std() > 0 else 0.0

    print(f"[backtest] return={total_return:.2%}  trades={n_trades}  "
          f"max_dd={max_drawdown:.2%}  sharpe~={sharpe:.2f}")

    return bt, {
        "total_return": total_return, "n_trades": n_trades,
        "max_drawdown": max_drawdown, "sharpe": sharpe,
    }


def save_artifacts(ticker: str, model, feat_df: pd.DataFrame, scores_df: pd.DataFrame,
                    feature_cols: list, importances: pd.Series, horizon: int, period: str,
                    interval: str, n_splits: int, threshold: float, backtest_stats: dict,
                    model_dir: str, data_dir: str, labeling_params: dict,
                    classification_report: str = "", labeled_data_end=None, file_tag: str = "",
                    market_type: str = None):
    """file_tag lets a caller (e.g. train_ltf.py) save under a distinct
    filename (e.g. "EURUSD_X_ltf_...") without changing the "ticker" field
    stored in metadata, which downstream tools (backtests.py, generate_signals.py)
    need to be the REAL ticker for re-fetching data. Default "" preserves
    existing filenames exactly, so this is backward compatible."""
    safe_name = ticker.replace("=", "_") + file_tag
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    model_path = os.path.join(model_dir, f"{safe_name}_lgbm_v1.pkl")
    feat_path = os.path.join(data_dir, f"{safe_name}_features.parquet")
    scores_path = os.path.join(data_dir, f"{safe_name}_fold_scores.csv")
    meta_path = os.path.join(model_dir, f"{safe_name}_lgbm_v1.meta.json")

    joblib.dump(model, model_path)
    feat_df.to_parquet(feat_path)
    scores_df.to_csv(scores_path, index=False)

    metadata = {
        "ticker": ticker, "horizon": horizon, "period": period, "interval": interval,
        "market_type": market_type or ("crypto" if ticker.upper().endswith("-USD") else "fx"),
        "n_splits": n_splits, "threshold": threshold, "feature_cols": feature_cols,
        "feature_importances": importances.to_dict(),
        "avg_fold_auc": float(scores_df["auc"].mean()),
        "avg_fold_f1": float(scores_df["f1"].mean()),
        "avg_fold_precision": float(scores_df["precision"].mean()),
        "avg_fold_recall": float(scores_df["recall"].mean()),
        "backtest": backtest_stats,
        "labeling_params": labeling_params,
        "classification_report": classification_report,
        # Where labeled_df actually ended (feat_df.parquet is longer -- it's the
        # full unlabeled feature set, since triple_barrier_labels() drops the
        # last ~horizon rows for lack of forward data). backtest.py's
        # get_test_window() needs this to reproduce the real held-out window
        # instead of just tailing feat_df, which would grab a slightly
        # different (shifted-later) window than training actually tested on.
        "labeled_data_end": str(labeled_data_end) if labeled_data_end is not None else None,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows_trained_on": len(feat_df),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return model_path, meta_path