"""
labeling.py — Project Ferl quant upgrade #1: triple-barrier labeling +
purged walk-forward cross-validation.

Why: a fixed-horizon label ("up after N bars?") doesn't match how you
actually trade (you exit at a stop or target, not on a timer), and it
creates leakage — adjacent samples' outcome windows overlap, so a plain
TimeSeriesSplit can let test-period info bleed into training. Triple-barrier
labeling (Lopez de Prado) fixes the first problem; purging fixes the second.
"""

import numpy as np
import pandas as pd


def get_daily_vol(close: pd.Series, span: int = 50) -> pd.Series:
    """EWMA volatility of returns — used to size the barriers dynamically
    per-bar instead of a fixed % (a 0.3% barrier means very different things
    in calm vs volatile regimes)."""
    returns = close.pct_change()
    return returns.ewm(span=span).std()


def triple_barrier_labels(df: pd.DataFrame, horizon: int, pt_mult: float = 2.0,
                           sl_mult: float = 2.0, vol_span: int = 50) -> pd.DataFrame:
    """
    For each bar i, set:
      upper barrier = close[i] * (1 + pt_mult * vol[i])
      lower barrier = close[i] * (1 - sl_mult * vol[i])
      vertical barrier = i + horizon bars

    Walk forward from i until price touches upper (label=1), lower (label=0),
    or the vertical barrier (label = sign of the realized return at that point).

    Adds columns: target, fwd_return, barrier_touched, stop_dist_pct,
    tp_dist_pct, t1_offset (bars until the barrier that was touched — used
    downstream for purging).
    """
    df = df.copy()
    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"triple_barrier_labels requires OHLC columns; missing: {sorted(missing)}")
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer number of bars")
    if not np.isfinite(pt_mult) or not np.isfinite(sl_mult) or pt_mult <= 0 or sl_mult <= 0:
        raise ValueError("pt_mult and sl_mult must be finite and positive")
    if not isinstance(vol_span, (int, np.integer)) or isinstance(vol_span, bool) or vol_span < 2:
        raise ValueError("vol_span must be an integer of at least 2")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("OHLC dataframe index must be sorted and unique")

    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    ohlc = np.column_stack([open_, high, low, close])
    if not np.isfinite(ohlc).all() or (ohlc <= 0).any():
        raise ValueError("OHLC prices must all be finite and positive")
    if (high < np.maximum(open_, close)).any() or (low > np.minimum(open_, close)).any() or (high < low).any():
        raise ValueError("Invalid OHLC candle: require low <= open/close <= high")
    n = len(close)
    vol = get_daily_vol(df["close"], span=vol_span).values

    target = np.full(n, np.nan)
    fwd_return = np.full(n, np.nan)
    barrier_touched = np.array(["none"] * n, dtype=object)
    stop_dist_pct = np.full(n, np.nan)
    tp_dist_pct = np.full(n, np.nan)
    t1_offset = np.full(n, np.nan)

    for i in range(n - 1):
        v = vol[i]
        if np.isnan(v) or v <= 0:
            continue
        upper = close[i] * (1 + pt_mult * v)
        lower = close[i] * (1 - sl_mult * v)
        end_idx = min(i + horizon, n - 1)

        label = None
        touched = "vertical"
        exit_price = np.nan
        for j in range(i + 1, end_idx + 1):
            # The opening print is observable before the intrabar range. If
            # it gaps through a barrier, use that executable open price even
            # when the later candle range touches the opposite barrier too.
            if open_[j] >= upper:
                touched, label, touch_idx = "upper", 1, j
                exit_price = open_[j]
                break
            if open_[j] <= lower:
                touched, label, touch_idx = "lower", 0, j
                exit_price = open_[j]
                break

            hit_upper = high[j] >= upper
            hit_lower = low[j] <= lower

            if hit_upper and hit_lower:
                # OHLC bars cannot reveal which barrier was reached first.
                # Resolve ambiguity conservatively as a stop-loss.
                touched, label, touch_idx = "both_stop_first", 0, j
                exit_price = min(open_[j], lower)
                break
            if hit_lower:
                touched, label, touch_idx = "lower", 0, j
                # Account for a gap through the stop barrier.
                exit_price = min(open_[j], lower)
                break
            if hit_upper:
                touched, label, touch_idx = "upper", 1, j
                # Account for a gap through the take-profit barrier.
                exit_price = max(open_[j], upper)
                break
        else:
            touch_idx = end_idx

        if label is None:
            label = 1 if close[end_idx] > close[i] else 0
            exit_price = close[end_idx]

        target[i] = label
        fwd_return[i] = exit_price / close[i] - 1
        barrier_touched[i] = touched
        stop_dist_pct[i] = sl_mult * v
        tp_dist_pct[i] = pt_mult * v
        t1_offset[i] = touch_idx - i  # bars until outcome was decided

    df["target"] = target
    df["fwd_return"] = fwd_return
    df["barrier_touched"] = barrier_touched
    df["stop_dist_pct"] = stop_dist_pct
    df["tp_dist_pct"] = tp_dist_pct
    df["t1_offset"] = t1_offset

    df = df.dropna(subset=["target"]).reset_index(drop=False)  # keep timestamp as a column
    df = df.rename(columns={df.columns[0]: "bar_time"}).set_index("bar_time")
    df["target"] = df["target"].astype(int)
    df["t1_offset"] = df["t1_offset"].astype(int)

    balance = df["target"].value_counts(normalize=True).to_dict()
    touched_counts = df["barrier_touched"].value_counts().to_dict()
    print(f"[labels] triple-barrier: class balance={balance}, "
          f"barrier hits={touched_counts}")
    return df


class PurgedWalkForwardSplit:
    """
    Like TimeSeriesSplit, but drops any training sample whose outcome window
    (t1_offset) extends into the test period — otherwise the model would be
    trained on labels that "see" test-period price action.

    Train is always everything before the test block (walk-forward), so no
    embargo-after-test is needed — there's no later train fold that could see
    into the test block from the other side.
    """

    def __init__(self, n_splits: int = 5, test_size: int = None):
        self.n_splits = n_splits
        self.test_size = test_size

    def split(self, X: pd.DataFrame, t1_offset: np.ndarray):
        n = len(X)
        test_size = self.test_size or n // (self.n_splits + 1)
        indices = np.arange(n)
        t1_abs = np.minimum(indices + t1_offset, n - 1)  # absolute index of outcome bar

        splits = []
        for i in range(self.n_splits):
            test_start = (i + 1) * test_size
            test_end = min(test_start + test_size, n)
            if test_start >= n:
                break
            test_idx = indices[test_start:test_end]

            train_idx_raw = indices[:test_start]
            purge_mask = t1_abs[train_idx_raw] < test_start
            train_idx = train_idx_raw[purge_mask]

            if len(train_idx) > 50 and len(test_idx) > 10:
                splits.append((train_idx, test_idx))
        return splits