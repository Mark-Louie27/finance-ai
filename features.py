"""
features.py — data fetch + feature engineering for Project Ferl

Extends the original indicator stack (RSI/MACD/EMA/BB/ATR/volume/returns)
with PH-session and simple SMC-style structure features:

    - session_asian / session_london / session_ny  : killzone flags (PH time)
    - session_overlap                               : london+ny overlap flag
    - swing_high / swing_low                        : local liquidity levels
    - liquidity_sweep_up / liquidity_sweep_down      : wick beyond a swing
                                                        level that closes
                                                        back inside it
                                                        (simplified BOS/CHoCH
                                                        proxy — NOT a full
                                                        SMC engine)
    - dow                                            : day of week (0=Mon)

These are intentionally simple, transparent proxies for structure concepts —
good enough as ML features, not a replacement for your Pine Script SMC logic.
"""

import pandas as pd
import pandas_ta_classic as ta

from config import SESSIONS_PH


def fetch_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    print(f"[fetch] {ticker} period={period} interval={interval} ...")
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)

    if df.empty:
        raise ValueError(
            f"No data returned for '{ticker}' at interval={interval}. Check the "
            f"symbol on finance.yahoo.com, or the interval may exceed yfinance's "
            f"lookback limit for that granularity."
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]

    df = df.dropna()

    # Normalize index to PH time (UTC+8) for session tagging. yfinance
    # intraday data is tz-aware (usually UTC or exchange-local); handle both.
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("Asia/Manila")

    print(f"       got {len(df)} rows, {df.index.min()} to {df.index.max()}")
    return df


def _add_session_features(df: pd.DataFrame) -> pd.DataFrame:
    hour = df.index.hour
    for name, (start, end) in SESSIONS_PH.items():
        df[f"session_{name}"] = ((hour >= start) & (hour < end)).astype(int)
    df["session_overlap"] = (
        (df.get("session_london", 0) == 1) & (df.get("session_ny", 0) == 1)
    ).astype(int)
    df["dow"] = df.index.dayofweek
    return df


def _add_smc_features(df: pd.DataFrame, swing_window: int = 10) -> pd.DataFrame:
    # Swing high/low: local extremes over a rolling centered-ish window.
    # Using only past bars (no lookahead) via rolling max/min on prior N bars.
    df["swing_high"] = df["high"].rolling(swing_window).max()
    df["swing_low"] = df["low"].rolling(swing_window).min()

    prev_swing_high = df["swing_high"].shift(1)
    prev_swing_low = df["swing_low"].shift(1)

    # Liquidity sweep up: this bar's high pokes above the prior swing high
    # (grabs buy-side liquidity) but closes back below it -> potential
    # bearish reversal signal.
    df["liquidity_sweep_up"] = (
        (df["high"] > prev_swing_high) & (df["close"] < prev_swing_high)
    ).astype(int)

    # Liquidity sweep down: mirror case (grabs sell-side liquidity).
    df["liquidity_sweep_down"] = (
        (df["low"] < prev_swing_low) & (df["close"] > prev_swing_low)
    ).astype(int)

    # Distance from price to nearest swing level, normalized by price —
    # gives the model a sense of "how close to a liquidity pool are we"
    df["dist_to_swing_high"] = (prev_swing_high - df["close"]) / df["close"]
    df["dist_to_swing_low"] = (df["close"] - prev_swing_low) / df["close"]

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[features] engineering ...")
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

    # Volatility
    bb = ta.bbands(df["close"], length=20)
    bbu_col = [c for c in bb.columns if c.startswith("BBU")][0]
    bbl_col = [c for c in bb.columns if c.startswith("BBL")][0]
    df["bb_width"] = (bb[bbu_col] - bb[bbl_col]) / df["close"]
    df["atr_14"] = ta.atr(df["high"], df["low"], df["close"], length=14)

    # Volume (forex/gold from yfinance often has 0 volume — ratio degrades
    # gracefully to NaN -> dropped, or you can drop this feature per-asset)
    if df["volume"].sum() > 0:
        df["vol_ma_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    else:
        df["vol_ma_ratio"] = 1.0

    # Lagged returns
    for lag in [1, 2, 3, 5, 10]:
        df[f"return_{lag}d"] = df["close"].pct_change(lag)

    df["above_ema50"] = (df["close"] > df["ema_50"]).astype(int)

    # PH session + SMC structure features
    df = _add_session_features(df)
    df = _add_smc_features(df)

    df = df.dropna()
    print(f"          {df.shape[1]} columns, {len(df)} usable rows after dropna")
    return df


def compute_htf_bias(htf_df: pd.DataFrame) -> pd.DataFrame:
    """Lightweight TREND-ONLY feature set computed on a HIGHER timeframe
    (e.g. 1h), meant to be merged onto a lower-timeframe entry dataframe
    (e.g. 15m) as a trend filter/bias -- this is the standard SMC
    multi-timeframe structure: HTF gives directional context, LTF gives
    entry timing. Not a full feature set -- add_features() already covers
    that on the entry timeframe itself."""
    df = htf_df.copy()
    df["htf_ema_20"] = ta.ema(df["close"], length=20)
    df["htf_ema_50"] = ta.ema(df["close"], length=50)
    df["htf_ema_ratio"] = df["htf_ema_20"] / df["htf_ema_50"]
    df["htf_above_ema50"] = (df["close"] > df["htf_ema_50"]).astype(int)
    df["htf_rsi_14"] = ta.rsi(df["close"], length=14)
    return df[["htf_ema_ratio", "htf_above_ema50", "htf_rsi_14"]].dropna()


def merge_htf_bias(ltf_df: pd.DataFrame, htf_bias_df: pd.DataFrame) -> pd.DataFrame:
    """As-of merge: each LTF bar gets the most recent COMPLETED HTF bar's
    bias. direction='backward' is what prevents lookahead -- an LTF bar at
    09:14 merges with the 1h bar that closed at 09:00, never a future one."""
    ltf_sorted = ltf_df.sort_index()
    htf_sorted = htf_bias_df.sort_index()
    merged = pd.merge_asof(ltf_sorted, htf_sorted, left_index=True, right_index=True, direction="backward")
    return merged.dropna()


def add_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    print(f"[labels] horizon={horizon} bars ...")
    df = df.copy()
    fwd_return = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = (fwd_return > 0).astype(int)
    df["fwd_return"] = fwd_return
    df = df.dropna()
    balance = df["target"].value_counts(normalize=True).to_dict()
    print(f"         class balance: {balance}")
    return df