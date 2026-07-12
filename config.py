"""
config.py — Project Ferl universe & settings

Edit UNIVERSE freely — this is just a sensible default covering the pairs
most SMC/short-timeframe traders in the PH session actually watch.

Yahoo Finance ticker formats:
    Forex:  "EURUSD=X", "USDJPY=X", "XAUUSD=X" (gold spot)
    Crypto: "BTC-USD", "ETH-USD"

yfinance intraday history limits (as of 2026):
    interval="1h"  -> max period ~730d
    interval="15m" -> max period ~60d
    interval="5m"  -> max period ~60d
    interval="1m"  -> max period ~7d
"""

UNIVERSE = {
    # --- Forex majors ---
    "EURUSD=X": {"period": "730d", "interval": "1h"},
    "GBPUSD=X": {"period": "730d", "interval": "1h"},
    "USDJPY=X": {"period": "730d", "interval": "1h"},
    "AUDUSD=X": {"period": "730d", "interval": "1h"},
    "USDCAD=X": {"period": "730d", "interval": "1h"},
    "NZDUSD=X": {"period": "730d", "interval": "1h"},
    "USDCHF=X": {"period": "730d", "interval": "1h"},

    # --- Gold ---
    "XAUUSD=X": {"period": "730d", "interval": "1h"},

    # --- Crypto (trades 24/7, no session gaps) ---
    "BTC-USD": {"period": "730d", "interval": "1h"},
    "ETH-USD": {"period": "730d", "interval": "1h"},
    "SOL-USD": {"period": "730d", "interval": "1h"},
}

# Prediction horizon in BARS (not days) — vertical (time) barrier for
# triple-barrier labeling. With 1h bars, horizon=8 means "resolve the trade
# outcome within 8 hours if no stop/target is hit first".
HORIZON_BARS = 8

# Backtest / signal threshold — probability above this to flag a LONG signal,
# below (1 - threshold) to flag SHORT. Tune this per-pair later using the
# fold_scores.csv output; 0.55 is a conservative starting point.
SIGNAL_THRESHOLD = 0.55

# --- Triple-barrier labeling params ---
# Barriers are sized as multiples of EWMA return volatility (not fixed %),
# so they adapt to each pair's current regime.
PT_MULT = 2.0      # take-profit barrier = vol * this
SL_MULT = 2.0      # stop-loss barrier = vol * this (1.0 => symmetric 1:1 payoff)
VOL_SPAN = 50      # EWMA span (bars) for the volatility estimate

# --- Feature selection ---
FEATURE_TOP_K = 15  # keep only the top-K most important features (reduces overfitting)

# --- Position sizing / risk (edit ACCOUNT_EQUITY to your real balance) ---
ACCOUNT_EQUITY = 10.0     # placeholder — set to your actual account size
RISK_PCT_PER_TRADE = 0.01    # risk 1% of equity if the stop is hit
KELLY_MULTIPLIER = 0.5       # half-Kelly (safer than full Kelly)
KELLY_CAP = 0.25             # hard ceiling on the Kelly fraction regardless of edge

# PH time = UTC+8. Killzones roughly matching common SMC session convention.
# (hour_ph is 0-23, half-open interval [start, end))
SESSIONS_PH = {
    "asian":  (7, 10),   # Tokyo/HK open
    "london": (15, 18),  # London open
    "ny":     (20, 23),  # New York open
}

MODEL_DIR = "models"
DATA_DIR = "data"
SIGNALS_DIR = "signals"
REPORTS_DIR = "reports"