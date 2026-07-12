"""
risk.py — Project Ferl quant upgrade #2: position sizing.

Turns a bare probability into an actual suggested size, instead of a flat
LONG/SHORT flag. Two pieces:

  1. kelly_fraction() — scales conviction by edge. A 0.56 probability with a
     1:1 payoff and a 0.70 probability with a 1:1 payoff should NOT get the
     same size; Kelly formalizes that. We use HALF-Kelly by default and cap
     it, because full Kelly is well known to be too aggressive for real
     (non-i.i.d., regime-shifting) markets — your model's probability
     estimate is noisy, and full Kelly punishes overestimation severely.

  2. position_size() — converts that conviction into units, sized so a stop-
     out only costs a fixed % of account equity (the "risk 1-2% per trade"
     rule most risk management is built on).
"""


def kelly_fraction(win_prob: float, payoff_ratio: float,
                    kelly_multiplier: float = 0.5, cap: float = 0.25) -> float:
    """
    Classic Kelly: f* = p - (1-p)/b, where b = payoff_ratio (reward:risk).

    kelly_multiplier: fraction of full Kelly to use (0.5 = half-Kelly,
        the common industry-standard haircut for parameter uncertainty).
    cap: absolute ceiling on the returned fraction, regardless of Kelly's
        output — a hard backstop against a bad probability estimate blowing
        up position size.

    Returns 0.0 if there's no edge (f* <= 0) or invalid payoff ratio.
    """
    if payoff_ratio <= 0:
        return 0.0
    p = win_prob
    b = payoff_ratio
    f_star = p - (1 - p) / b
    if f_star <= 0:
        return 0.0
    scaled = f_star * kelly_multiplier
    return min(scaled, cap)


def position_size(account_equity: float, risk_pct_per_trade: float,
                   entry_price: float, stop_price: float,
                   kelly_scalar: float = 1.0) -> float:
    """
    Fixed-fractional risk sizing, scaled by conviction.

    risk_pct_per_trade: max % of equity you're willing to lose if the stop
        is hit, e.g. 0.01 = 1%.
    kelly_scalar: output of kelly_fraction() / cap — used as a 0..1
        multiplier so low-conviction signals get smaller size, not the full
        risk allocation.

    Returns position size in BASE UNITS (e.g. for a forex pair, this is
    units of base currency notional / entry price — convert to lots
    yourself based on your broker's lot size, since that varies).
    """
    stop_distance = abs(entry_price - stop_price)
    if stop_distance <= 0:
        return 0.0
    risk_amount = account_equity * risk_pct_per_trade * kelly_scalar
    return risk_amount / stop_distance


def summarize_trade_plan(direction: str, entry_price: float, stop_dist_pct: float,
                          tp_dist_pct: float, win_prob: float, account_equity: float,
                          risk_pct_per_trade: float, kelly_multiplier: float = 0.5,
                          kelly_cap: float = 0.25) -> dict:
    """Bundles stop/target prices, Kelly conviction, and position size into
    one dict — this is what generate_signals.py attaches to each signal."""
    payoff_ratio = tp_dist_pct / stop_dist_pct if stop_dist_pct > 0 else 0.0

    if direction == "LONG":
        stop_price = entry_price * (1 - stop_dist_pct)
        target_price = entry_price * (1 + tp_dist_pct)
        p = win_prob
    elif direction == "SHORT":
        stop_price = entry_price * (1 + stop_dist_pct)
        target_price = entry_price * (1 - tp_dist_pct)
        p = 1 - win_prob
    else:
        return {"direction": "NO TRADE", "size_units": 0.0}

    k = kelly_fraction(p, payoff_ratio, kelly_multiplier, kelly_cap)
    size = position_size(account_equity, risk_pct_per_trade, entry_price, stop_price, k)

    return {
        "direction": direction,
        "entry_price": round(entry_price, 5),
        "stop_price": round(stop_price, 5),
        "target_price": round(target_price, 5),
        "payoff_ratio": round(payoff_ratio, 2),
        "kelly_fraction": round(k, 4),
        "risk_amount": round(account_equity * risk_pct_per_trade * k, 2),
        "size_units": round(size, 4),
    }