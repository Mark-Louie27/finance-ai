import numpy as np
import pandas as pd

from backtests import run_backtest
from metrics import annualization_periods


class _SequenceModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, X):
        p1 = self.probabilities[:len(X)]
        return np.column_stack([1 - p1, p1])


def _bars(probabilities):
    index = pd.date_range("2026-01-01", periods=len(probabilities), freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "close": [100.0, 102.0, 101.0][:len(probabilities)],
            "feature": np.arange(len(probabilities)),
        },
        index=index,
    )


def test_annualization_uses_crypto_calendar_and_interval_frequency():
    assert annualization_periods("1h", "fx") == 252 * 24
    assert annualization_periods("1h", "crypto") == 365 * 24
    assert annualization_periods("15m", "crypto") == 365 * 24 * 4
    assert annualization_periods("1d", "fx") == 252


def test_annualization_rejects_unsupported_intervals():
    with np.testing.assert_raises(ValueError):
        annualization_periods("7m", "fx")


def test_closed_trade_net_return_matches_compounded_entry_and_exit_costs():
    probabilities = [0.8, 0.4, 0.4]
    df = _bars(probabilities)
    model = _SequenceModel(probabilities)
    fee, slippage = 0.001, 0.0005
    cost = fee + slippage

    _, trades, _ = run_backtest(
        df, model, ["feature"], threshold=0.6,
        fee=fee, slippage=slippage, init_cash=10000,
        exit_buffer=0.1,
    )

    assert len(trades) == 1
    trade = trades.iloc[0]
    gross = 102.0 / 100.0 - 1
    assert trade["status"] == "closed"
    assert np.isclose(trade["net_return"], (1 + gross) * (1 - cost) ** 2 - 1)


def test_open_trade_is_marked_to_market_without_fake_exit_date():
    probabilities = [0.8, 0.8, 0.8]
    df = _bars(probabilities)
    model = _SequenceModel(probabilities)

    _, trades, _ = run_backtest(
        df, model, ["feature"], threshold=0.6,
        fee=0.001, slippage=0.0005, init_cash=10000,
        exit_buffer=0.1,
    )

    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["status"] == "open_mark_to_market"
    assert pd.isna(trade["exit_date"])
    assert trade["mark_price"] == 101.0
