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
    opens = [100.0, 103.0, 102.0, 101.0][:len(probabilities)]
    closes = [100.5, 102.0, 101.5, 100.5][:len(probabilities)]
    return pd.DataFrame(
        {"open": opens, "close": closes, "feature": np.arange(len(probabilities))},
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


def test_signal_executes_at_next_bar_open_not_signal_bar_close():
    probabilities = [0.8, 0.8, 0.4, 0.4]
    df = _bars(probabilities)
    model = _SequenceModel(probabilities)
    fee, slippage = 0.001, 0.0005
    cost = fee + slippage

    bt, trades, _ = run_backtest(
        df, model, ["feature"], threshold=0.6,
        fee=fee, slippage=slippage, init_cash=10000,
        exit_buffer=0.1,
    )

    assert bt["position"].tolist() == [0, 1, 1, 0]
    trade = trades.iloc[0]
    gross = 101.0 / 103.0 - 1
    assert trade["status"] == "closed"
    assert trade["entry_price"] == 103.0
    assert trade["exit_price"] == 101.0
    assert np.isclose(trade["gross_return"], gross)
    assert np.isclose(trade["net_return"], (1 + gross) * (1 - cost) ** 2 - 1)
    # The entry-bar gap is not earned; the position earns subsequent
    # open-to-open moves while it was already active.
    assert np.isclose(bt["strategy_return"].iloc[1], (1 - cost) - 1)
    assert np.isclose(bt["strategy_return"].iloc[2], 102.0 / 103.0 - 1)
    assert np.isclose(
        bt["strategy_return"].iloc[3],
        (101.0 / 102.0) * (1 - cost) - 1,
    )


def test_final_bar_signal_is_not_executed_inside_same_window():
    probabilities = [0.2, 0.2, 0.8]
    bt, trades, _ = run_backtest(
        _bars(probabilities), _SequenceModel(probabilities), ["feature"],
        threshold=0.6, fee=0.001, slippage=0.0005,
        init_cash=10000, exit_buffer=0.1,
    )
    assert bt["signal_position"].tolist() == [0, 0, 1]
    assert bt["position"].tolist() == [0, 0, 0]
    assert trades.empty


def test_open_trade_is_marked_to_market_without_fake_exit_date():
    probabilities = [0.8, 0.8, 0.8, 0.8]
    _, trades, _ = run_backtest(
        _bars(probabilities), _SequenceModel(probabilities), ["feature"],
        threshold=0.6, fee=0.001, slippage=0.0005,
        init_cash=10000, exit_buffer=0.1,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["status"] == "open_mark_to_market"
    assert pd.isna(trade["exit_date"])
    assert trade["entry_price"] == 103.0
    assert trade["mark_price"] == 101.0


def test_backtest_rejects_missing_open_prices():
    df = _bars([0.8, 0.4]).drop(columns=["open"])
    with np.testing.assert_raises_regex(ValueError, "missing required columns"):
        run_backtest(
            df, _SequenceModel([0.8, 0.4]), ["feature"],
            threshold=0.6, fee=0.001, slippage=0.0005, init_cash=10000,
        )
