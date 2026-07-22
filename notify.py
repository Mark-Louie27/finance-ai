"""
notify.py — Project Ferl: Telegram alerts for signals, paper trades, and
weekly retrain summaries.

SETUP (one-time):
    1. Message @BotFather on Telegram, send /newbot, follow the prompts.
       You'll get a bot token like "123456789:AAExxxxxxxxxxxxxxxxxxxxxxxxxxx".
    2. Message your new bot anything (so it can see your chat), then visit
       https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates in a browser --
       find "chat":{"id": ...} in the response. That number is your chat ID.
    3. Copy secrets_local.example.py to secrets_local.py (NOT tracked/shared)
       and fill in both values.

secrets_local.py is intentionally a separate file from config.py so your
bot token never ends up in code you share, post publicly, or paste into a
job listing / repo.
"""

import os

try:
    from secrets_local import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
except ImportError:
    TELEGRAM_BOT_TOKEN = os.environ.get("FERL_TELEGRAM_BOT_TOKEN")
    TELEGRAM_CHAT_ID = os.environ.get("FERL_TELEGRAM_CHAT_ID")


def _is_configured() -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    if "PUT_YOUR" in str(TELEGRAM_BOT_TOKEN):
        return False
    return True


def send_telegram(message: str) -> bool:
    """Sends a Markdown-formatted message. Returns True on success, False on
    any failure (never raises -- a notification failure should never crash
    a training or trading run)."""
    if not _is_configured():
        print("[notify] Telegram not configured -- skipping alert. "
              "See notify.py's docstring / secrets_local.example.py to set it up.")
        return False

    import requests
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url, data={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"[notify] Telegram send failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------

def format_signal_message(row: dict) -> str:
    emoji = "🟢" if row["signal"] == "LONG" else "🔴"
    return (
        f"{emoji} *{row['signal']}* signal — `{row['ticker']}`\n"
        f"Probability up: {row['proba_up']:.3f}\n"
        f"Entry: {row['entry_price']}  Stop: {row['stop_price']}  Target: {row['target_price']}\n"
        f"Kelly size: {row['size_units']:.4f} (kelly={row['kelly_fraction']:.4f})\n"
        f"Model AUC: {row.get('model_avg_auc', '—')}\n"
        f"Bar: {row['bar_time_ph']}"
    )


def format_position_opened(ticker: str, plan: dict) -> str:
    emoji = "🟢" if plan["direction"] == "LONG" else "🔴"
    return (
        f"{emoji} *OPENED* `{ticker}` {plan['direction']} (paper)\n"
        f"Entry: {plan['entry_price']}  Stop: {plan['stop_price']}  Target: {plan['target_price']}\n"
        f"Size: {plan['size_units']:.4f}  Kelly: {plan['kelly_fraction']:.4f}"
    )


def format_position_closed(trade: dict) -> str:
    won = trade["net_pnl"] > 0
    emoji = "✅" if won else "❌"
    return (
        f"{emoji} *CLOSED* `{trade['ticker']}` {trade['direction']} ({trade['reason']})\n"
        f"Net P&L: {trade['net_pnl']:+.2f}  ({trade['net_return_pct']:+.2%})"
    )


def format_weekly_summary(training_df, backtest_df=None) -> str:
    lines = ["📊 *Project Ferl — Weekly Retrain Summary*\n"]
    if training_df is not None and len(training_df):
        for _, r in training_df.iterrows():
            if "error" in r and isinstance(r.get("error"), str):
                lines.append(f"⚠️ `{r['ticker']}`: {r['error']}")
                continue
            auc = r.get("avg_auc_stacked", float("nan"))
            f1 = r.get("avg_f1_stacked", float("nan"))
            flag = "✅" if auc >= 0.55 else ("〰️" if auc >= 0.52 else "❌")
            lines.append(f"{flag} `{r['ticker']}`: AUC={auc:.3f}  F1={f1:.3f}")
    if backtest_df is not None and len(backtest_df):
        beat = (backtest_df.get("excess_vs_buy_hold", 0) > 0).sum()
        total = backtest_df["ticker"].notna().sum()
        lines.append(f"\n{beat}/{total} pairs beat buy-and-hold in backtest.")
    return "\n".join(lines)