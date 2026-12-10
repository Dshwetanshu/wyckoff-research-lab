"""
Wyckoff signal logic and trade simulation: two models.

Main entry point:
    signals, trades, equity = run_backtest(df, model="baseline" or "enhanced", ...)

Input df: Date | Open | High | Low | Close | Volume  (from stocks/data.py)

Outputs (same format for both models):
    signals : Date | Signal (BUY/SELL) | Type | Price   <- executed trades only,
              for the buy/sell markers on the price chart
    trades  : Entry Date | Entry Price | Entry Reason |
              Exit Date | Exit Price | Exit Reason | Return % | Days Held
    equity  : Date | Strategy | Buy & Hold   (growth of $1)

Shared rules for both models
----------------------------
- Long only, one position at a time, all-in.
- Enter at the close of the signal day; earn returns from the next day
  (no look-ahead). Returns are compounded.
- Trend filter (optional): only buy when Close is above its 200-day average.
  Wyckoff bought in the markup phase, not during a markdown, so this
  skips springs and breakouts that happen inside a downtrend.
- All range and volume levels use data up to the PREVIOUS day.
"""

import pandas as pd

TREND_DAYS = 200
TRADE_COLUMNS = ["Entry Date", "Entry Price", "Entry Reason", "Exit Date",
                 "Exit Price", "Exit Reason", "Return %", "Days Held"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _trend_ok(d: pd.DataFrame, use_trend_filter: bool) -> pd.Series:
    if not use_trend_filter:
        return pd.Series(True, index=d.index)
    return d["Close"] > d["Close"].rolling(TREND_DAYS).mean()


def _finish(d: pd.DataFrame, trades: list, strategy_value: list):
    """Build the three output dataframes."""
    trades = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    equity = pd.DataFrame({
        "Date": d["Date"].values,
        "Strategy": strategy_value,
        "Buy & Hold": (d["Close"] / d["Close"].iloc[0]).values,
    })
    buys = trades[["Entry Date", "Entry Reason", "Entry Price"]].set_axis(
        ["Date", "Type", "Price"], axis=1).assign(Signal="BUY")
    sells = trades[["Exit Date", "Exit Reason", "Exit Price"]].set_axis(
        ["Date", "Type", "Price"], axis=1).assign(Signal="SELL")
    signals = (pd.concat([buys, sells])[["Date", "Signal", "Type", "Price"]]
                 .sort_values("Date", kind="stable").reset_index(drop=True))
    return signals, trades, equity


def _trade(entry: dict, row, exit_price: float, exit_reason: str) -> dict:
    return {
        "Entry Date": entry["date"], "Entry Price": entry["price"],
        "Entry Reason": entry["reason"],
        "Exit Date": row["Date"], "Exit Price": exit_price,
        "Exit Reason": exit_reason,
        "Return %": (exit_price / entry["price"] - 1) * 100,
        "Days Held": (row["Date"] - entry["date"]).days,
    }


# ---------------------------------------------------------------------------
# PROFESSOR'S BASELINE MODEL (from RichardWyckoff_Assignment.ipynb)
# ---------------------------------------------------------------------------
def baseline_range(df: pd.DataFrame, window: int = 40):
    """The baseline's trading range: highest and lowest Close of the previous `window` days.
    Shared with the Ask Wyckoff stock chart, so both show the same levels."""
    return (df["Close"].rolling(window).max().shift(1),
            df["Close"].rolling(window).min().shift(1))


def baseline_backtest(df: pd.DataFrame, window: int = 40, use_trend_filter: bool = False):
    """
    Entry rules are the same as the professor's notebook:
      Range        : rolling max/min of Close over `window` days
      Spring (BUY) : Low dips below yesterday's range low, Close recovers above
                     it, Volume above its `window`-day average
      Breakout(BUY): Close above yesterday's range high, Volume above average

    Exit, following the notebook's stated intent ("exit when price drops back
    into the range"):
      - after a breakout: sell if Close falls back below the range high that
        was broken (a new breakout while holding raises this level)
      - after a spring: sell if Close falls below the spring day's low
        (the spring failed)

    Fixed from the original notebook:
      1. Its exit compared yesterday's close to a range high that already
         included yesterday's close, so it could never fire.
      2. Look-ahead: a signal known at today's close earned today's return.
      3. Returns were summed (cumsum) and then had 1 subtracted again.
    """
    if len(df) <= window + 2:
        raise ValueError(f"Need more than {window + 2} trading days of data.")

    d = df.copy()
    prev_high, prev_low = baseline_range(d, window)
    above_avg_volume = d["Volume"] > d["Volume"].rolling(window).mean()
    trend = _trend_ok(d, use_trend_filter)

    spring = (d["Low"] < prev_low) & (d["Close"] > prev_low) & above_avg_volume
    breakout = (d["Close"] > prev_high) & above_avg_volume

    trades, strategy_value = [], [1.0]
    entry, exit_level, exit_reason = None, None, None
    last = len(d) - 1

    for i in range(1, len(d)):
        row, prev_close = d.iloc[i], d["Close"].iloc[i - 1]
        day_return = 0.0

        if entry is not None:
            day_return = row["Close"] / prev_close - 1
            if row["Close"] < exit_level or i == last:
                reason = exit_reason if row["Close"] < exit_level else "End of period"
                trades.append(_trade(entry, row, row["Close"], reason))
                entry = None
            elif breakout.iloc[i]:
                exit_level = max(exit_level, prev_high.iloc[i])
                exit_reason = "Back into range"

        elif i < last and trend.iloc[i] and (spring.iloc[i] or breakout.iloc[i]):
            reason = "Spring" if spring.iloc[i] else "Breakout"
            entry = {"date": row["Date"], "price": row["Close"], "reason": reason}
            if reason == "Spring":
                exit_level, exit_reason = row["Low"], "Spring failed"
            else:
                exit_level, exit_reason = prev_high.iloc[i], "Back into range"

        strategy_value.append(strategy_value[-1] * (1 + day_return))

    return _finish(d, trades, strategy_value)


# ---------------------------------------------------------------------------
# OUR ENHANCED MODEL
# ---------------------------------------------------------------------------
def enhanced_backtest(df: pd.DataFrame, lookback: int = 30, max_range_pct: float = 0.20,
                      volume_mult: float = 1.5, stop_loss: float = 0.08,
                      trailing_stop: float = 0.15, use_trend_filter: bool = True):
    """
    Trading range : over the last `lookback` days, the band between the
                    lowest low (support) and highest high (resistance) is no
                    wider than `max_range_pct` -> sideways accumulation.
    Spring (BUY)  : inside a range, Low dips below support but Close
                    recovers above it (shakeout before markup).
    Sign of Strength (BUY): Close above resistance on volume >=
                    `volume_mult` x its 20-day average (markup begins).
    Exits:
      - Stop-loss: price falls `stop_loss` below entry (the setup failed).
      - Trailing stop: price falls `trailing_stop` below the highest close
        since entry, so winners can keep running in a strong markup.
      - Sign of Weakness: Close below support on high volume (markdown).
    If the stock gaps below a stop, the exit is at the open.
    """
    if len(df) <= lookback + 21:
        raise ValueError(f"Need more than {lookback + 21} trading days of data.")

    d = df.copy()
    support = d["Low"].rolling(lookback).min().shift(1)
    resistance = d["High"].rolling(lookback).max().shift(1)
    in_range = (resistance - support) / support <= max_range_pct
    volume_ratio = d["Volume"] / d["Volume"].rolling(20).mean().shift(1)
    high_volume = volume_ratio >= volume_mult
    trend = _trend_ok(d, use_trend_filter)

    spring = in_range & (d["Low"] < support) & (d["Close"] > support)
    strength = in_range & (d["Close"] > resistance) & high_volume
    weakness = (d["Close"] < support) & high_volume

    trades, strategy_value = [], [1.0]
    entry, peak = None, None
    last = len(d) - 1

    for i in range(1, len(d)):
        row, prev_close = d.iloc[i], d["Close"].iloc[i - 1]
        day_return = 0.0

        if entry is not None:
            fixed_stop = entry["price"] * (1 - stop_loss)
            trail_stop = peak * (1 - trailing_stop)
            stop = max(fixed_stop, trail_stop)
            exit_price = exit_reason = None

            if row["Low"] <= stop:
                exit_price = min(row["Open"], stop)
                exit_reason = (f"Trailing stop ({trailing_stop:.0%})" if trail_stop > fixed_stop
                               else f"Stop-loss ({stop_loss:.0%})")
            elif weakness.iloc[i]:
                exit_price, exit_reason = row["Close"], "Sign of Weakness"
            elif i == last:
                exit_price, exit_reason = row["Close"], "End of period"

            if exit_price is not None:
                day_return = exit_price / prev_close - 1
                trades.append(_trade(entry, row, exit_price, exit_reason))
                entry = None
            else:
                day_return = row["Close"] / prev_close - 1
                peak = max(peak, row["Close"])

        elif i < last and trend.iloc[i] and (spring.iloc[i] or strength.iloc[i]):
            reason = "Spring" if spring.iloc[i] else "Sign of Strength"
            entry = {"date": row["Date"], "price": row["Close"], "reason": reason}
            peak = row["Close"]

        strategy_value.append(strategy_value[-1] * (1 + day_return))

    return _finish(d, trades, strategy_value)


def run_backtest(df: pd.DataFrame, model: str = "baseline", **params):
    """model="baseline" (professor's) or "enhanced" (ours)."""
    if model == "baseline":
        return baseline_backtest(df, **params)
    if model == "enhanced":
        return enhanced_backtest(df, **params)
    raise ValueError(f"Unknown model: {model}")
