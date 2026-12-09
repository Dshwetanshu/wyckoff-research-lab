"""
Performance metrics for the backtest score cards.

compute_metrics(trades, equity) uses the `trades` and `equity` dataframes
returned by run_backtest(). All percentages are plain numbers (12.5 = 12.5%).

Keys:
  strategy_return   total compounded return of the strategy over the period
  buy_hold_return   total return of simply holding the stock
  win_rate          % of closed trades with a positive return
  num_trades        number of closed trades
  max_drawdown      largest peak-to-trough fall of the strategy (negative)
  avg_trade_return  average return per trade
  time_in_market    % of trading days the strategy actually held the stock
"""

import pandas as pd


def _total_return(series: pd.Series) -> float:
    """Growth-of-$1 series -> total % return."""
    return (series.iloc[-1] / series.iloc[0] - 1) * 100


def max_drawdown(series: pd.Series) -> float:
    """Largest % fall from a running peak (0 or negative)."""
    running_peak = series.cummax()
    return ((series / running_peak - 1).min()) * 100


def time_in_market(trades: pd.DataFrame, equity: pd.DataFrame) -> float:
    """
    % of trading days spent holding the stock.

    The backtest buys at the close of the entry day and earns returns from the
    next day through the exit day, so a held day is one with
    Entry Date < Date <= Exit Date. Day 0 has no return, so it is excluded
    from the total.
    """
    dates = pd.to_datetime(equity["Date"])
    total_days = len(dates) - 1
    if total_days <= 0 or trades.empty:
        return 0.0
    held = pd.Series(False, index=dates.index)
    for entry, exit_ in zip(pd.to_datetime(trades["Entry Date"]),
                            pd.to_datetime(trades["Exit Date"])):
        held |= (dates > entry) & (dates <= exit_)
    return held.sum() / total_days * 100


def compute_metrics(trades: pd.DataFrame, equity: pd.DataFrame) -> dict:
    has_trades = not trades.empty
    return {
        "strategy_return": float(_total_return(equity["Strategy"])),
        "buy_hold_return": float(_total_return(equity["Buy & Hold"])),
        "win_rate": float((trades["Return %"] > 0).mean() * 100) if has_trades else None,
        "num_trades": len(trades),
        "max_drawdown": float(max_drawdown(equity["Strategy"])),
        "avg_trade_return": float(trades["Return %"].mean()) if has_trades else None,
        "time_in_market": float(time_in_market(trades, equity)),
    }


def period_metrics(trades: pd.DataFrame, equity: pd.DataFrame, start, end) -> dict:
    """
    compute_metrics() for one slice of the backtest (e.g. 2025 only).

    The backtest is run once on the full history (so indicators like the
    200-day average are warmed up), then judged on the slice: the equity
    curve is rebased to $1 at the start of the slice, and only trades that
    were entered inside the slice count toward win rate and trade stats.
    """
    dates = pd.to_datetime(equity["Date"])
    start, end = pd.to_datetime(start), pd.to_datetime(end)
    # include the last day before the slice so the first day's return counts
    inside = (dates >= start) & (dates <= end)
    if inside.sum() < 2:
        return None
    first = inside.idxmax()
    rows = equity.loc[max(first - 1, 0): inside[::-1].idxmax()]
    entry = pd.to_datetime(trades["Entry Date"])
    sub_trades = trades[(entry >= start) & (entry <= end)]
    rows = rows.reset_index(drop=True)
    result = compute_metrics(sub_trades, rows)
    # days held in the slice count even if the trade started before it
    result["time_in_market"] = float(time_in_market(trades, rows))
    return result
