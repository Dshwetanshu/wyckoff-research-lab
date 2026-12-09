"""Read the team's immutable demo snapshots or use the app's market-data loader."""
from pathlib import Path

import pandas as pd

from trading.market_data import load_prices


DATA = Path(__file__).resolve().parents[1] / 'data'
DEMO_TICKERS = ('META', 'AAPL', 'MSFT', 'NVDA', 'AMZN')


def load_snapshot(ticker):
    if ticker not in DEMO_TICKERS:
        raise ValueError('Choose one of the five bundled stocks.')
    return pd.read_csv(DATA / f'{ticker}.csv', parse_dates=['Date'])


def get_stock_data(ticker, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError('Choose an end date after the start date.')
    if ticker in DEMO_TICKERS and start >= pd.Timestamp('2020-01-01') and end <= pd.Timestamp('2025-12-31'):
        frame = load_snapshot(ticker)
        return frame.loc[frame.Date.between(start, end)].reset_index(drop=True)
    frame, _ = load_prices(ticker, start, end)
    return frame.loc[start:end].reset_index()
