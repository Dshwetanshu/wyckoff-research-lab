"""Price/volume signals for the standard Wyckoff model."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategyConfig:
    window: int = 40

    def __post_init__(self):
        if not isinstance(self.window, int) or not 2 <= self.window <= 252:
            raise ValueError('Window must be an integer between 2 and 252 trading days.')


def validate_prices(prices):
    required = ['Open', 'High', 'Low', 'Close', 'Volume']
    if prices.empty or not set(required).issubset(prices.columns):
        raise ValueError('Price data must contain Open, High, Low, Close and Volume.')
    df = prices[required].copy()
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError('Prices need unique, increasing trading dates.')
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Price data contains missing or non-finite values.')
    if (df[['Open', 'High', 'Low', 'Close']] <= 0).any().any() or (df.Volume < 0).any():
        raise ValueError('Prices must be positive and volume nonnegative.')
    if ((df.High < df[['Open', 'Close', 'Low']].max(axis=1)) |
            (df.Low > df[['Open', 'Close', 'High']].min(axis=1))).any():
        raise ValueError('OHLC values are inconsistent.')
    return df.astype(float)


def select_period(prices, start=None, end=None):
    df = validate_prices(prices)
    if start is not None: df = df.loc[pd.Timestamp(start):]
    if end is not None: df = df.loc[:pd.Timestamp(end)]
    if len(df) < 2:
        raise ValueError('Select a period containing at least two trading days.')
    return df


def generate_signals(prices, config=StrategyConfig(), start=None, end=None):
    """Reference specification: Spring/Breakout enter, Exit returns to cash.

    Original exit predicate and signal-day position are deliberately retained.
    Additive reference performance is not an executable portfolio return. Optional
    portfolio comparison executes these same targets at the next open.
    """
    df = select_period(prices, start, end)
    upper = df.Close.rolling(config.window).max()
    df['Range high'] = upper.shift(1)
    df['Range low'] = df.Close.rolling(config.window).min().shift(1)
    df['Average volume'] = df.Volume.rolling(config.window).mean()
    df['Spring'] = (df.Low < df['Range low']) & (df.Close > df['Range low']) & (df.Volume > df['Average volume'])
    df['Confirmation'] = (df.Close > df['Range high']) & (df.Volume > df['Average volume'])
    df['Exit'] = (df.Close < upper) & (df.Close.shift(1) > upper)
    direction = 0
    targets, events = [], []
    for _, row in df.iterrows():
        event = ''
        if row.Exit:
            if direction: direction, event = 0, 'Exit to cash'
        elif row.Spring or row.Confirmation:
            if not direction:
                direction = 1
                event = 'Spring entry' if row.Spring else 'Breakout entry'
        targets.append(direction); events.append(event)
    df['Target'], df['Event'] = targets, events
    return df


def run_standard(prices, config=StrategyConfig(), start=None, end=None):
    """Exact reference arithmetic, labelled as an aggregate score rather than equity."""
    signals = generate_signals(prices, config, start, end)
    daily = signals.Close.pct_change().fillna(0)
    strategy = daily * signals.Target
    curve = pd.DataFrame({'Wyckoff': strategy.cumsum(), 'Buy & hold': daily.cumsum()}, index=signals.index)
    metrics = {'Strategy score': float(strategy.sum()-1), 'Benchmark score': float(daily.sum()-1),
               'Entries': int((signals.Target.diff().fillna(signals.Target) == 1).sum()),
               'Exposure': float(signals.Target.mean()), 'Trading days': len(signals)}
    return {'signals': signals, 'curve': curve, 'metrics': metrics, 'basis': 'additive-reference'}
