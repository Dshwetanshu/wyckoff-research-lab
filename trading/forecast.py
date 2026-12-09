"""One-session-ahead forecasts from the frozen META close-price checkpoint."""
from pathlib import Path

import numpy as np
import pandas as pd


ASSETS = Path(__file__).resolve().parents[1] / 'data' / 'forecast'


def predict_close(windows, weights):
    """Predict one USD close per row, given only the preceding closes in that row."""
    low, span = float(weights['low']), float(weights['span'])
    scaled = ((windows - low) / span).astype(np.float32)
    kernel, recurrent, bias, head, intercept = (
        weights[name].astype(np.float64) for name in ('kernel', 'recurrent', 'bias', 'head', 'intercept')
    )
    hidden = np.zeros((len(windows), recurrent.shape[0]))
    state = np.zeros_like(hidden)

    def sigmoid(value):
        return np.exp(-np.logaddexp(0.0, -value))

    # Keras stores all four gates side by side in input, forget, candidate, output order.
    for close in scaled.T:
        gates = close[:, None] @ kernel + hidden @ recurrent + bias
        write, forget, candidate, output = np.split(gates, 4, axis=1)
        state = sigmoid(forget) * state + sigmoid(write) * np.tanh(candidate)
        hidden = sigmoid(output) * np.tanh(state)
    return (hidden @ head + intercept).ravel() * span + low


def evaluate_2025(closes, weights):
    window = int(weights['window'])
    cutoff = pd.Timestamp(str(weights['train_end']))
    if cutoff >= pd.Timestamp('2025-01-01'):
        raise ValueError('The checkpoint must predate the 2025 evaluation.')
    if not closes.index.is_unique or not closes.index.is_monotonic_increasing:
        raise ValueError('The price snapshot needs unique dates in chronological order.')
    warmup = closes.loc[:'2024-12-31'].tail(window)
    actual = closes.loc['2025-01-01':'2025-12-31']
    if len(warmup) != window or actual.empty:
        raise ValueError('The price snapshot has insufficient history for the 2025 evaluation.')
    history = pd.concat([warmup, actual]).to_numpy(dtype=float)
    if not np.isfinite(history).all() or (history <= 0).any():
        raise ValueError('The price snapshot contains an invalid close.')
    # For the first target this stops at the last 2024 close, then advances by one session.
    windows = np.lib.stride_tricks.sliding_window_view(history[:-1], window)
    return pd.DataFrame({'Actual close': actual, 'LSTM forecast': predict_close(windows, weights),
                         'Previous close': windows[:, -1]}, index=actual.index)


def load_2025_forecast():
    closes = pd.read_csv(ASSETS / 'meta_close.csv', parse_dates=['Date'], index_col='Date')['Close']
    with np.load(ASSETS / 'meta_close_lstm.npz', allow_pickle=False) as weights:
        result = evaluate_2025(closes, weights)
        return result, str(weights['train_end']), int(weights['epoch']), int(weights['window'])
