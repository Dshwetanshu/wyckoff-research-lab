"""Replay the five Round 44 checkpoints on META's 2025 trading sessions."""
from pathlib import Path

import numpy as np
import pandas as pd


ASSETS = Path(__file__).resolve().parents[1] / 'data' / 'forecast'
FEATURES = ('Close', 'relative_volume_20d', 'log_volume', 'nasdaq100_return_pct')


def predict_moves(windows, weights):
    """Return each checkpoint's predicted daily close change in USD (days × models)."""
    normalized = np.empty(windows.shape, dtype=np.float32)
    normalized[:, :, 0] = (windows[:, :, 0] - weights['price_min']) / weights['price_span']
    normalized[:, :, 1:] = (windows[:, :, 1:] - weights['means']) / weights['stds']

    outputs = []
    for kernel, recurrent, bias, head, intercept in zip(
        weights['kernel'], weights['recurrent'], weights['bias'], weights['head'], weights['intercept'],
        strict=True,
    ):
        hidden = np.zeros((len(windows), recurrent.shape[0]), dtype=np.float32)
        cell = np.zeros_like(hidden)
        for frame in normalized.transpose(1, 0, 2):
            gates = frame @ kernel + hidden @ recurrent + bias
            write, forget, candidate, output = np.split(gates, 4, axis=1)
            cell = sigmoid(forget) * cell + sigmoid(write) * np.tanh(candidate)
            hidden = sigmoid(output) * np.tanh(cell)
        change = (hidden @ head + intercept).ravel().astype(np.float64)
        outputs.append(change * weights['change_std'] + weights['change_mean'])
    return np.column_stack(outputs)


def sigmoid(value):
    return np.exp(-np.logaddexp(0.0, -value))


def evaluate_2025(inputs, weights):
    window = int(weights['window'])
    cutoff = pd.Timestamp(str(weights['train_end']))
    if cutoff != pd.Timestamp('2024-12-31') or tuple(weights['features']) != FEATURES:
        raise ValueError('Unexpected META checkpoint or feature order.')
    if not inputs.index.is_unique or not inputs.index.is_monotonic_increasing:
        raise ValueError('META inputs must have unique dates in chronological order.')
    before = inputs.loc[:cutoff].tail(window)
    actual = inputs.loc['2025-01-01':'2025-12-31', 'Close']
    if len(before) != window or before.index[-1] != cutoff or actual.empty:
        raise ValueError('The input snapshot needs a full 30-session warmup and the 2025 evaluation dates.')
    history = pd.concat([before, inputs.loc[actual.index]]).loc[:, list(FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(history).all():
        raise ValueError('The META input snapshot contains missing or non-finite values.')

    # Window i ends with the preceding session, including across the 2024–2025 boundary.
    windows = np.lib.stride_tricks.sliding_window_view(history[:-1], window, axis=0).swapaxes(1, 2)
    previous = windows[:, -1, 0]
    changes = predict_moves(windows, weights)
    return pd.DataFrame({'Actual close': actual, 'LSTM forecast': previous + changes.mean(axis=1),
                         'Previous close': previous}, index=actual.index)


def load_2025_forecast():
    inputs = pd.read_csv(ASSETS / 'meta_lstm_inputs.csv', parse_dates=['Date'], index_col='Date')
    with np.load(ASSETS / 'meta_lstm_ensemble.npz', allow_pickle=False) as weights:
        daily = evaluate_2025(inputs, weights)
        return daily, str(weights['train_end']), int(weights['epoch']), int(weights['window'])
