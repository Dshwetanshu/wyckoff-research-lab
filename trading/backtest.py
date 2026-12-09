"""Share-and-cash ledger. Close decisions execute at the NEXT available open."""
from dataclasses import asdict, dataclass
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionConfig:
    initial_cash: float = 10000.0
    allocation: float = 0.95
    fee_bps: float = 5.0
    slippage_bps: float = 5.0
    borrow_apr: float = 0.03

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('Execution parameters must be finite.')
        if self.initial_cash <= 0 or not 0 < self.allocation <= 1:
            raise ValueError('Capital must be positive; allocation must be in (0, 1].')
        if not 0 <= self.fee_bps <= 100 or not 0 <= self.slippage_bps <= 100 or not 0 <= self.borrow_apr <= 1:
            raise ValueError('Costs must be nonnegative and within the supported limits.')


TRADE_COLUMNS = ['Direction', 'Signal date', 'Entry date', 'Exit signal date', 'Exit date',
                 'Shares', 'Entry price', 'Exit price', 'Gross P&L', 'Fees', 'Borrow cost', 'Net P&L',
                 'Entry reason', 'Exit reason']
FILL_COLUMNS = ['Date', 'Signal date', 'Action', 'Shares', 'Price', 'Fee', 'Reason']


def _simulate(signals, config, benchmark=False):
    cash, qty, opened = config.initial_cash, 0, None
    daily, fills, trades = [], [], []
    fee, slip = config.fee_bps / 10000, config.slippage_bps / 10000
    total_fees, total_borrow, insolvent = 0.0, 0.0, False

    def fill(date, signed_qty, mid, signal_date, reason):
        nonlocal cash, total_fees
        price = mid * (1 + slip * np.sign(signed_qty))
        cost = abs(signed_qty) * price * fee
        cash -= signed_qty * price + cost
        total_fees += cost
        fills.append({'Date': date, 'Signal date': signal_date,
                      'Action': 'Buy' if signed_qty > 0 else 'Sell', 'Shares': abs(signed_qty),
                      'Price': price, 'Fee': cost, 'Reason': reason})
        return price, cost

    def close_position(date, mid, signal_date, reason):
        nonlocal qty, opened
        exit_price, exit_fee = fill(date, -qty, mid, signal_date, reason)
        gross = qty * (exit_price - opened['price'])
        fees = opened['fee'] + exit_fee
        trades.append({'Direction': 'Long' if qty > 0 else 'Short',
                       'Signal date': opened['signal_date'], 'Entry date': opened['date'],
                       'Exit signal date': signal_date, 'Exit date': date, 'Shares': abs(qty),
                       'Entry price': opened['price'], 'Exit price': exit_price,
                       'Gross P&L': gross, 'Fees': fees, 'Borrow cost': opened['borrow'],
                       'Net P&L': gross - fees - opened['borrow'],
                       'Entry reason': opened['reason'], 'Exit reason': reason})
        qty, opened = 0, None

    rows = list(signals.iterrows())
    for i, (date, row) in enumerate(rows):
        # Charge overnight short borrow on prior close notional, using calendar days.
        if qty < 0 and i:
            days = (date - rows[i-1][0]).days
            cost = abs(qty) * rows[i-1][1].Close * config.borrow_apr * days / 365
            cash -= cost
            total_borrow += cost
            opened['borrow'] += cost
        # A signal is one order, not a standing instruction retried at every later open.
        target = int(np.sign(qty))
        if benchmark and i == 0:
            target = 1
        elif not benchmark and i:
            previous_target = int(rows[i-2][1].Target) if i >= 2 else 0
            if int(rows[i-1][1].Target) != previous_target:
                target = int(rows[i-1][1].Target)
        signal_date = rows[i-1][0] if i else pd.NaT
        reason = 'Buy & hold' if benchmark else (rows[i-1][1].Event or 'Maintain target' if i else '')
        if insolvent or cash + qty * row.Open <= 0:
            target, insolvent, reason = 0, True, 'Equity exhausted: stop trading'
        if target != int(np.sign(qty)):
            if qty:
                close_position(date, row.Open, signal_date, reason)
            if target and cash > 0:
                entry_price = row.Open * (1 + slip * target)
                shares = math.floor(cash * config.allocation / (entry_price * (1 + fee)))
                if not benchmark and i and 'Risk stop' in signals:
                    threshold = rows[i-1][1]['Risk stop']
                    risk = entry_price - threshold
                    if not np.isfinite(risk) or risk <= 0:
                        shares = 0
                    else:
                        budget = cash * rows[i-1][1]['Risk fraction']
                        shares = min(shares, math.floor(budget / (risk + entry_price * fee)))
                if shares > 0:
                    qty = shares * target
                    price, entry_fee = fill(date, qty, row.Open, signal_date, reason)
                    opened = {'date': date, 'signal_date': signal_date, 'price': price,
                              'fee': entry_fee, 'borrow': 0.0, 'reason': reason}
        # Pre-declared final-close liquidation for both strategies. Last close signals do not trade.
        if i == len(rows)-1 and qty:
            close_position(date, row.Close, pd.NaT, 'End of selected period')
        equity = cash + qty * row.Close
        insolvent |= equity <= 0
        daily.append({'Date': date, 'Cash': cash, 'Shares': qty, 'Equity': equity,
                      'Position': int(np.sign(qty)), 'Fees': total_fees, 'Borrow cost': total_borrow})
    curve = pd.DataFrame(daily).set_index('Date')
    # Include starting cash in the high-water mark, so first-day losses count.
    curve['Drawdown'] = curve.Equity / curve.Equity.cummax().clip(lower=config.initial_cash) - 1
    return curve, pd.DataFrame(trades, columns=TRADE_COLUMNS), pd.DataFrame(fills, columns=FILL_COLUMNS), insolvent


def run_backtest(signals, config=ExecutionConfig()):
    if len(signals) < 2 or not {'Target', 'Event'}.issubset(signals.columns):
        raise ValueError('Backtest requires at least two days of generated signals.')
    curve, trades, fills, insolvent = _simulate(signals, config)
    benchmark, _, _, _ = _simulate(signals, config, benchmark=True)
    curve['Buy & hold'] = benchmark.Equity
    net = curve.Equity.iloc[-1] / config.initial_cash - 1
    benchmark_return = benchmark.Equity.iloc[-1] / config.initial_cash - 1
    metrics = {'Total return': float(net), 'Buy & hold return': float(benchmark_return),
               'Excess return (pp)': float(100 * (net - benchmark_return)),
               'Max drawdown': float(curve.Drawdown.min()), 'Closed trades': len(trades),
               'Win rate': float((trades['Net P&L'] > 0).mean()) if len(trades) else None,
               'Final equity': float(curve.Equity.iloc[-1]), 'Fees': float(curve.Fees.iloc[-1]),
               'Borrow cost': float(curve['Borrow cost'].iloc[-1]), 'Insolvent': bool(insolvent)}
    return {'signals': signals, 'curve': curve, 'trades': trades, 'fills': fills,
            'metrics': metrics, 'execution': asdict(config)}
