"""Hand-computed financial cases and causality checks, with no network."""
import numpy as np
import pandas as pd
import pytest
from trading.strategy import StrategyConfig, generate_signals, validate_prices
from trading.backtest import ExecutionConfig, run_backtest


def bars(closes, volumes=None, lows=None):
    close = np.asarray(closes, dtype=float)
    return pd.DataFrame({'Open': close, 'High': close+1, 'Low': close-1 if lows is None else lows,
                         'Close': close, 'Volume': volumes or [100]*len(close)},
                        index=pd.bdate_range('2024-01-01', periods=len(close)))


def ledger_signals(prices, targets):
    return prices.assign(Target=targets, Event=['test signal']*len(prices))


def test_standard_signal_boundaries_and_long_cash_positions():
    prices = bars([10,11,12,10.5,13,12,11], [100,100,100,200,300,100,100], [9,10,11,9,12,11,10])
    sig = generate_signals(prices, StrategyConfig(3))
    assert sig.iloc[3]['Range low'] == 10  # NOT historical daily low 9
    assert sig.iloc[3]['Range high'] == 12
    assert sig.iloc[3].Spring
    assert sig.iloc[4].Confirmation  # including today would make this impossible
    assert sig.Target.tolist() == [0,0,0,1,1,1,1]
    assert not sig.iloc[:3].Spring.any()


def test_future_mutations_do_not_change_past_signals():
    original = bars([10,11,12,10.5,13,12,11,10,15], [100,100,100,200,300,100,100,100,500])
    changed = original.copy()
    changed.iloc[6:, :4] *= 2
    pd.testing.assert_frame_equal(generate_signals(original, StrategyConfig(3)).iloc[:6],
                                  generate_signals(changed, StrategyConfig(3)).iloc[:6])


def test_warmup_has_no_inherited_position():
    prices = bars([10,11,12,10.5,13,12,11], [100,100,100,200,300,100,100], [9,10,11,9,12,11,10])
    sig = generate_signals(prices, StrategyConfig(3), prices.index[5])
    assert sig['Range high'].isna().all()
    assert sig.Target.tolist() == [0,0]


def test_standard_reference_keeps_original_exit_predicate():
    prices = bars([10,11,12,10.5,11], [100,100,100,200,100], [9,10,11,9,10])
    sig = generate_signals(prices, StrategyConfig(3))
    assert sig.iloc[3].Target == 1
    assert sig.iloc[4].Target == 1
    assert not sig.Exit.any()


def test_breakout_from_flat_enters_standard_long():
    prices = bars([10,11,12,13,14], [100,100,100,200,300])
    sig = generate_signals(prices, StrategyConfig(3))
    assert sig.Confirmation.any() and sig.Target.iloc[-1] == 1


def test_next_open_long_reversal_and_short_pnl_reconcile():
    prices = bars([10,12,15,10])
    signals = ledger_signals(prices, [1,-1,-1,1])
    result = run_backtest(signals, ExecutionConfig(1200,1,0,0,0))
    trades = result['trades']
    assert len(trades) == 2
    assert trades.iloc[0]['Entry price'] == 12  # not same-day signal close 10
    assert trades.iloc[0]['Gross P&L'] == 300
    assert trades.iloc[1]['Direction'] == 'Short'
    assert trades.iloc[1]['Gross P&L'] == 500
    assert result['metrics']['Final equity'] == 2000
    assert result['curve'].Shares.tolist() == [0,100,-100,0]
    assert trades['Net P&L'].sum() == 2000-1200
    assert result['metrics']['Buy & hold return'] == 0
    assert result['fills'].iloc[-1].Reason == 'End of selected period'


def test_flat_prices_costs_and_borrow_reduce_equity():
    sig = ledger_signals(bars([100]*5), [-1,-1,-1,-1,0])
    free = run_backtest(sig, ExecutionConfig(10000,1,0,0,0))
    costly = run_backtest(sig, ExecutionConfig(10000,1,10,10,.365))
    assert free['metrics']['Total return'] == 0
    assert costly['metrics']['Total return'] < 0
    assert costly['metrics']['Fees'] > 0 and costly['metrics']['Borrow cost'] > 0
    assert costly['trades']['Net P&L'].sum() == pytest.approx(costly['metrics']['Final equity']-10000)
    # Directional slippage: short sell below reference, cover above reference.
    assert costly['trades'].iloc[0]['Entry price'] == pytest.approx(99.9)
    assert costly['trades'].iloc[0]['Exit price'] == pytest.approx(100.1)


def test_long_whole_share_budget_and_benchmark_first_day_drawdown():
    sig = ledger_signals(bars([100,100,100]), [1,1,1])
    result = run_backtest(sig, ExecutionConfig(1000,1,100,100,0))
    assert result['trades'].iloc[0].Shares == 9
    assert result['curve'].Cash.min() >= 0
    assert result['curve'].Drawdown.iloc[1] < 0


def test_no_trades_and_insufficient_capital_are_honest():
    sig = ledger_signals(bars([100,101,102]), [0,0,0])
    result = run_backtest(sig)
    assert result['metrics']['Total return'] == 0
    assert result['metrics']['Win rate'] is None
    assert result['trades'].empty
    tiny = run_backtest(ledger_signals(bars([100]*3), [1,1,1]), ExecutionConfig(1,1,0,0,0))
    assert tiny['trades'].empty


def test_final_day_signal_cannot_trade():
    result = run_backtest(ledger_signals(bars([10,11,12]), [0,0,1]))
    assert result['fills'].empty


def test_unaffordable_order_is_not_retried_on_a_later_day():
    sig = ledger_signals(bars([10,200,20,20]), [1,1,1,1])
    result = run_backtest(sig, ExecutionConfig(100,1,0,0,0))
    assert result['fills'].empty


def test_short_gap_can_exceed_capital_and_halts():
    sig = ledger_signals(bars([10,10,30,40,20]), [-1,-1,1,1,1])
    result = run_backtest(sig, ExecutionConfig(100,1,0,0,0))
    assert result['metrics']['Insolvent']
    assert result['metrics']['Final equity'] == -100
    assert len(result['trades']) == 1


@pytest.mark.parametrize('kwargs',[{'window':1},{'window':253},{'window':3.5}])
def test_invalid_strategy_parameters(kwargs):
    with pytest.raises(ValueError): StrategyConfig(**kwargs)


def test_invalid_prices_and_configuration():
    bad = bars([10,11]); bad.iloc[0,0] = np.nan
    with pytest.raises(ValueError): validate_prices(bad)
    with pytest.raises(ValueError): ExecutionConfig(fee_bps=-1)
    with pytest.raises(ValueError): ExecutionConfig(initial_cash=float('nan'))
    with pytest.raises(ValueError): generate_signals(bars([10]))
