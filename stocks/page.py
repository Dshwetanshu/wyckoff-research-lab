"""Integrate the stock_tab.zip strategies into the app's sidebar workspaces."""
from datetime import date

import pandas as pd
import streamlit as st

from stocks.data import DEMO_TICKERS, get_stock_data, load_snapshot
from stocks.metrics import period_metrics
from stocks.results_ui import MODELS, render_backtest_results, render_trades
from stocks.wyckoff import run_backtest


def render_team_backtest():
    a, b, c = st.columns(3)
    choice = a.selectbox('Stock', (*DEMO_TICKERS, 'Other'), key='team_stock')
    ticker = a.text_input('Ticker symbol', key='team_ticker').strip().upper() if choice == 'Other' else choice
    start = b.date_input('Start', date(2020, 1, 1), key='team_start')
    end = c.date_input('End', date(2025, 12, 31), key='team_end')
    if not ticker:
        st.info('Enter a ticker symbol to run the comparison.')
        return
    try:
        frame = get_stock_data(ticker, start, end)
    except ValueError as err:
        st.error(str(err))
        return
    render_backtest_results(frame, ticker)


@st.cache_data(show_spinner=False)
def score_team_2025(ticker):
    frame = load_snapshot(ticker)
    summary, entries = [], {}
    for label, model in MODELS.items():
        _, trades, equity = run_backtest(frame, model)
        result = period_metrics(trades, equity, '2025-01-01', '2025-12-31')
        summary.append({'Strategy': label, '2025 return (%)': result['strategy_return'],
                        'Buy & hold (%)': result['buy_hold_return'], '2025 entries': result['num_trades']})
        entries[label] = trades.loc[trades['Entry Date'].dt.year == 2025] if not trades.empty else trades
    return pd.DataFrame(summary), entries


def render_team_check():
    st.subheader('2025 strategy returns')
    ticker = st.selectbox('Stock', DEMO_TICKERS, key='team_check_stock')
    st.write('The fixed baseline and enhanced strategy run on the full 2020–2025 price history with their '
             'original settings. The 2025 return starts at the final close of 2024 and includes '
             'positions carried into January. The trade count includes positions opened during 2025.')
    summary, entries = score_team_2025(ticker)
    st.dataframe(summary, hide_index=True, width='stretch', column_config={
        col: st.column_config.NumberColumn(format='%+.1f%%') for col in ('2025 return (%)', 'Buy & hold (%)')
    })
    for label, trades in entries.items():
        with st.expander(f'{label} · {len(trades)} trades opened in 2025'):
            render_trades(trades)
