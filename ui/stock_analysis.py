"""META forecasts and their 2025 out-of-sample errors."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stocks.data import DATA, load_snapshot
from stocks.page import render_team_check
from trading.forecast import load_2025_forecast
from ui.charts import BLUE, GREEN, style


def team_forecast():
    forecasts = pd.read_csv(DATA / 'lstm_META_2025.csv', parse_dates=['Date'], index_col='Date')
    settings = json.loads((DATA / 'lstm_META_2025.json').read_text(encoding='utf-8'))
    closes = load_snapshot('META').set_index('Date')['Close']
    if not forecasts.index.equals(closes.loc['2025'].index):
        raise ValueError('The saved META forecast and price snapshot cover different trading dates.')
    previous = forecasts['Actual'].shift()
    previous.iloc[0] = closes.loc[:'2024-12-31'].iloc[-1]
    return forecasts.rename(columns={'Actual': 'Actual close', 'Predicted': 'LSTM forecast'}).assign(
        **{'Previous close': previous}), settings


def render_stock_analysis():
    st.title('Stock Analysis')
    view = st.radio('Analysis', ['META price forecast', '2025 strategy check'], horizontal=True)
    if view == '2025 strategy check':
        render_team_check()
        return
    st.subheader('META · 2025 close forecast')
    model = st.selectbox('LSTM model', ['30 close', '120 close'])
    if model == '30 close':
        daily, cutoff, epoch, window = load_2025_forecast()
        st.write(f'The LSTM uses the previous {window} trading sessions’ closes to predict the next close. '
                 f'Training ended on {cutoff}. Training loss selected epoch {epoch}, '
                 'and the weights and price scaler stayed fixed throughout 2025.')
        export_name = 'META_frozen_checkpoint_2025.csv'
    else:
        daily, settings = team_forecast()
        st.write(f'This LSTM uses the previous {settings["window"]} closes, '
                 f'{settings["units"]} LSTM units and {settings["epochs"]} training epochs. '
                 'The training targets cover 2020–2024. The price scaler used the full 2020–2025 range, '
                 'including the evaluation year.')
        export_name = 'META_team_forecasts_2025.csv'
    errors = daily[['LSTM forecast', 'Previous close']].sub(daily['Actual close'], axis=0)
    rmse = errors.pow(2).mean().pow(0.5)
    a, b, c = st.columns(3)
    a.metric('LSTM RMSE', f"${rmse['LSTM forecast']:.4f}")
    b.metric('Previous-close RMSE', f"${rmse['Previous close']:.4f}")
    c.metric('Trading days', len(daily))
    st.caption(f'{daily.index[0]:%b %d, %Y} to {daily.index[-1]:%b %d, %Y}. '
               'Both forecasts use the same target dates. Lower RMSE means a smaller price error.')

    fig = go.Figure()
    for column, color in [('Actual close', '#253846'), ('LSTM forecast', GREEN), ('Previous close', BLUE)]:
        fig.add_scatter(x=daily.index, y=daily[column], name=column, mode='lines',
                        line=dict(color=color, dash='dot' if column == 'Previous close' else 'solid'),
                        hovertemplate='%{y:$,.2f}')
    fig.update_yaxes(title='META close (USD)')
    st.plotly_chart(style(fig), width='stretch')

    with st.expander('Daily predictions and errors'):
        detail = daily.assign(**{'LSTM error': errors['LSTM forecast'],
                                 'Previous-close error': errors['Previous close']})
        st.caption('Signed error equals forecast minus actual close. Positive values indicate an overestimate.')
        st.dataframe(detail.style.format('${:,.2f}'), width='stretch')
        st.download_button('Download 2025 forecasts', detail.to_csv(), export_name, 'text/csv')
