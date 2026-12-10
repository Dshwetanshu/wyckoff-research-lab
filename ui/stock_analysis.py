"""META forecasts and their 2025 out-of-sample errors."""
import plotly.graph_objects as go
import streamlit as st

from stocks.page import render_team_check
from trading.forecast import load_2025_forecast
from ui.charts import BLUE, GREEN, style


def render_stock_analysis():
    st.title('Stock Analysis')
    view = st.radio('Analysis', ['META price forecast', '2025 strategy check'], horizontal=True)
    if view == '2025 strategy check':
        render_team_check()
        return
    st.subheader('META · 2025 close forecast')
    daily, cutoff, epoch, window = load_2025_forecast()
    st.write(f'Five LSTMs use the previous {window} sessions of META closing prices, '
             'relative volume, log volume and Nasdaq-100 daily returns. The forecast adds their '
             'average predicted price change to the previous close.')
    st.caption(f'Training and scaling used data through {cutoff}. Each model trained for {epoch} epochs.')
    export_name = 'META_LSTM_ensemble_2025.csv'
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
