import plotly.graph_objects as go
from plotly.subplots import make_subplots

GREEN, RED, BLUE = '#087F73', '#C65055', '#547DA5'


def style(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=12, r=12, t=25, b=15),
                      paper_bgcolor='white', plot_bgcolor='white',
                      font=dict(family='Arial', size=12, color='#425466'),
                      legend=dict(orientation='h', y=1.13, x=0), hovermode='x unified')
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor='#EEF2F5', zeroline=False)
    return fig


def price_chart(result):
    df = result['signals']
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.04, row_heights=[.78, .22])
    fig.add_trace(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low, close=df.Close,
                                name='Adjusted OHLC', increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for name, color in [('Range high', BLUE), ('Range low', '#B79559')]:
        fig.add_trace(go.Scatter(x=df.index, y=df[name], name=name, mode='lines',
                                 line=dict(color=color, width=1, dash='dot')), row=1, col=1)
    for name, symbol, color in [('Spring', 'circle-open', GREEN), ('Confirmation', 'diamond-open', BLUE)]:
        hits = df[df[name]]
        fig.add_trace(go.Scatter(x=hits.index, y=hits.Close, name=('Breakout' if name == 'Confirmation' else name) + ' signal', mode='markers',
                                 marker=dict(symbol=symbol, color=color, size=9)), row=1, col=1)
    fills = result['fills']
    for action, symbol, color in [('Buy', 'triangle-up', GREEN), ('Sell', 'triangle-down', RED)]:
        hits = fills[fills.Action == action]
        fig.add_trace(go.Scatter(x=hits.Date, y=hits.Price, name=action + ' fill', mode='markers',
                                 marker=dict(symbol=symbol, color=color, size=10)), row=1, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df.Volume, name='Volume', marker_color='#D1DCE5'), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False)
    fig.update_yaxes(title_text='Adjusted USD', row=1, col=1)
    return style(fig, 540)


def equity_chart(result):
    df, capital = result['curve'], result['execution']['initial_cash']
    fig = go.Figure()
    for name, color, title in [('Equity', GREEN, 'Wyckoff strategy'), ('Buy & hold', BLUE, 'Buy & hold')]:
        fig.add_trace(go.Scatter(x=df.index, y=100*(df[name]/capital-1), name=title,
                                 line=dict(color=color, width=2.2)))
    fig.update_yaxes(title='Cumulative return (%)', ticksuffix='%')
    return style(fig, 330)


def drawdown_chart(result):
    df = result['curve']
    fig = go.Figure(go.Scatter(x=df.index, y=100*df.Drawdown, name='Drawdown', fill='tozeroy',
                               line=dict(color=RED, width=1.5), fillcolor='rgba(198,80,85,0.12)'))
    fig.update_yaxes(ticksuffix='%')
    return style(fig, 250)
