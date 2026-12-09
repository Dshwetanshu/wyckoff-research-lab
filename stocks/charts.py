"""
Plotly charts for the Stock Analysis tab.

price_chart(df, signals, ticker)  candlesticks + volume, with buy/sell arrows
equity_chart(results)             cumulative return of each model vs buy & hold

Colors are set per trace; the rest follows Streamlit's light/dark theme
(st.plotly_chart uses theme="streamlit" by default).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

GREEN = "#1a9850"
RED = "#d73027"
GOLD = "#c9a227"
GRAY = "#8a8f8c"
MODEL_COLORS = {"Team fixed baseline": "#2f6db5", "Team enhanced strategy": GREEN}


def price_chart(df: pd.DataFrame, signals: pd.DataFrame | None, ticker: str) -> go.Figure:
    """Daily candlesticks with volume bars underneath and the strategy's trades."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.75, 0.25])

    fig.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name=ticker, increasing_line_color=GREEN, decreasing_line_color=RED,
        showlegend=False,
    ), row=1, col=1)

    up_day = df["Close"] >= df["Open"]
    fig.add_trace(go.Bar(
        x=df["Date"], y=df["Volume"], name="Volume", showlegend=False,
        marker_color=[GREEN if u else RED for u in up_day], opacity=0.5,
        hovertemplate="%{x|%b %d, %Y}<br>Volume: %{y:,.0f}<extra></extra>",
    ), row=2, col=1)

    if signals is not None and not signals.empty:
        # Place arrows just outside the day's bar so they don't hide the candle
        marks = signals.merge(df[["Date", "High", "Low"]], on="Date", how="left")
        pad = (df["High"].max() - df["Low"].min()) * 0.02
        for side, symbol, color, y in (
            ("BUY", "triangle-up", GREEN, marks["Low"] - pad),
            ("SELL", "triangle-down", RED, marks["High"] + pad),
        ):
            rows = marks["Signal"] == side
            if not rows.any():
                continue
            fig.add_trace(go.Scatter(
                x=marks.loc[rows, "Date"], y=y[rows], mode="markers", name=side.title(),
                marker=dict(symbol=symbol, size=12, color=color,
                            line=dict(width=1, color="white")),
                customdata=marks.loc[rows, ["Type", "Price"]].to_numpy(),
                hovertemplate=(f"<b>{side}</b> %{{x|%b %d, %Y}}<br>"
                               "%{customdata[0]}<br>Price: $%{customdata[1]:.2f}"
                               "<extra></extra>"),
            ), row=1, col=1)

    fig.update_layout(
        height=560, margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    fig.update_yaxes(title_text="Price ($)", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    # Hide weekends so candles sit next to each other
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def equity_chart(results: dict) -> go.Figure:
    """Cumulative % return of each selected model vs buy & hold."""
    first_equity = next(iter(results.values()))[2]
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=first_equity["Date"], y=(first_equity["Buy & Hold"] - 1) * 100,
        name="Buy & Hold", mode="lines", line=dict(color=GRAY, width=2, dash="dot"),
        hovertemplate="Buy & Hold: %{y:+.1f}%<extra></extra>",
    ))
    for name, (_, _, equity) in results.items():
        fig.add_trace(go.Scatter(
            x=equity["Date"], y=(equity["Strategy"] - 1) * 100, name=name, mode="lines",
            line=dict(color=MODEL_COLORS.get(name, GOLD), width=2.5),
            hovertemplate=f"{name}: %{{y:+.1f}}%<extra></extra>",
        ))

    fig.add_hline(y=0, line_width=1, line_color=GRAY, opacity=0.6)
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        yaxis=dict(title="Cumulative return", ticksuffix="%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def lstm_chart(pred: pd.DataFrame, ticker: str) -> go.Figure:
    """Actual vs LSTM-predicted closing price for the test year."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pred["Date"], y=pred["Actual"], name="Actual close", mode="lines",
        line=dict(color=GRAY, width=2),
        hovertemplate="Actual: $%{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=pred["Date"], y=pred["Predicted"], name="LSTM prediction", mode="lines",
        line=dict(color=GOLD, width=2.5),
        hovertemplate="Predicted: $%{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        yaxis=dict(title=f"{ticker} close ($)", tickprefix="$"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig
