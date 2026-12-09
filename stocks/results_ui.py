"""
Backtest dashboard section for the Stock Analysis tab.

In the team app this is called by stocks/page.py:
    signals = render_backtest_results(df, ticker)
where df comes from get_stock_data(). Shows score cards, the price chart with
the model's buy/sell arrows, the PnL chart and the trades table, and returns
the selected model's `signals`.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from stocks.charts import equity_chart, price_chart
from stocks.metrics import compute_metrics, period_metrics
from stocks.wyckoff import run_backtest

MODELS = {"Team fixed baseline": "baseline", "Team enhanced strategy": "enhanced"}


@st.cache_data(show_spinner=False)
def _run(df, model, params):
    return run_backtest(df, model, **dict(params))


def _pct(value):
    return "—" if value is None else f"{value:+.1f}%"


def _settings():
    """Controls for both models. Returns {model_key: params}."""
    with st.expander("Strategy settings", expanded=False):
        st.markdown("**Team fixed baseline**")
        c1, c2 = st.columns(2)
        window = c1.slider("Range window (days)", 20, 80, 40, 5,
                           help="Days used for the trading range and average volume.")
        base_trend = c2.checkbox("Only buy in an uptrend", value=False, key="base_trend",
                                 help="Buy only when price is above its 200-day average.")

        st.markdown("**Team enhanced strategy**")
        c1, c2 = st.columns(2)
        lookback = c1.slider("Trading range length (days)", 15, 60, 30, 5,
                             help="How many past days define support and resistance.")
        max_range = c1.slider("Max range width (%)", 5, 40, 20, 1,
                              help="A sideways range can't be wider than this.") / 100
        volume_mult = c1.slider("Volume spike (× average)", 1.0, 3.0, 1.5, 0.1,
                                help="Volume needed to confirm a breakout or breakdown.")
        stop_loss = c2.slider("Stop-loss (%)", 2, 20, 8, 1,
                              help="Exit if price falls this far below the entry.") / 100
        trailing = c2.slider("Trailing stop (%)", 5, 30, 15, 1,
                             help="Exit if price falls this far below its highest close "
                                  "since entry.") / 100
        enh_trend = c2.checkbox("Only buy in an uptrend", value=True, key="enh_trend",
                                help="Buy only when price is above its 200-day average.")
    return {
        "baseline": (("window", window), ("use_trend_filter", base_trend)),
        "enhanced": (("lookback", lookback), ("max_range_pct", max_range),
                     ("volume_mult", volume_mult), ("stop_loss", stop_loss),
                     ("trailing_stop", trailing), ("use_trend_filter", enh_trend)),
    }


def _pnl_chart(results):
    """Cumulative PnL (% return) of each model vs buy-and-hold."""
    st.markdown("**Cumulative return vs buy & hold**")
    st.plotly_chart(equity_chart(results), width="stretch")


def _metric_cards(trades, equity):
    m = compute_metrics(trades, equity)
    beat = None if m["strategy_return"] is None else m["strategy_return"] - m["buy_hold_return"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Strategy return", _pct(m["strategy_return"]),
              delta=None if beat is None else f"{beat:+.0f} pts vs buy & hold")
    c2.metric("Buy & hold return", _pct(m["buy_hold_return"]))
    c3.metric("Win rate", "—" if m["win_rate"] is None else f"{m['win_rate']:.0f}%",
              help=f"Share of the {m['num_trades']} closed trades that made money.")
    c4.metric("Max drawdown", _pct(m["max_drawdown"]),
              help="Largest fall from a peak in the strategy's value.")
    c5.metric("Time in market", f"{m['time_in_market']:.0f}%",
              help="Share of trading days the strategy actually held the stock.")


def _comparison_table(results):
    rows = []
    for name, (_, trades, equity) in results.items():
        m = compute_metrics(trades, equity)
        rows.append({
            "Model": name,
            "Return": _pct(m["strategy_return"]),
            "Win rate": "—" if m["win_rate"] is None else f"{m['win_rate']:.0f}%",
            "Trades": m["num_trades"],
            "Avg trade": _pct(m["avg_trade_return"]),
            "Max drawdown": _pct(m["max_drawdown"]),
            "Time in market": f"{m['time_in_market']:.0f}%",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _model_view(df, ticker, signals, trades, equity, key):
    """Score cards, price chart with this model's trades, and its trades table."""
    _metric_cards(trades, equity)
    st.plotly_chart(price_chart(df, signals, ticker), width="stretch", key=key)
    with st.expander(f"Trades ({len(trades)})", expanded=False):
        render_trades(trades)
    _signal_glossary(trades)


# Plain-language meaning of every entry/exit reason the models can produce
SIGNAL_MEANINGS = {
    "Spring": "Price dipped below the bottom of its trading range, then closed back "
              "inside it. Wyckoff saw this as a shakeout: weak holders sell, the big "
              "players buy, and the markup can begin.",
    "Breakout": "Price closed above the top of its recent range on above-average "
                "volume, a sign demand is overpowering supply.",
    "Sign of Strength": "Price closed above resistance on a volume spike, which "
                        "Wyckoff read as the start of the markup phase.",
    "Back into range": "After a breakout, price fell back below the level it broke. "
                       "The breakout failed, so the trade is closed.",
    "Spring failed": "Price closed below the spring day's low, so the shakeout idea "
                     "was wrong and the trade is closed.",
    "Stop-loss": "Price fell a fixed percentage below the entry. The setup failed, so "
                 "the loss is kept small.",
    "Trailing stop": "Price fell a set percentage below its highest close since entry. "
                     "This locks in most of a winning move.",
    "Sign of Weakness": "Price closed below support on high volume, which Wyckoff read "
                        "as supply taking control (markdown).",
    "End of period": "The backtest ended while the trade was still open, so it is "
                     "closed at the last price.",
}


def _signal_glossary(trades):
    """Explain only the reasons that actually appear in these trades."""
    if trades.empty:
        return
    reasons = pd.unique(pd.concat([trades["Entry Reason"], trades["Exit Reason"]]))
    seen, lines = set(), []
    for reason in reasons:
        key = next((k for k in SIGNAL_MEANINGS if str(reason).startswith(k)), None)
        if key and key not in seen:
            seen.add(key)
            lines.append(f"**{key}:** {SIGNAL_MEANINGS[key]}")
    with st.expander("What do these signals mean?"):
        st.markdown("\n\n".join(lines))


def _split_check(df, results):
    """Same settings judged on 2020-2024 vs 2025 (the period we never tuned on)."""
    dates = pd.to_datetime(df["Date"])
    if dates.min().year > 2024 or dates.max().year < 2025:
        return
    periods = {"2020–2024": ("2020-01-01", "2024-12-31"),
               "2025 (out-of-sample)": ("2025-01-01", "2025-12-31")}
    rows = []
    for name, (_, trades, equity) in results.items():
        for label, (start, end) in periods.items():
            m = period_metrics(trades, equity, start, end)
            if m is None:
                continue
            rows.append({
                "Model": name, "Period": label,
                "Return": _pct(m["strategy_return"]),
                "Buy & hold": _pct(m["buy_hold_return"]),
                "Trades": m["num_trades"],
                "Win rate": "—" if m["win_rate"] is None else f"{m['win_rate']:.0f}%",
                "Max drawdown": _pct(m["max_drawdown"]),
            })
    if not rows:
        return
    with st.expander("Out-of-sample check: 2020–2024 vs 2025"):
        st.markdown("Each row scores the dates in the selected range that fall in that period. "
                    "To reproduce the team's results, select January 2020 through December 2025 "
                    "and use the default settings. Trades are counted by entry date.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_trades(trades):
    if trades.empty:
        st.info("No trades with these settings. Try a different range or volume setting.")
        return
    st.dataframe(
        trades.style.format({
            "Entry Date": "{:%Y-%m-%d}", "Exit Date": "{:%Y-%m-%d}",
            "Entry Price": "${:.2f}", "Exit Price": "${:.2f}",
            "Return %": "{:+.2f}%",
        }).map(lambda v: f"color: {'#1a7f37' if v > 0 else '#cf222e'}",
               subset=["Return %"]),
        hide_index=True, width="stretch",
    )


def render_backtest_results(df, ticker: str):
    st.subheader(f"Wyckoff strategy backtest: {ticker}")

    view = st.radio("Model", [*MODELS, "Compare both"],
                    horizontal=True, key="stock_model_view")
    params = _settings()
    chosen = list(MODELS) if view == "Compare both" else [view]

    results = {}
    try:
        for name in chosen:
            key = MODELS[name]
            results[name] = _run(df, key, params[key])
    except ValueError as err:
        st.warning(f"{err} Pick a longer date range.")
        return None

    if len(results) == 1:
        signals, trades, equity = results[chosen[0]]
        _model_view(df, ticker, signals, trades, equity, key="price_single")
        _pnl_chart(results)
    else:
        _pnl_chart(results)
        _comparison_table(results)
        for tab, name in zip(st.tabs(chosen), chosen):
            with tab:
                sig, trades, equity = results[name]
                _model_view(df, ticker, sig, trades, equity, key=f"price_{MODELS[name]}")
        signals = results["Team enhanced strategy"][0]

    _split_check(df, results)

    st.caption("Educational backtest only, not financial advice. Long only: both models "
               "buy after accumulation signals and move to cash on distribution signals, "
               "but never sell short. Trades use daily closes; no fees or slippage. "
               "The baseline follows the professor's "
               "notebook's entry rules, with its exit rebuilt to match the stated intent "
               "and its look-ahead and return-calculation bugs fixed.")
    return signals
