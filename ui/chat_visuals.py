"""Charts shown inside Ask Wyckoff answers.

Drop this file into ui/ and wire it into app.py (see the two steps at the bottom).
It never changes the text answer: it only decides whether a chart helps and draws it.

A message stores only a small, JSON-friendly spec like {"kind": "stock", "ticker": "META"},
so Streamlit can redraw the chart on every rerun without keeping figures in session state.
"""
import json
import re

import pandas as pd
import plotly.graph_objects as go

from stocks.data import DEMO_TICKERS
from trading.market_data import CACHE
from ui.charts import BLUE, GREEN, RED, style

# Same period and default settings as Stock Analysis' Team fixed baseline, so both pages show the same signals.
PERIOD = ('2020-01-01', '2025-12-31')
RANGE_WINDOW = 40
CHART_DAYS = 365          # the chart shows the last ~12 months of the period


def offline_cache_ready(ticker):
    """True when the app's committed market cache already holds this ticker for PERIOD (no download needed)."""
    for meta_path in CACHE.glob('*.json'):
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if (meta.get('ticker') == ticker and meta.get('start') == PERIOD[0] and meta.get('end') == PERIOD[1]
                and meta.get('window') == RANGE_WINDOW and meta_path.with_suffix('.csv').exists()):
            return True
    return False


# The five bundled offline stocks, plus GOOGL (the course example) when its cached prices ship with the app.
TICKERS = DEMO_TICKERS + tuple(t for t in ('GOOGL',) if offline_cache_ready(t))

# Key dates, each checked against data/wyckoff_qa.csv (pair ids in brackets).
TIMELINE = [
    (1873, 'Born in Brooklyn, New York'),                          # 1648, 1693
    (1888, 'Stock runner on Wall Street at 15'),                    # 1702, 1921
    (1900, 'First firm: Harrison & Wyckoff'),                       # 1732, 1922
    (1907, 'Founds The Ticker magazine'),                           # 42, 135
    (1910, 'Studies in Tape Reading'),                              # 43, 101 (1761: one source says 1909)
    (1911, 'The Ticker becomes The Magazine of Wall Street'),       # 42, 1754
    (1922, 'Campaign against bucket shops'),                        # 1776, 1788
    (1927, 'Sells The Magazine of Wall Street to Cecilia Shere'),   # 1807
    (1929, 'Divorce from Cecilia Shere'),                           # 1813
    (1931, 'Launches his course and school'),                       # 49, 1818, 1920
    (1934, 'Dies in California'),                                   # 1649
]

# A chart is drawn only when the question explicitly asks for a visual; simple questions get text only.
VISUAL_REQUEST = re.compile(
    r"\b(charts?|plot(s|ted|ting)?|graphs?|draw(ing)?|diagrams?|visuali[sz](e|ation)|illustrat(e|ion)|"
    r"pictures?|display|timeline|schematic)\b|\bshow me\b", re.IGNORECASE)

# For the text answer, ask() gets the question without the visual request ("Draw the Wyckoff market cycle" ->
# "Explain the Wyckoff market cycle"), which matches the Q&A data better. Chart words that name the topic
# (timeline, schematic) stay; the chat history and the chart choice keep the original question.
_POLITE = r'(?:(?:please|can you|could you|would you|will you|kindly)\s+)*'
_VERB = r'(?:show me|draw|plot|graph|chart|visuali[sz]e|illustrate|display|picture)'
_NOUN = r'(?:charts?|diagrams?|graphs?|plots?|pictures?|visuals?|visuali[sz]ations?|illustrations?)'
_LEAD = re.compile(rf'^\s*{_POLITE}{_VERB}\b\s*(?:me\s+)?(?:(?:a|an|the)\s+{_NOUN}\s+(?:of|for|showing)\s+'
                   rf'|{_NOUN}\s+(?:of|for|showing)\s+)?', re.IGNORECASE)
# "Give me / I'd like a chart of X" is also a visual request when a chart noun follows.
_ASK_FOR = re.compile(rf"^\s*{_POLITE}(?:give me|i'd like|i would like|i want|i need|can i see|can i get|let me see)\s+"
                      rf'(?:(?:a|an|the)\s+)?{_NOUN}\s+(?:of|for|showing)\s+', re.IGNORECASE)
_NOUN_PHRASE = re.compile(rf'\s*\b(?:(?:on|in|as|with|using)\s+)?(?:(?:a|an|the)\s+)?{_NOUN}(?:\s+(?:of|for|showing))?\b',
                          re.IGNORECASE)
_FILLER = {'a', 'an', 'the', 'me', 'it', 'this', 'that', 'of', 'for', 'please', 'explain', 'some', 'one'}


def text_question(question):
    """The question to answer in text: the visual request removed, or the original question when nothing would
    be left that makes sense ("Show me a chart" stays as it is). Questions without a visual request are unchanged."""
    if not VISUAL_REQUEST.search(question):
        return question
    cleaned, leading = _LEAD.subn('', question.replace('\u2019', "'"), count=1)
    if not leading:
        cleaned, leading = _ASK_FOR.subn('', cleaned, count=1)
    cleaned = _NOUN_PHRASE.sub('', cleaned)
    cleaned = re.sub(r'\b(?:a|an)\s+(?=[A-Z]{1,5}\b)', '', cleaned)   # "a GOOGL chart" -> "GOOGL"
    cleaned = re.sub(r'\s+([?.!,])', r'\1', ' '.join(cleaned.split()))
    cleaned = re.sub(r'(?:\s+\b(?:a|an|the|of|for)\b)+([?.!]?)$', r'\1', cleaned, flags=re.IGNORECASE).strip()
    if leading:
        cleaned = f'Explain {cleaned}'
    content = [w for w in re.findall(r"[\w']+", cleaned.lower()) if w not in _FILLER]
    return cleaned if content else question


# Which chart, from the topic words (checked in this order after a ticker).
TIMELINE_WORDS = ('timeline', "wyckoff's life", 'wyckoffs life', 'life of wyckoff', 'life story', 'his life',
                  'biography', 'career', 'history of wyckoff', 'when was wyckoff born', 'key dates', 'milestones')
CYCLE_WORDS = ('price cycle', 'market cycle', 'four stages', '4 stages', 'markup', 'markdown',
               'accumulation and distribution', 'stages of the market')
PHASE_WORDS = ('phases', 'phase a', 'phase b', 'phase c', 'phase d', 'phase e', 'schematic',
               'spring', 'selling climax', 'sign of strength', 'last point of support')


def pick_visual(question, mode=None):
    """Return a small chart spec when the question explicitly asks for a visual (chart, plot, draw, show me, ...),
    or None: simple questions, and stock requests such as "Backtest Wyckoff on MSFT", get text only."""
    if not VISUAL_REQUEST.search(question):
        return None
    q = question.lower().replace('\u2019', "'")
    tickers = re.findall(r'\b(' + '|'.join(TICKERS) + r')\b', question.upper())
    if tickers:   # offline prices, so this chart works even when the answer service falls back
        return {'kind': 'stock', 'ticker': tickers[0]}
    if mode in ('off_topic', 'fallback'):
        return None
    if any(w in q for w in TIMELINE_WORDS):
        return {'kind': 'timeline'}
    if any(w in q for w in CYCLE_WORDS):
        return {'kind': 'cycle'}
    if any(w in q for w in PHASE_WORDS):
        return {'kind': 'accumulation'}
    return None


def timeline_figure():
    # Vertical timeline: one row per event, so labels never overlap in a narrow chat column.
    years = [y for y, _ in TIMELINE]
    labels = [t for _, t in TIMELINE]
    rows = list(range(len(TIMELINE)))[::-1]          # earliest event at the top
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0] * len(rows), y=rows, mode='lines+markers',
                             line=dict(color='#C9D3DC', width=2), marker=dict(size=11, color=GREEN),
                             text=labels, customdata=years,
                             hovertemplate='<b>%{customdata}</b><br>%{text}<extra></extra>', showlegend=False))
    for r, yr, t in zip(rows, years, labels):
        fig.add_annotation(x=0, y=r, text=f'<b>{yr}</b>  {t}', showarrow=False, xanchor='left', xshift=14,
                           font=dict(size=12))
    fig.update_xaxes(visible=False, range=[-0.05, 1])
    fig.update_yaxes(visible=False, range=[-0.7, len(rows) - 0.3])
    fig.update_layout(hovermode='closest')
    return style(fig, 40 * len(rows) + 40)


def cycle_figure():
    # Idealized Wyckoff price cycle: accumulation -> markup -> distribution -> markdown.
    x = list(range(0, 41))
    y = [10 + (0.6 if i % 2 else -0.6) for i in range(0, 10)]            # accumulation range
    y += [10 + 1.4 * (i - 9) for i in range(10, 20)]                      # markup
    y += [24 + (0.6 if i % 2 else -0.6) for i in range(20, 30)]          # distribution range
    y += [24 - 1.4 * (i - 29) for i in range(30, 41)]                     # markdown
    fig = go.Figure(go.Scatter(x=x, y=y, mode='lines', line=dict(color=BLUE, width=3), hoverinfo='skip'))
    for x0, x1, name, color in [(0, 9, 'Accumulation', GREEN), (9, 19, 'Markup', GREEN),
                                (19, 29, 'Distribution', RED), (29, 40, 'Markdown', RED)]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.06, line_width=0)
        fig.add_annotation(x=(x0 + x1) / 2, y=27.5, text=f'<b>{name}</b>', showarrow=False, font=dict(color=color))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[6, 29])
    fig.update_layout(showlegend=False, hovermode=False)
    return style(fig, 320)


def accumulation_figure():
    # Simplified Accumulation Schematic (team redraw, not the copyrighted StockCharts image).
    pts = [(0, 20, ''), (2, 15, 'PS'), (4, 10, 'SC'), (6, 14.5, 'AR'), (8, 10.6, 'ST'),
           (10, 13.8, ''), (12, 11, ''), (14, 14, ''), (16, 9.2, 'Spring'), (18, 11.4, 'Test'),
           (20, 15.4, 'SOS'), (22, 13.3, 'LPS'), (25, 19, '')]
    xs, ys, labels = zip(*pts)
    lows = {'SC', 'ST', 'Spring', 'Test', 'LPS'}       # put labels of low points under the line
    pos = ['bottom center' if t in lows else 'top center' for t in labels]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode='lines+markers+text', text=labels, textposition=pos,
                               line=dict(color=BLUE, width=2.5), marker=dict(size=6), hoverinfo='skip'))
    for level, name in [(14.5, 'Resistance'), (10, 'Support')]:
        fig.add_hline(y=level, line_dash='dot', line_color='#B79559', annotation_text=name,
                      annotation_position='bottom left', annotation_font_size=10)
    for x0, x1, phase in [(0, 8, 'A'), (8, 15, 'B'), (15, 19, 'C'), (19, 23, 'D'), (23, 25, 'E')]:
        fig.add_annotation(x=(x0 + x1) / 2, y=21.5, text=f'Phase {phase}', showarrow=False, font=dict(color='#425466'))
        fig.add_vline(x=x1, line_color='#E3E8EE', line_width=1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[7, 23])
    fig.update_layout(showlegend=False, hovermode=False)
    return style(fig, 340)


def stock_signals(ticker):
    """Prices, 40-day range and Team fixed baseline signals for PERIOD, from offline data only.
    Uses the same loader, model and default settings as Stock Analysis, so the two pages agree."""
    from stocks.data import get_stock_data
    from stocks.wyckoff import baseline_range, run_backtest
    if ticker not in TICKERS:
        raise ValueError(f'No offline prices for {ticker}.')
    if ticker not in DEMO_TICKERS and not offline_cache_ready(ticker):   # never download from the chat
        raise ValueError(f'No offline prices for {ticker}.')
    df = get_stock_data(ticker, *PERIOD)
    signals, _, _ = run_backtest(df, 'baseline', window=RANGE_WINDOW, use_trend_filter=False)
    high, low = baseline_range(df, RANGE_WINDOW)
    return df.assign(**{'Range high': high, 'Range low': low}), signals


def stock_figure(ticker):
    # The Stock Analysis price chart (candles, volume bars, buy/sell arrows) plus the baseline's range levels.
    from stocks.charts import price_chart
    df, signals = stock_signals(ticker)
    start = df.Date.iloc[-1] - pd.Timedelta(days=CHART_DAYS)
    view = df[df.Date > start].reset_index(drop=True)
    fig = price_chart(view, signals[signals.Date > start], ticker)
    for name, color in [('Range high', BLUE), ('Range low', '#B79559')]:
        fig.add_scatter(x=view.Date, y=view[name], name=f'40-day {name.lower()}', mode='lines',
                        line=dict(color=color, width=1, dash='dot'), row=1, col=1,
                        hovertemplate='%{y:$,.2f}')
    fig.update_layout(height=460, legend=dict(font=dict(size=11)))
    return fig


TITLES = {'timeline': 'Richard D. Wyckoff: key moments', 'cycle': 'The Wyckoff price cycle',
          'accumulation': 'Simplified accumulation schematic (Phases A–E)'}


def render_visual(spec, key):
    """Draw the chart described by spec under an answer. Safe to call with None."""
    import streamlit as st
    if not spec:
        return
    try:
        kind = spec['kind']
        # Build the figure before writing anything, so a failed chart leaves only the small note below.
        if kind == 'stock':
            fig = stock_figure(spec['ticker'])
            title = (f"{spec['ticker']} · last 12 months of the bundled 2020–2025 data · Team fixed baseline "
                     f"signals (spring/breakout entries, exits) and its {RANGE_WINDOW}-day range, as in Stock Analysis")
        else:
            fig = {'timeline': timeline_figure, 'cycle': cycle_figure, 'accumulation': accumulation_figure}[kind]()
            title = TITLES[kind]
        st.caption(title)
        st.plotly_chart(fig, key=f'chat_visual_{key}', config={'displayModeBar': False})
    except Exception:
        st.caption('Chart unavailable for this answer.')   # never break the chat because of a chart


# ---------------------------------------------------------------------------
# How it is wired into app.py (two small edits)
#
# 1) Inside chat_page() -> display(message), right after  st.markdown(message['content']):
#
#        if message['role'] == 'assistant':
#            from ui.chat_visuals import render_visual
#            render_visual(message.get('visual'), key=message.get('id', 0))
#
# 2) Where the assistant message dict is built (after result = ask(...)), add one key:
#
#        from ui.chat_visuals import pick_visual
#        message = {'role':'assistant', 'content':result['answer'], 'mode':result['mode'],
#                   'sources':result['sources'], 'id':len(st.session_state.chat_messages),
#                   'visual': pick_visual(question, result['mode'])}
#
# Read-aloud keeps using message['content'] only, so charts are never spoken.
# ---------------------------------------------------------------------------
