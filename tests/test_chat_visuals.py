"""Charts under Ask Wyckoff answers (ui/chat_visuals.py). Offline: ask() is replaced by a fake, no Groq calls."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from rag import config
from stocks.data import get_stock_data
from stocks.wyckoff import run_backtest
from ui.chat_visuals import (TICKERS, TIMELINE, accumulation_figure, cycle_figure, pick_visual, stock_figure,
                             text_question, timeline_figure)

APP = Path(__file__).resolve().parents[1] / 'app.py'


# A chart only when the question explicitly asks for a visual; the topic words then pick which one.
@pytest.mark.parametrize('question, mode, expected', [
    ("Show me Wyckoff's life timeline", 'dataset', {'kind': 'timeline'}),
    ('Show me Wyckoff\u2019s life timeline', 'dataset', {'kind': 'timeline'}),   # typed with a curly apostrophe
    ("Draw a timeline of Wyckoff's life", 'dataset', {'kind': 'timeline'}),
    ('Draw the Wyckoff market cycle', 'dataset', {'kind': 'cycle'}),
    ('Show me a diagram of a spring', 'dataset', {'kind': 'accumulation'}),
    ('Illustrate the accumulation schematic', 'general', {'kind': 'accumulation'}),
    ('Plot META', 'stock', {'kind': 'stock', 'ticker': 'META'}),
    ('Plot META', 'fallback', {'kind': 'stock', 'ticker': 'META'}),   # offline prices: still drawn
    ('Show me a GOOGL chart', 'stock', {'kind': 'stock', 'ticker': 'GOOGL'}),
    ('Visualise the price cycle', None, {'kind': 'cycle'}),
    # simple questions and stock requests: text only
    ('When was Wyckoff born?', 'dataset', None),
    ('What is a spring?', 'dataset', None),
    ('What is markup?', 'dataset', None),
    ("Tell me about Wyckoff's career", 'dataset', None),
    ('Backtest Wyckoff on MSFT', 'stock', None),
    ('Was Wyckoff married?', 'dataset', None),
    ('What are the stages of the market cycle?', 'dataset', None),
    ('Show me how to bake bread', 'off_topic', None),          # a visual request, but off-topic
    ('Draw a chart of the weather', 'dataset', None),          # a visual request with no chart topic
])
def test_pick_visual(question, mode, expected):
    spec = pick_visual(question, mode)
    assert spec == expected
    json.dumps(spec)   # stored in session state: must stay a small JSON-friendly dict


@pytest.mark.parametrize('question, expected', [
    ('Draw the Wyckoff market cycle', 'Explain the Wyckoff market cycle'),
    ('Show me a diagram of a spring', 'Explain a spring'),
    ("Show me Wyckoff's life timeline", "Explain Wyckoff's life timeline"),   # timeline names the topic: kept
    ('Illustrate the accumulation schematic', 'Explain the accumulation schematic'),
    ('Can you show me a chart of the market cycle?', 'Explain the market cycle?'),
    ('Please draw me a diagram of the selling climax', 'Explain the selling climax'),
    ("I'd like a chart of the market cycle", 'Explain the market cycle'),
    ('What does a spring look like on a chart?', 'What does a spring look like?'),
    ('Plot META', 'Explain META'),
    ('Show me a GOOGL chart', 'Explain GOOGL'),
    # too short once the request is removed: the original question is used
    ('Show me a chart', 'Show me a chart'),
    ('Draw it', 'Draw it'),
    ('Plot', 'Plot'),
    # no visual request: unchanged
    ('What is a spring?', 'What is a spring?'),
    ('Backtest Wyckoff on MSFT', 'Backtest Wyckoff on MSFT'),
    ('Who was Cecilia Shere?', 'Who was Cecilia Shere?'),
])
def test_text_question_drops_the_visual_request(question, expected):
    assert text_question(question) == expected


def test_bundled_stocks_and_googl_are_supported():
    assert TICKERS == ('META', 'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL')


@pytest.mark.parametrize('make', [timeline_figure, cycle_figure, accumulation_figure])
def test_concept_charts_draw(make):
    fig = make()
    assert fig.data
    fig.to_json()


@pytest.mark.parametrize('ticker', TICKERS)
def test_stock_chart_is_a_wyckoff_chart(ticker):
    fig = stock_figure(ticker)
    names = [trace.name for trace in fig.data]
    assert names[:2] == [ticker, 'Volume'] and fig.data[0].type == 'candlestick' and fig.data[1].type == 'bar'
    assert {'Buy', '40-day range high', '40-day range low'} <= set(names)
    dates = pd.to_datetime(fig.data[0].x)
    assert (dates.min(), dates.max()) == (pd.Timestamp('2025-01-02'), pd.Timestamp('2025-12-31'))
    fig.to_json()


def test_stock_chart_entries_match_the_stock_page_fixed_baseline():
    # Stock Analysis runs the Team fixed baseline on 2020-2025 with window 40 and no trend filter.
    _, trades, _ = run_backtest(get_stock_data('META', '2020-01-01', '2025-12-31'), 'baseline')
    expected = trades.loc[trades['Entry Date'].dt.year == 2025, 'Entry Date'].tolist()
    buys = next(t for t in stock_figure('META').data if t.name == 'Buy')
    assert len(expected) == 10 and pd.to_datetime(buys.x).tolist() == expected


def test_every_timeline_year_is_in_the_data():
    qa = pd.read_csv(config.QA_CSV_PATH).set_index('id')
    cited = {1873: 1648, 1888: 1702, 1900: 1732, 1907: 42, 1910: 43, 1911: 42, 1922: 1776, 1927: 1807,
             1929: 1813, 1931: 1920, 1934: 1649}
    assert [year for year, _ in TIMELINE] == list(cited)
    for year, pair in cited.items():
        assert str(year) in qa.loc[pair, 'answer'], (year, pair)
    events = dict(TIMELINE)
    assert events[1927] == 'Sells The Magazine of Wall Street to Cecilia Shere'
    assert events[1929] == 'Divorce from Cecilia Shere'


def render_spec(spec):
    from ui.chat_visuals import render_visual
    render_visual(spec, key=1)


@pytest.mark.parametrize('spec, charts, note', [
    ({'kind': 'cycle'}, 1, False),
    ({'kind': 'stock', 'ticker': 'META'}, 1, False),
    (None, 0, False),
    ({'kind': 'no such chart'}, 0, True),
    ({'kind': 'stock', 'ticker': 'TSLA'}, 0, True),   # no offline prices
])
def test_render_visual_never_breaks_the_chat(spec, charts, note):
    at = AppTest.from_function(render_spec, kwargs={'spec': spec}, default_timeout=60).run()
    assert not at.exception
    assert len(at.get('plotly_chart')) == charts
    notes = [c.value for c in at.caption]
    if note:
        assert notes == ['Chart unavailable for this answer.']   # only the note: no title for a missing chart
    else:
        assert 'Chart unavailable for this answer.' not in notes


class AskCalls(list):
    """The questions ask() received, in order; .histories holds the history passed with each one."""
    def __init__(self):
        super().__init__()
        self.histories = []


@pytest.fixture
def chat(monkeypatch):
    import rag.chatbot
    calls = AskCalls()

    def ask(q, section=None, history=None, log=False):
        calls.append(q)
        calls.histories.append(history)
        return {'answer': 'A spring is a dip below support that quickly recovers.', 'mode': 'dataset', 'sources': []}

    monkeypatch.setattr(rag.chatbot, 'warm_up', lambda: 0.0)
    monkeypatch.setattr(rag.chatbot, 'ask', ask)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.radio[0].set_value('Ask Wyckoff').run()
    return at, calls


def test_simple_question_gets_no_chart(chat):
    at, calls = chat
    at.chat_input[0].set_value('What is a spring?').run()
    assert not at.exception and calls == ['What is a spring?']
    assert at.session_state.chat_messages[-1]['visual'] is None
    assert len(at.get('plotly_chart')) == 0


def test_chart_is_stored_with_the_answer_and_redrawn_on_rerun(chat):
    at, calls = chat
    q = 'Show me a diagram of a spring'
    at.chat_input[0].set_value(q).run()
    assert not at.exception and calls == ['Explain a spring']
    assert at.session_state.chat_messages[-1]['visual'] == {'kind': 'accumulation'}
    assert len(at.get('plotly_chart')) == 1
    at.run()   # a rerun redraws from the stored spec without asking again
    assert calls == ['Explain a spring'] and len(at.get('plotly_chart')) == 1
    at.sidebar.radio[0].set_value('Backtest Lab').run()
    at.sidebar.radio[0].set_value('Ask Wyckoff').run()
    assert not at.exception and len(at.get('plotly_chart')) == 1


def test_text_answer_gets_the_cleaned_question_but_history_keeps_the_original(chat):
    at, calls = chat
    at.chat_input[0].set_value('Draw the Wyckoff market cycle').run()
    assert not at.exception and calls == ['Explain the Wyckoff market cycle']
    user, answer = at.session_state.chat_messages
    assert user['content'] == 'Draw the Wyckoff market cycle'   # shown in the chat as typed
    assert answer['visual'] == {'kind': 'cycle'}                # chart chosen from the original question
    assert at.chat_message[0].markdown[0].value == 'Draw the Wyckoff market cycle'
    at.chat_input[0].set_value('What is a spring?').run()
    assert calls[-1] == 'What is a spring?'
    assert calls.histories[-1][0] == {'role': 'user', 'content': 'Draw the Wyckoff market cycle'}


def test_read_aloud_speaks_only_the_text(chat):
    at, calls = chat
    at.toggle(key='read_aloud_toggle').set_value(True).run()
    at.chat_input[0].set_value('Show me a diagram of a spring').run()
    assert len(at.get('plotly_chart')) == 1
    scripts = [e.proto.srcdoc for e in at.get('iframe') if 'speechSynthesis' in e.proto.srcdoc]
    assert len(scripts) == 1 and 'A spring is a dip below support that quickly recovers.' in scripts[0]
    assert 'accumulation' not in scripts[0].lower() and 'chart' not in scripts[0].lower()


def test_app_recovers_from_a_stale_chat_visuals_module(monkeypatch):
    # Streamlit Cloud updates files in place: a running app can still hold the previous ui.chat_visuals,
    # without text_question. The app must load the new file instead of failing with an ImportError.
    import sys
    import types
    import ui.chat_visuals
    stale = types.ModuleType('ui.chat_visuals')
    stale.__file__ = ui.chat_visuals.__file__
    stale.__spec__ = ui.chat_visuals.__spec__
    stale.pick_visual, stale.render_visual = ui.chat_visuals.pick_visual, ui.chat_visuals.render_visual
    monkeypatch.setitem(sys.modules, 'ui.chat_visuals', stale)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert hasattr(sys.modules['ui.chat_visuals'], 'text_question')
