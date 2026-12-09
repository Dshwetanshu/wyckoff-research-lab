"""Final application workflows through Streamlit's actual script runner."""
from pathlib import Path
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from trading import market_data
from tests.test_trading import bars

APP = Path(__file__).resolve().parents[1] / 'app.py'


@pytest.fixture
def app(monkeypatch):
    def prices(ticker, start, end, window, refresh=False):
        if ticker == 'INVALID':
            raise ValueError('No data for INVALID.')
        close = [100 + 5*np.sin(i/4) for i in range(100)]
        return bars(close, [100+i%7*30 for i in range(100)]), {'ticker':ticker,'source':'Test fixture',
                    'delivery':'Local cache','fetched_at':'2026-12-07T00:00:00Z'}
    monkeypatch.setattr(market_data,'load_prices',prices)
    return AppTest.from_file(str(APP), default_timeout=60).run()


def button(at,label):
    return next(b for b in at.button if b.label==label)


def test_run_inspect_update_and_invalid_stock(app):
    assert not app.exception
    button(app,'Run backtest').click().run()
    assert not app.exception
    assert len(app.metric)==4
    assert len(app.get('plotly_chart'))==2
    assert 'backtest_result' in app.session_state
    next(n for n in app.number_input if n.label=='Window · trading days').set_value(20)
    button(app,'Run backtest').click().run()
    assert not app.exception
    assert app.session_state['backtest_result']['params']['window']==20
    previous = app.session_state['backtest_result']['params'].copy()
    app.text_input[0].set_value('INVALID')
    button(app,'Run backtest').click().run()
    assert not app.exception and app.error
    assert app.session_state['backtest_result']['params']==previous
    assert any('last successful run' in x.value for x in app.info)


def test_navigation_chat_evidence_stock_link_and_reset(app,monkeypatch):
    import rag.chatbot
    monkeypatch.setattr(rag.chatbot,'warm_up',lambda: 0.0)
    calls=[]
    def ask(q,section=None,history=None,log=False):
        calls.append((q,section,history))
        mode = 'stock' if 'META' in q else 'dataset'
        return {'answer':'Use Backtest Lab.' if mode=='stock' else 'A supported method explanation.',
                'mode':mode,'sources':[] if mode=='stock' else [{'id':0,'question':'Who was Richard D. Wyckoff?',
                                               'label':'Personal Life','score':.9,'vector_score':.8}]}
    monkeypatch.setattr(rag.chatbot,'ask',ask)
    app.sidebar.radio[0].set_value('Method & Evidence').run()
    assert not app.exception and any('Supply and demand' in m.value for m in app.markdown)
    app.sidebar.radio[0].set_value('Ask Wyckoff').run()
    app.chat_input[0].set_value('Who was Wyckoff?').run()
    assert not app.exception and len(app.chat_message)==2
    assert any('Retrieved evidence' in e.label for e in app.expander)
    app.chat_input[0].set_value('What did he teach?').run()
    assert len(calls[-1][2])==2
    app.chat_input[0].set_value('Backtest META').run()
    button(app,'Open Backtest Lab').click().run()
    assert not app.exception
    assert app.text_input[0].value=='META'
    app.sidebar.radio[0].set_value('Ask Wyckoff').run()
    button(app,'Clear conversation').click().run()
    assert len(app.session_state['chat_messages'])==0


def test_extension_toggle_is_opt_in_persistent_and_removes_output(app):
    button(app,'Run backtest').click().run()
    assert 'comparison' not in app.session_state['backtest_result']
    assert not any('Historical example'==s.label for s in app.selectbox)
    assert not any('Adaptive' in m.value for m in app.markdown)
    baseline=app.session_state['backtest_result']['metrics'].copy()
    app.sidebar.radio[0].set_value('Method & Evidence').run()
    assert app.toggle[0].value is False
    text='\n'.join(m.value for m in app.markdown)
    for phrase in ['classroom','transcript','.ipynb','36.74','teacher']:
        assert phrase not in text.lower()
    app.toggle[0].set_value(True).run()
    app.sidebar.radio[0].set_value('Backtest Lab').run()
    button(app,'Run backtest').click().run()
    assert not app.exception
    assert 'comparison' in app.session_state['backtest_result']
    assert app.session_state['backtest_result']['metrics']==baseline
    assert len(app.get('plotly_chart'))==3
    app.sidebar.radio[0].set_value('Method & Evidence').run()
    assert app.toggle[0].value is True
    app.toggle[0].set_value(False).run()
    assert 'comparison' not in app.session_state['backtest_result']
    app.sidebar.radio[0].set_value('Backtest Lab').run()
    assert len(app.get('plotly_chart'))==2
    assert not any('Historical example'==s.label for s in app.selectbox)
