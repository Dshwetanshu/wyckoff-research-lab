"""Wyckoff Research Lab application."""
from pathlib import Path
import os
import re

import pandas as pd
import streamlit as st
from ui.backtest import render_backtest
from ui.stock_analysis import render_stock_analysis
from ui.method import METHOD, EXTENSION
from ui.speech import speak, stop_speaking
try:
    from ui.chat_visuals import pick_visual, render_visual, text_question
except ImportError:   # after an update Streamlit Cloud can still hold the older module in memory: load the new file
    import importlib
    importlib.reload(importlib.import_module('ui.chat_visuals'))
    from ui.chat_visuals import pick_visual, render_visual, text_question

ROOT = Path(__file__).resolve().parent


def load_groq_key():
    """The Groq keys: on Streamlit Community Cloud they are app secrets (Settings > Secrets), locally they come from
    .env or the environment. GROQ_API_KEYS (a list, for failover) and/or GROQ_API_KEY (one key) are accepted.
    rag/ reads them from the environment, so secrets are copied there. Never printed."""
    for name in ('GROQ_API_KEYS', 'GROQ_API_KEY'):
        if os.getenv(name):
            continue
        try:
            value = st.secrets.get(name)
        except Exception:   # no secrets.toml at all: normal when running locally with .env
            value = None
        if isinstance(value, (list, tuple)):   # GROQ_API_KEYS = ["...", "..."]
            value = ','.join(str(key).strip() for key in value if str(key).strip())
        if value:
            os.environ[name] = str(value)


load_groq_key()
st.set_page_config(page_title='Wyckoff Research Lab', page_icon='📈', layout='wide')
st.markdown('''<style>
.block-container {padding-top:4.0rem; padding-bottom:3rem; max-width:1440px;}
h1 {letter-spacing:-1.5px; font-weight:750 !important;}
h2,h3 {letter-spacing:-.5px;}
[data-testid="stSidebar"] {border-right:1px solid #E1E7ED;}
[data-testid="stMetric"] {background:white;border:1px solid #E3E9EE;border-radius:12px;padding:16px;}
[data-testid="stMetricLabel"] {color:#65798A;font-size:12px;}
.eyebrow {font-size:11px;letter-spacing:2px;font-weight:700;color:#087F73;margin-bottom:6px;}
.intro {color:#627587;font-size:16px;max-width:820px;margin-top:-8px;margin-bottom:25px;}
.brand {font-size:23px;font-weight:800;letter-spacing:-1px;color:#162A3A;}
.brand span {color:#087F73;}
@media (max-width:1100px) {
  .block-container {padding-left:1.5rem; padding-right:1.5rem;}
  h1 {font-size:2rem !important;}
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
  [data-testid="stColumn"] {min-width:180px; flex:1 1 180px;}
}
</style>''', unsafe_allow_html=True)


def navigate(page):
    st.session_state['page'] = page


with st.sidebar:
    st.markdown('<div class="brand">W<span>.</span> Research Lab</div>', unsafe_allow_html=True)
    st.caption('WYCKOFF · PRICE, VOLUME & EVIDENCE')
    st.divider()
    page = st.radio('Workspace', ['Backtest Lab', 'Stock Analysis', 'Ask Wyckoff', 'Method & Evidence'], key='page')
    st.divider()
    st.caption('Price. Volume. Perspective.')
    st.caption('Read market structure, explore signals, and ask better questions.')
    st.button('Read the methodology', on_click=navigate, args=('Method & Evidence',), width='stretch')


def header(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="intro">{subtitle}</div>', unsafe_allow_html=True)


@st.cache_data
def read_qa(modified):
    return pd.read_csv(ROOT / 'data' / 'wyckoff_qa.csv').set_index('id')


@st.cache_resource(show_spinner=False)
def load_chat():
    from rag.chatbot import warm_up
    return warm_up()


def sync_read_aloud():
    st.session_state['read_aloud'] = st.session_state['read_aloud_toggle']


def chat_page():
    header('02 / KNOWLEDGE WORKSPACE', 'Ask. Question. Understand.',
           'Explore Wyckoff through your team’s knowledge base. Follow the evidence behind each answer.')
    qa = read_qa((ROOT/'data/wyckoff_qa.csv').stat().st_mtime_ns)
    section = st.selectbox('Search scope', ['All topics'] + sorted(qa.label.unique()))
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    left, right = st.columns([4, 1])
    left.caption(f'{len(qa):,} Q&A pairs · 6 research themes · Dataset content remains team-authored')
    if right.button('Clear conversation', width='stretch'):
        st.session_state.chat_messages = []
        st.rerun()

    def display(message):
        with st.chat_message(message['role']):
            if message['role'] == 'assistant':
                label = {'dataset':'From your knowledge base', 'general':'General knowledge · outside dataset',
                         'off_topic':'Outside scope', 'stock':'Stock analysis', 'fallback':'Service fallback'}
                st.caption(label.get(message['mode'], message['mode']))
            st.markdown(message['content'])
            if message['role'] == 'assistant':
                render_visual(message.get('visual'), key=message.get('id', 0))   # chart spec only; redrawn on every rerun
            if message.get('voice'):
                st.caption('🎤 Transcribed from your recording')
            if message.get('sources'):
                with st.expander(f"Retrieved evidence · {len(message['sources'])} Q&A entries"):
                    st.caption('These are retrieved passages, not verified sentence-level citations. Bibliographic coverage depends on the existing dataset.')
                    for source in message['sources']:
                        st.markdown(f"**#{source['id']} · {source['label']}** — {source['question']}")
                        if source['id'] in qa.index:
                            st.write(qa.loc[source['id'], 'answer'])
            if message.get('mode') == 'stock':
                st.button('Open Backtest Lab', key='stock_'+str(message.get('id', 0)), on_click=navigate, args=('Backtest Lab',))

    chat_area = st.container()   # messages go here, so the voice recorder below always stays under them
    with chat_area:
        for message in st.session_state.chat_messages:
            display(message)
    example = None
    if not st.session_state.chat_messages:
        cols = st.columns(3)
        for col, q in zip(cols, ['What is a spring?', 'How does Wyckoff manage risk?', 'How did Wyckoff start his career?']):
            if col.button(q, width='stretch'):
                example = q
    # Speech controls: one small row in the pinned bottom area, directly above the chat bar
    with st.bottom, st.container(horizontal=True, vertical_alignment='center', gap='medium'):
        st.toggle('Read answers aloud', value=st.session_state.get('read_aloud', False), key='read_aloud_toggle',
                  on_change=sync_read_aloud, help='Uses your browser’s built-in speech. Nothing is sent to a server.')
        if st.button('Stop speaking', type='tertiary', icon=':material/stop_circle:'):
            stop_speaking()
    # accept_audio adds Streamlit's own mic button inside the chat bar, next to the send arrow.
    # A recording arrives as a 16 kHz WAV in prompt.audio; Groq Whisper turns it into the question.
    prompt = st.chat_input('Ask about the Wyckoff method…', max_chars=4000, accept_audio=True)
    question, from_voice = example, False
    if prompt is not None and prompt.audio is not None:
        from rag.voice import VoiceError, transcribe
        try:
            with st.spinner('Transcribing your question…'):
                question, from_voice = transcribe(prompt.audio.getvalue(), prompt.audio.name), True
        except VoiceError as error:
            st.warning(str(error))   # empty or silent recording, transcription failed, ...
    elif prompt is not None and prompt.text.strip():
        question = prompt.text
    if question:
        with chat_area:
            history = [{'role':m['role'], 'content':m['content']} for m in st.session_state.chat_messages]
            user = {'role':'user', 'content':question, 'voice':from_voice}
            st.session_state.chat_messages.append(user)
            display(user)
            try:
                with st.spinner('Retrieving evidence and preparing an answer…'):
                    load_chat()
                    from rag.chatbot import ask
                    # The text answer gets the question without its visual request ("Draw the market cycle" ->
                    # "Explain the market cycle"); the chat history and the chart choice keep the original.
                    result = ask(text_question(question), section=None if section == 'All topics' else section,
                                 history=history, log=False)
                message = {'role':'assistant', 'content':result['answer'], 'mode':result['mode'],
                           'sources':result['sources'], 'id':len(st.session_state.chat_messages),
                           'visual':pick_visual(question, result['mode'])}
                if result['mode'] == 'stock':
                    matches = re.findall(r'\b(?:GOOGL|GOOG|META|AAPL|MSFT|TSLA|AMZN|NVDA)\b', question.upper())
                    if matches:
                        st.session_state['suggested_ticker'] = matches[0]
                        st.session_state['apply_suggested_ticker'] = True
            except Exception:
                message = {'role':'assistant','content':'The knowledge service is temporarily unavailable. Please retry your question. Market analysis remains available.',
                           'mode':'fallback','sources':[], 'id':len(st.session_state.chat_messages)}
            st.session_state.chat_messages.append(message)
            display(message)
            if st.session_state.get('read_aloud'):
                from rag.voice import speakable_text
                speak(speakable_text(message['content']))   # no markdown symbols, no general-answer prefix


def sync_extension():
    st.session_state['extension_enabled'] = st.session_state['extension_toggle']
    if not st.session_state['extension_enabled']:
        st.session_state.get('backtest_result', {}).pop('comparison', None)


def method_page():
    header('03 / METHODOLOGY', 'The logic behind the market cycle.',
           'Learn to read supply, demand and the tests that reveal a change in control.')
    st.markdown(METHOD)
    st.divider()
    st.markdown('### Further exploration')
    st.write(EXTENSION)
    st.toggle('Enable adaptive strategy comparison', value=st.session_state.get('extension_enabled',False),
              key='extension_toggle', on_change=sync_extension)
    if st.session_state.get('extension_enabled',False):
        st.caption('Run Backtest Lab to compare original signals with next-open fills, enhanced adaptive Wyckoff and buy & hold.')
        st.button('Open comparison workspace',on_click=navigate,args=('Backtest Lab',))


if not st.session_state.get('extension_enabled',False):
    st.session_state.get('backtest_result', {}).pop('comparison',None)

if page == 'Backtest Lab':
    render_backtest(header)
elif page == 'Stock Analysis':
    render_stock_analysis()
elif page == 'Ask Wyckoff':
    chat_page()
else:
    method_page()
