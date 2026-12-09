"""Voice controls on the Ask Wyckoff page, through Streamlit's script runner.
Whisper and ask() are replaced by fakes, so this runs offline and fast (the real Whisper call is in tests/test_voice.py).

The mic is st.chat_input's own recorder (accept_audio=True). AppTest can type into the chat bar but cannot record,
so a recording is simulated by letting st.chat_input return one recording on the next run."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from rag.prompts import GENERAL_PREFIX
from rag.voice import VoiceError

APP = Path(__file__).resolve().parents[1] / 'app.py'
SPOKEN_ANSWER = GENERAL_PREFIX + '**Accumulation** is a range where <b>large operators</b> buy.'


@pytest.fixture
def page(monkeypatch):
    import rag.chatbot
    import rag.voice
    calls, recordings = [], []

    def ask(q, section=None, history=None, log=False):
        calls.append(q)
        return {'answer': SPOKEN_ANSWER, 'mode': 'general', 'sources': []}

    def transcribe(audio, filename='recording.wav'):
        if audio == b'silence':
            raise VoiceError('The recording is silent. Check that the right microphone is selected and try again.')
        return 'What is a spring?'

    real_chat_input = streamlit.chat_input

    def chat_input(*args, **kwargs):
        value = real_chat_input(*args, **kwargs)   # still draws the real chat bar (typing keeps working)
        if recordings:                             # a simulated recording is sent once, like a real submit
            audio = recordings.pop(0)
            return SimpleNamespace(text='', audio=SimpleNamespace(getvalue=lambda: audio, name='audio.wav'))
        return value

    monkeypatch.setattr(rag.chatbot, 'warm_up', lambda: 0.0)
    monkeypatch.setattr(rag.chatbot, 'ask', ask)
    monkeypatch.setattr(rag.voice, 'transcribe', transcribe)
    monkeypatch.setattr(streamlit, 'chat_input', chat_input)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.radio[0].set_value('Ask Wyckoff').run()
    return at, calls, recordings


def speech_scripts(at):
    """The JavaScript the page sends to the browser through its 1-pixel st.iframe elements."""
    return [e.proto.srcdoc for e in at.get('iframe') if 'speechSynthesis' in e.proto.srcdoc]


def test_mic_is_inside_the_chat_bar_not_a_separate_recorder(page):
    at, calls, recordings = page
    assert not at.exception
    assert len(at.chat_input) == 1 and at.chat_input[0].proto.accept_audio
    assert len(at.audio_input) == 0   # the big recorder box is gone


def test_voice_question_is_transcribed_answered_once_and_marked(page):
    at, calls, recordings = page
    recordings.append(b'speech')
    at.run()
    assert not at.exception and calls == ['What is a spring?']
    assert len(at.chat_message) == 2
    assert any('Transcribed from your recording' in c.value for c in at.caption)
    assert not speech_scripts(at), 'nothing is spoken while the toggle is off'
    at.run()   # a chat-bar recording is sent once: a rerun must not answer it again
    assert calls == ['What is a spring?'] and len(at.chat_message) == 2


def test_silent_recording_shows_a_warning_not_a_crash(page):
    at, calls, recordings = page
    recordings.append(b'silence')
    at.run()
    assert not at.exception and calls == [] and len(at.chat_message) == 0
    assert any('silent' in w.value for w in at.warning)


def test_typed_question_read_aloud_escaped_and_stop_cancels(page):
    at, calls, recordings = page
    toggle = next(t for t in at.toggle if t.label == 'Read answers aloud')
    assert toggle.value is False
    toggle.set_value(True).run()
    at.chat_input[0].set_value('What is accumulation?').run()
    assert calls == ['What is accumulation?'] and len(at.chat_message) == 2
    assert not any('Transcribed from your recording' in c.value for c in at.caption)
    scripts = speech_scripts(at)
    assert not at.exception and len(scripts) == 1
    assert 'SpeechSynthesisUtterance' in scripts[0]
    assert 'Not from our Wyckoff dataset' not in scripts[0] and '**' not in scripts[0]
    assert '<b>' not in scripts[0] and '\\u003cb>' in scripts[0]   # "<" escaped: the answer cannot become HTML
    next(b for b in at.button if b.label == 'Stop speaking').click().run()
    scripts = speech_scripts(at)
    assert len(scripts) == 1 and 'cancel()' in scripts[0] and 'Utterance' not in scripts[0]
    # the toggle keeps its value after visiting another page
    at.sidebar.radio[0].set_value('Method & Evidence').run()
    at.sidebar.radio[0].set_value('Ask Wyckoff').run()
    assert next(t for t in at.toggle if t.label == 'Read answers aloud').value is True
