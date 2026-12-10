"""Several Groq keys with failover (rag/keys.py). Rate limits are simulated: no real Groq calls.

The real .env is never read here (ENV_PATH points to an empty file), so no real key can appear in a test or
in an assertion message. Test keys are made-up strings."""
import io
import logging
import os
import wave
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx
import numpy as np
import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import rag.llm
import rag.voice
from rag import config, keys
from rag.keys import RateLimitedOnAllKeys, call_with_failover, is_rate_limit, load_keys, require_keys
from rag.prompts import QuestionCategory, classify_prompt, condense_prompt

APP = Path(__file__).resolve().parents[1] / 'app.py'
KEYS = ['test-key-one', 'test-key-two', 'test-key-three']


@pytest.fixture(autouse=True)
def isolated_keys(monkeypatch, tmp_path):
    empty_env = tmp_path / '.env'
    empty_env.write_text('')
    monkeypatch.setattr(config, 'ENV_PATH', empty_env)
    for name in ('GROQ_API_KEYS', 'GROQ_API_KEY'):
        monkeypatch.setenv(name, 'placeholder')
        monkeypatch.delenv(name)
    keys.reset()
    yield
    keys.reset()
    for name in ('GROQ_API_KEYS', 'GROQ_API_KEY'):
        os.environ.pop(name, None)


def use_keys(monkeypatch, values=KEYS):
    monkeypatch.setenv('GROQ_API_KEYS', ','.join(values))


def rate_limit(status=429, code='rate_limit_exceeded'):
    response = httpx.Response(status, request=httpx.Request('POST', 'https://api.groq.com/openai/v1/chat/completions'))
    body = {'error': {'message': 'Rate limit reached (tokens per day)', 'type': 'tokens', 'code': code}}
    cls = groq.RateLimitError if status == 429 else groq.APIStatusError
    return cls('Rate limit reached', response=response, body=body)


def auth_error():
    response = httpx.Response(401, request=httpx.Request('POST', 'https://api.groq.com/openai/v1/chat/completions'))
    return groq.AuthenticationError('Invalid API Key', response=response, body={'error': {'code': 'invalid_api_key'}})


def assert_no_key_in(text):
    for key in KEYS:
        assert key not in text
        assert key[-6:] not in text   # not even part of a key


# ---- reading the keys ----

def test_keys_from_list_and_single_key_in_order_without_repeats(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEYS', ' test-key-one, "test-key-two",, test-key-one ')
    monkeypatch.setenv('GROQ_API_KEY', 'test-key-three')
    assert load_keys() == KEYS


def test_single_key_setup_still_works(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'test-key-one')
    assert load_keys() == ['test-key-one']
    assert keys.retries_per_key(load_keys()) == config.MAX_RETRIES   # unchanged behaviour with one key
    assert keys.retries_per_key(KEYS) == 1                            # several keys: move on quickly


def test_missing_keys_give_a_clear_error():
    with pytest.raises(RuntimeError, match='GROQ_API_KEY'):
        require_keys()


def test_keys_from_env_file(monkeypatch, tmp_path):
    env = tmp_path / 'keys.env'
    env.write_text('GROQ_API_KEYS=test-key-one,test-key-two\n')
    monkeypatch.setattr(config, 'ENV_PATH', env)
    assert load_keys() == KEYS[:2]


def test_secrets_list_is_copied_to_the_environment():
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.secrets['GROQ_API_KEYS'] = KEYS[:2]
    at.run()
    assert not at.exception
    assert os.environ['GROQ_API_KEYS'] == 'test-key-one,test-key-two'
    assert load_keys() == KEYS[:2]


# ---- which errors switch keys ----

@pytest.mark.parametrize('error, expected', [
    (rate_limit(), True),
    (rate_limit(413, 'rate_limit_exceeded'), True),    # "request too large for your tokens-per-minute limit"
    (rate_limit(400, 'insufficient_quota'), True),
    (auth_error(), False),
    (ValueError('empty answer'), False),
    (TimeoutError(), False),
])
def test_is_rate_limit(error, expected):
    assert is_rate_limit(error) is expected


# ---- failover ----

def test_switches_to_the_next_key_and_remembers_it(monkeypatch, caplog):
    use_keys(monkeypatch)
    tried = []

    def call(key):
        tried.append(key)
        if key == 'test-key-one':
            raise rate_limit()
        return f'answer from key {KEYS.index(key) + 1}'

    with caplog.at_level(logging.WARNING):
        assert call_with_failover('model-a', call) == 'answer from key 2'
        assert call_with_failover('model-a', call) == 'answer from key 2'
    assert tried == ['test-key-one', 'test-key-two', 'test-key-two']   # the second call starts at the working key
    assert 'switched to key 2 of 3' in caplog.text
    assert_no_key_in(caplog.text)


def test_working_key_is_remembered_per_model(monkeypatch):
    use_keys(monkeypatch)
    limited = {('model-a', 'test-key-one')}

    def call_for(model):
        def call(key):
            if (model, key) in limited:
                raise rate_limit()
            return key
        return call

    assert call_with_failover('model-a', call_for('model-a')) == 'test-key-two'
    assert call_with_failover('model-b', call_for('model-b')) == 'test-key-one'   # model-b still starts at key 1


def test_wraps_around_to_earlier_keys(monkeypatch):
    use_keys(monkeypatch)
    keys._current['model-a'] = 2   # key 3 worked last time

    def call(key):
        if key == 'test-key-three':
            raise rate_limit()
        return key

    assert call_with_failover('model-a', call) == 'test-key-one'


def test_other_errors_are_not_retried_with_other_keys(monkeypatch):
    use_keys(monkeypatch)
    tried = []

    def call(key):
        tried.append(key)
        raise auth_error()

    with pytest.raises(groq.AuthenticationError):
        call_with_failover('model-a', call)
    assert tried == ['test-key-one']


def test_every_key_limited(monkeypatch, caplog):
    use_keys(monkeypatch)
    with caplog.at_level(logging.WARNING), pytest.raises(RateLimitedOnAllKeys) as info:
        call_with_failover('model-a', lambda key: (_ for _ in ()).throw(rate_limit()))
    assert 'All 3 Groq key(s)' in str(info.value)
    assert 'all 3 key(s) hit a rate limit' in caplog.text
    assert_no_key_in(str(info.value) + caplog.text)


# ---- the chat models (answer + helper) ----

class FakeChat:
    """Stands in for ChatGroq: rate-limited for the (model, key) pairs in `limited`."""
    calls = []

    def __init__(self, model, key, limited):
        self.model, self.key, self.limited = model, key, limited

    def _check(self):
        FakeChat.calls.append((self.model, KEYS.index(self.key) + 1))
        if (self.model, self.key) in self.limited or (self.model, '*') in self.limited:
            raise rate_limit()

    def invoke(self, input, config=None, **kwargs):
        self._check()
        return AIMessage(content=f'reply from {self.model}')

    def with_structured_output(self, schema, **kwargs):
        chat = self

        class Structured:
            def invoke(self, input, config=None, **kwargs):
                chat._check()
                return schema(category='wyckoff_trading')
        return Structured()


@pytest.fixture
def fake_groq(monkeypatch):
    use_keys(monkeypatch)
    limited = set()
    FakeChat.calls = []
    monkeypatch.setattr(rag.llm, '_chat', lambda model, key, retries: FakeChat(model, key, limited))
    return limited


def test_answer_model_fails_over_inside_a_chain(fake_groq):
    fake_groq.add((config.LLM_MODEL, 'test-key-one'))
    chain = condense_prompt | rag.llm.get_llm()
    reply = chain.invoke({'conversation': 'User: hi', 'question': 'And after a spring?'})
    assert reply.content == f'reply from {config.LLM_MODEL}'
    assert FakeChat.calls == [(config.LLM_MODEL, 1), (config.LLM_MODEL, 2)]


def test_structured_output_fails_over(fake_groq):
    fake_groq.update({(config.HELPER_LLM_MODEL, 'test-key-one'), (config.HELPER_LLM_MODEL, 'test-key-two')})
    classifier = classify_prompt | rag.llm.get_helper_llm().with_structured_output(QuestionCategory)
    assert classifier.invoke({'question': 'What is a spring?'}).category == 'wyckoff_trading'
    assert FakeChat.calls == [(config.HELPER_LLM_MODEL, n) for n in (1, 2, 3)]


def test_helper_limited_on_every_key_retries_once_with_the_answer_model(fake_groq, caplog):
    fake_groq.add((config.HELPER_LLM_MODEL, '*'))
    with caplog.at_level(logging.WARNING):
        reply = (condense_prompt | rag.llm.get_helper_llm()).invoke({'conversation': '', 'question': 'q'})
    assert reply.content == f'reply from {config.LLM_MODEL}'
    assert FakeChat.calls == [(config.HELPER_LLM_MODEL, n) for n in (1, 2, 3)] + [(config.LLM_MODEL, 1)]
    assert f'retrying this step once with {config.LLM_MODEL}' in caplog.text
    assert_no_key_in(caplog.text)


def test_every_key_and_both_models_limited_gives_the_fallback_answer(fake_groq):
    from rag.chatbot import run_graph
    from rag.graph import build_graph
    fake_groq.update({(config.HELPER_LLM_MODEL, '*'), (config.LLM_MODEL, '*')})
    state = run_graph('What is a spring?', log=False, graph=build_graph())
    assert state['mode'] == 'fallback'
    assert 'classify: RateLimitedOnAllKeys' in state['error']
    helper_calls = [c for c in FakeChat.calls if c[0] == config.HELPER_LLM_MODEL]
    answer_calls = [c for c in FakeChat.calls if c[0] == config.LLM_MODEL]
    assert len(helper_calls) == 3 and len(answer_calls) == 3   # each key once per model, then the fallback


def test_graph_answers_when_only_the_first_key_is_limited(fake_groq):
    from rag.chatbot import run_graph
    from rag.graph import build_graph
    fake_groq.update({(config.HELPER_LLM_MODEL, 'test-key-one'), (config.LLM_MODEL, 'test-key-one')})
    state = run_graph('What is a spring?', log=False, graph=build_graph())
    assert state['mode'] == 'dataset' and state['answer'] == f'reply from {config.LLM_MODEL}'
    # each model tried key 1 once, then stayed on key 2
    assert FakeChat.calls.count((config.HELPER_LLM_MODEL, 1)) == 1 and FakeChat.calls.count((config.LLM_MODEL, 1)) == 1


# ---- Whisper ----

def speech_wav():
    t = np.arange(16000) / 16000
    samples = (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.fixture
def fake_whisper(monkeypatch):
    use_keys(monkeypatch)
    limited, tried = set(), []

    def client(key, retries):
        def create(**kwargs):
            tried.append(KEYS.index(key) + 1)
            if key in limited:
                raise rate_limit()
            return SimpleNamespace(text='What is a spring?')
        return SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))

    monkeypatch.setattr(rag.voice, '_groq_client', client)
    return limited, tried


def test_whisper_fails_over(fake_whisper):
    limited, tried = fake_whisper
    limited.add('test-key-one')
    assert rag.voice.transcribe(speech_wav()) == 'What is a spring?'
    assert rag.voice.transcribe(speech_wav()) == 'What is a spring?'
    assert tried == [1, 2, 2]


def test_whisper_limited_on_every_key_shows_a_short_message(fake_whisper):
    limited, tried = fake_whisper
    limited.update(KEYS)
    with pytest.raises(rag.voice.VoiceError, match='busy') as info:
        rag.voice.transcribe(speech_wav())
    assert tried == [1, 2, 3]
    assert_no_key_in(str(info.value))
