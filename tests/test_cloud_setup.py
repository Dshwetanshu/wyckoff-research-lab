"""Settings that matter for Streamlit Community Cloud: the Groq key from secrets, no fixed port, CPU-only torch."""
import os
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app.py'


@pytest.fixture
def no_key_in_env(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'placeholder')
    monkeypatch.delenv('GROQ_API_KEY')   # removed for the test, the original state comes back afterwards
    yield
    os.environ.pop('GROQ_API_KEY', None)


def test_groq_key_comes_from_streamlit_secrets(no_key_in_env):
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.secrets['GROQ_API_KEY'] = 'test-key-from-secrets'
    at.run()
    assert not at.exception
    assert os.environ['GROQ_API_KEY'] == 'test-key-from-secrets'


def test_environment_key_wins_over_secrets(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'test-key-from-env')
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.secrets['GROQ_API_KEY'] = 'test-key-from-secrets'
    at.run()
    assert os.environ['GROQ_API_KEY'] == 'test-key-from-env'


def test_app_starts_without_secrets_or_key(no_key_in_env):
    at = AppTest.from_file(str(APP), default_timeout=60).run()   # .env is only read when the first question arrives
    assert not at.exception
    assert 'GROQ_API_KEY' not in os.environ


def test_config_does_not_fix_address_or_port():
    server = tomllib.loads((ROOT / '.streamlit' / 'config.toml').read_text())['server']
    assert 'port' not in server and 'address' not in server   # Community Cloud expects the default port 8501


def test_torch_is_cpu_only_on_linux():
    text = (ROOT / 'requirements.txt').read_text()
    assert '--find-links https://download.pytorch.org/whl/cpu/torch/' in text
    assert 'torch==2.15.0+cpu; sys_platform == "linux"' in text
