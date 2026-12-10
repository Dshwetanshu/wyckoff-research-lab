"""Voice helpers for the Ask Wyckoff page: speech -> text with Groq's Whisper, and answer -> plain text for reading aloud.

transcribe() uses the same Groq keys as the chat (rag/keys.py: never printed), with the same failover on rate limits.
"""
import io
import re
import wave
from functools import lru_cache

import numpy as np
from groq import Groq

from rag import config
from rag.keys import RateLimitedOnAllKeys, call_with_failover, load_keys, retries_per_key
from rag.prompts import GENERAL_PREFIX

MIN_SECONDS = 0.5        # shorter recordings count as empty
MIN_PEAK = 300           # loudest 16-bit sample below this (about 1% of full scale) = silence


class VoiceError(Exception):
    """A problem the page shows as a short message (empty recording, nothing heard, transcription failed)."""


@lru_cache(maxsize=None)
def _groq_client(key, retries):
    """One Whisper client per key (kept in memory only)."""
    return Groq(api_key=key, timeout=30, max_retries=retries)


def check_recording(audio_bytes):
    """Raise VoiceError if the recording is empty, too short or silent. Non-WAV audio is passed on unchecked."""
    if not audio_bytes:
        raise VoiceError("The recording is empty. Click the microphone, speak, then click it again to stop.")
    try:
        with wave.open(io.BytesIO(audio_bytes)) as w:
            seconds = w.getnframes() / w.getframerate()
            frames, sample_width = w.readframes(w.getnframes()), w.getsampwidth()
    except (wave.Error, EOFError):
        return   # not a WAV file we can read: let Whisper decide
    if seconds < MIN_SECONDS:
        raise VoiceError(f"The recording is too short ({seconds:.1f} s). Please try again.")
    if sample_width == 2 and np.abs(np.frombuffer(frames, dtype=np.int16).astype(int)).max(initial=0) < MIN_PEAK:
        raise VoiceError("The recording is silent. Check that the right microphone is selected and try again.")


def transcribe(audio_bytes, filename="recording.wav"):
    """Speech -> text with Groq's Whisper. The prompt lists Wyckoff terms so they are spelled correctly."""
    check_recording(audio_bytes)
    keys = load_keys()
    if not keys:
        raise VoiceError("No Groq key: add GROQ_API_KEY (or GROQ_API_KEYS) to .env or to the app's Streamlit secrets")
    retries = min(2, retries_per_key(keys))

    def attempt(key):
        return _groq_client(key, retries).audio.transcriptions.create(
            file=(filename, audio_bytes), model=config.WHISPER_MODEL, prompt=config.WHISPER_PROMPT,
            language="en", temperature=0, response_format="json")

    try:
        result = call_with_failover("whisper", attempt)
    except RateLimitedOnAllKeys:
        raise VoiceError("The speech service is busy right now (rate limit). Please try again shortly or type your question.")
    except Exception as e:   # network error, bad audio ...: short message, never the key
        raise VoiceError(f"Transcription failed ({type(e).__name__}). Please try again or type your question.")
    text = (result.text or "").strip()
    if not text:
        raise VoiceError("No speech was recognised. Please try again.")
    return text


def speakable_text(answer):
    """The answer as plain sentences for text-to-speech: no general-answer prefix and no markdown symbols."""
    text = answer.removeprefix(GENERAL_PREFIX)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)             # code blocks
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)          # [link text](url) -> link text
    text = re.sub(r"^\s{0,3}(#+|>|[-*+]|\d+\.)\s+", "", text, flags=re.M)   # headings, quotes, list markers
    text = re.sub(r"[*_`#~|]", "", text)                           # bold, italics, code, table bars
    return re.sub(r"\s+", " ", text).strip()
