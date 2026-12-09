"""Voice helpers for the Ask Wyckoff page: speech -> text with Groq's Whisper, and answer -> plain text for reading aloud.

transcribe() uses the same GROQ_API_KEY from .env (loaded into the environment, never printed).
"""
import io
import os
import re
import wave
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv
from groq import Groq

from rag import config
from rag.prompts import GENERAL_PREFIX

MIN_SECONDS = 0.5        # shorter recordings count as empty
MIN_PEAK = 300           # loudest 16-bit sample below this (about 1% of full scale) = silence


class VoiceError(Exception):
    """A problem the page shows as a short message (empty recording, nothing heard, transcription failed)."""


@lru_cache(maxsize=None)
def _groq_client():
    load_dotenv(config.ENV_PATH)
    if not os.getenv("GROQ_API_KEY"):
        raise VoiceError("GROQ_API_KEY is missing: add it to .env or to the app's Streamlit secrets")
    return Groq(timeout=30, max_retries=2)   # reads GROQ_API_KEY from the environment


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
    try:
        result = _groq_client().audio.transcriptions.create(
            file=(filename, audio_bytes), model=config.WHISPER_MODEL, prompt=config.WHISPER_PROMPT,
            language="en", temperature=0, response_format="json")
    except VoiceError:
        raise
    except Exception as e:   # network error, rate limit, bad audio ...: short message, never the key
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
