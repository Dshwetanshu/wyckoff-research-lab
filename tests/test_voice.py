"""Check the voice helpers: Whisper transcription of a recording made with the Mac's `say` command,
the error cases, and the text cleaning for reading answers aloud. Calls Groq (needs .env).
On machines without `say` (Windows, Linux) the two recording checks are skipped; the rest still runs.

Run from the project folder:  python -m tests.test_voice
"""
import io
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from rag import config, voice
from rag.prompts import GENERAL_PREFIX
from rag.voice import VoiceError, speakable_text, transcribe

TEST_QUESTION = "What is a spring in the Wyckoff method?"


def say_wav(text):
    """A 16 kHz 16-bit WAV recording of `text` spoken by macOS `say` (the same format st.audio_input sends)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "question.wav"
        subprocess.run(["say", "-o", str(path), "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
        return path.read_bytes()


def make_wav(samples, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return buffer.getvalue()


def silent_wav(seconds=1.0):
    return make_wav(np.zeros(int(16000 * seconds)))


def expect_voice_error(audio, what):
    try:
        transcribe(audio)
    except VoiceError as e:
        print(f"  PASS  {what}: {e}")
        return
    raise AssertionError(f"{what}: expected a VoiceError")


def main():
    if shutil.which("say"):   # macOS only
        audio = say_wav(TEST_QUESTION)
        t0 = time.time()
        text = transcribe(audio)
        print(f"say recording ({len(audio) / 1000:.0f} kB) -> transcript: {text!r} ({time.time() - t0:.2f} s)")
        assert text.strip(" .?").lower() == TEST_QUESTION.strip(" ?").lower(), text

        terms = say_wav("Is an upthrust after distribution the same as a UTAD? What does the Composite Man do in "
                        "a selling climax?")
        print(f"Wyckoff terms recording -> transcript: {transcribe(terms)!r}")
    else:
        print("SKIP  `say` recordings (no macOS `say` command on this machine)")
        audio = make_wav(8000 * np.sin(np.arange(16000) / 5))   # 1 s tone: enough for the failure check below

    print("Error cases:")
    expect_voice_error(b"", "empty recording")
    expect_voice_error(make_wav(8000 * np.sin(np.arange(3200) / 5)), "0.2 s recording")
    expect_voice_error(silent_wav(), "silent recording")
    expect_voice_error(b"this is not audio", "file that is not audio")
    real_model = config.WHISPER_MODEL
    config.WHISPER_MODEL = "no-such-whisper-model"   # only inside this test
    try:
        expect_voice_error(audio, "transcription failure (wrong model name)")
    finally:
        config.WHISPER_MODEL = real_model
    assert voice.config.WHISPER_MODEL == "whisper-large-v3-turbo"

    cleaned = speakable_text(GENERAL_PREFIX + "**Accumulation** is a _range_ where:\n- large operators buy\n"
                                              "- see [this](https://example.com)\n## Phase `C`")
    print(f"Speech text: {cleaned!r}")
    assert cleaned == "Accumulation is a range where: large operators buy see this Phase C", cleaned
    print("test_voice: all checks passed")


if __name__ == "__main__":
    main()
