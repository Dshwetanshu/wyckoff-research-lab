"""Several Groq API keys with automatic failover.

Keys come from GROQ_API_KEYS (comma-separated in .env or the environment; a list in Streamlit secrets, which
app.py copies into the environment) followed by GROQ_API_KEY, so a single-key setup keeps working unchanged.

call_with_failover(name, fn) runs fn(key) with the key that last worked for `name` (one model, or Whisper).
If Groq answers with a rate-limit or quota error it tries the next key and remembers the one that works.
Other errors are raised at once: a different key would not fix them.

Keys are never printed, logged or shown, not even in part: logs only say "key 2 of 4".
"""
import logging
import os
import threading

from dotenv import load_dotenv

from rag import config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_current = {}   # name (model or "whisper") -> index of the key that last worked


class RateLimitedOnAllKeys(Exception):
    """Every configured Groq key hit a rate limit or quota for this model."""


def load_keys():
    """The configured keys in order, without blanks or repeats."""
    load_dotenv(config.ENV_PATH)
    keys = []
    for value in (os.getenv("GROQ_API_KEYS", ""), os.getenv("GROQ_API_KEY", "")):
        for key in value.replace("\n", ",").split(","):
            key = key.strip().strip('"').strip("'")
            if key and key not in keys:
                keys.append(key)
    return keys


def require_keys():
    keys = load_keys()
    if not keys:
        raise RuntimeError("No Groq key: add GROQ_API_KEY (or GROQ_API_KEYS) to .env (see .env.example) "
                           "or to the app's Streamlit secrets")
    return keys


def retries_per_key(keys):
    """With one key, the client waits and retries as before. With several, it retries once and then
    moves on to the next key, which is faster than waiting for a limit to reset."""
    return config.MAX_RETRIES if len(keys) == 1 else 1


def is_rate_limit(error):
    """True for Groq's rate-limit and quota errors (HTTP 429, or a rate_limit / quota error code)."""
    if getattr(error, "status_code", None) == 429 or type(error).__name__ == "RateLimitError":
        return True
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    code = str(details.get("code", "") if isinstance(details, dict) else "").lower()
    return "rate_limit" in code or "quota" in code


def call_with_failover(name, fn):
    """fn(key) with the working key for `name`; on a rate limit, the next key. Raises RateLimitedOnAllKeys
    when every key is limited (the last Groq error is attached as its cause)."""
    keys = require_keys()
    with _lock:
        start = _current.get(name, 0) % len(keys)
    last_error = None
    for step in range(len(keys)):
        index = (start + step) % len(keys)
        try:
            result = fn(keys[index])
        except Exception as error:
            if not is_rate_limit(error):
                raise
            last_error = error
            if step + 1 < len(keys):
                logger.warning("Groq %s: key %d of %d hit a rate limit; switched to key %d of %d",
                               name, index + 1, len(keys), (index + 1) % len(keys) + 1, len(keys))
            continue
        with _lock:
            _current[name] = index
        return result
    logger.warning("Groq %s: all %d key(s) hit a rate limit", name, len(keys))
    raise RateLimitedOnAllKeys(f"All {len(keys)} Groq key(s) hit a rate limit for {name}") from last_error


def reset():
    """Forget which keys worked (used by tests)."""
    with _lock:
        _current.clear()
