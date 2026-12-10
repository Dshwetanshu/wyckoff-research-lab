"""The Groq models (via langchain-groq): gpt-oss-120b writes answers, gpt-oss-20b does the small helper jobs.

Keys come from .env, the environment or Streamlit secrets (see rag/keys.py). They are passed straight to the
Groq client and never appear in prints or logs. With several keys, a call that hits a rate limit or quota is
repeated with the next key; if the helper model is limited on every key, the step is retried once with the
answer model.
"""
import logging
from functools import lru_cache

from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from rag import config
from rag.keys import RateLimitedOnAllKeys, call_with_failover, require_keys, retries_per_key

logger = logging.getLogger(__name__)


class FailoverChat(Runnable):
    """A Groq chat model that moves to the next key on a rate limit. Used like ChatGroq in chains
    (prompt | get_llm()) and with .with_structured_output(Schema)."""

    def __init__(self, model, backup_model=None, wrap=None):
        self.model, self.backup_model, self.wrap = model, backup_model, wrap

    def _run(self, model, input, config_, kwargs):
        retries = retries_per_key(require_keys())

        def attempt(key):
            chat = _chat(model, key, retries)
            return (self.wrap(chat) if self.wrap else chat).invoke(input, config_, **kwargs)

        return call_with_failover(model, attempt)

    def invoke(self, input, config=None, **kwargs):
        try:
            return self._run(self.model, input, config, kwargs)
        except RateLimitedOnAllKeys:
            if not self.backup_model or self.backup_model == self.model:
                raise
            logger.warning("Groq %s is rate-limited on every key; retrying this step once with %s",
                           self.model, self.backup_model)
            return self._run(self.backup_model, input, config, kwargs)

    def with_structured_output(self, schema, **kwargs):
        return FailoverChat(self.model, self.backup_model, wrap=lambda chat: chat.with_structured_output(schema, **kwargs))


def get_llm(model=None):
    """The answer model."""
    require_keys()   # a missing key is reported here, as before
    return FailoverChat(model or config.LLM_MODEL)


def get_helper_llm(model=None):
    """The helper model for condense, classify and the search rewrite (the answer model is its backup)."""
    require_keys()
    return FailoverChat(model or config.HELPER_LLM_MODEL, backup_model=config.LLM_MODEL)


@lru_cache(maxsize=None)
def _chat(model, key, retries):
    """One client per model and key (kept in memory only)."""
    return ChatGroq(model=model, api_key=key, temperature=config.TEMPERATURE, max_retries=retries, timeout=30)
