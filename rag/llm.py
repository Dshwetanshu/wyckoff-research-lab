"""The Groq models (via langchain-groq): gpt-oss-120b writes answers, gpt-oss-20b does the small helper jobs.

The API key is loaded from .env into the environment, where ChatGroq finds it by itself,
so it never appears in our code, prints or logs.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from rag import config


def get_llm(model=None):
    """The answer model (created once per model name, then reused)."""
    return _client(model or config.LLM_MODEL)


def get_helper_llm(model=None):
    """The helper model for condense and classify."""
    return _client(model or config.HELPER_LLM_MODEL)


@lru_cache(maxsize=None)
def _client(model):
    load_dotenv(config.ENV_PATH)
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing: add it to .env (see .env.example) or to the app's Streamlit secrets")
    return ChatGroq(model=model, temperature=config.TEMPERATURE, max_retries=config.MAX_RETRIES, timeout=30)
