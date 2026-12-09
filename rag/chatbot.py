"""What the UI imports:

    from rag.chatbot import ask, warm_up

    warm_up()                                   # once at startup (loads models, index, LLM client)
    result = ask("What is a spring?")           # {"answer": str, "mode": str, "sources": list}
"""
import time
from functools import lru_cache

from rag import config
from rag.graph import build_graph
from rag.llm import get_helper_llm, get_llm
from rag.retriever import get_index, get_reranker, retrieve, valid_sections


@lru_cache(maxsize=None)
def get_graph():
    """The chat graph with the settings from rag/config.py (built once)."""
    return build_graph()


def as_sources(pairs):
    """Sources shown to the user (the answer text itself is left out)."""
    return [{"id": p["id"], "question": p["question"], "label": p["label"],
             "score": round(p["score"], 3), "vector_score": round(p["vector_score"], 3)} for p in pairs]


def run_graph(question, section=None, history=None, log=True, graph=None):
    """Run the graph and return its full final state (useful for testing and debugging)."""
    return (graph or get_graph()).invoke(
        {"question": question, "section": section, "history": history or [], "log": log})


def ask(question, section=None, history=None, log=True):
    """Answer one user question.

    question: the user's message
    section:  optional label to search only that part of the dataset (see rag.retriever.valid_sections())
    history:  earlier messages, oldest first: [{"role": "user" or "assistant", "content": "..."}, ...]
    log:      write general / off_topic questions to logs/unanswered.csv

    Returns {"answer": str (markdown), "mode": "dataset"|"general"|"off_topic"|"stock"|"fallback", "sources": list}
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question first.")
    if len(question) > 4000:
        raise ValueError("Please keep questions under 4,000 characters.")
    if section is not None and section not in valid_sections():
        raise ValueError("Unknown dataset section.")
    state = run_graph(question.strip(), section, history, log)
    if state["mode"] == "dataset":
        sources = as_sources(state["sources"])
    elif state["mode"] == "fallback":
        sources = as_sources(state["sources"][:1])
    else:
        sources = []   # general / off_topic / stock answers do not come from our dataset
    return {"answer": state["answer"], "mode": state["mode"], "sources": sources}


def warm_up():
    """Load everything once so the first real question is fast: embedding model + index, re-ranker,
    both LLM clients and graph. Also runs one search to absorb one-time setup costs. Returns the seconds taken."""
    t0 = time.time()
    get_index(config.EMBEDDING_MODEL)
    get_reranker()
    retrieve("warm-up question")
    get_llm()
    get_helper_llm()
    get_graph()
    return time.time() - t0
