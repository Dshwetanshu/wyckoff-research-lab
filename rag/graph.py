"""The chat flow as a LangGraph graph.

condense -> classify -> retrieve -> [rewrite_search] -> route -> one of: stock / answer_dataset / off_topic /
                                                               answer_general / fallback

rewrite_search runs only if the best re-ranker score is below STRONG (and config.SEARCH_REWRITE is on): the helper
model rewrites the question in Wyckoff terms and the search is repeated with both texts (see needs_search_rewrite).

Route rules, checked in this order:
  a) stock_request                     -> stock          (send the user to the Backtest tab)
  b) top re-ranker score >= STRONG     -> answer_dataset (if the model says NOT_COVERED -> answer_general)
  c) classified off_topic              -> off_topic
  d) top cosine score < OFF_TOPIC_MAX  -> off_topic      (backup if the classifier missed it)
  e) otherwise                         -> answer_general
Any model error -> fallback (best-matching dataset answer).
"""
import csv
import datetime
import logging
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from rag import config
from rag.llm import get_helper_llm, get_llm
from rag.prompts import (GENERAL_PREFIX, NOT_SURE_REPLY, OFF_TOPIC_REPLY, STOCK_REPLY, QuestionCategory, classify_prompt,
                         condense_prompt, dataset_prompt, format_history, format_pairs, general_prompt,
                         search_rewrite_prompt)
from rag.retriever import retrieve, vector_retrieve

logger = logging.getLogger(__name__)


class ChatState(TypedDict, total=False):
    question: str                # what the user typed
    section: Optional[str]       # optional label filter
    history: list                # earlier messages: [{"role": "user"/"assistant", "content": ...}, ...]
    standalone_question: str     # question rewritten so it makes sense on its own
    search_question: str         # the text actually used for search and answering (original or standalone)
    search_used: str             # "same" (no rewrite), "standalone" or "original"
    search_rewrite: Optional[str]  # search_question in Wyckoff terms (only when the first search was weak)
    top_score_before_rewrite: float  # best re-ranker score of the first search, kept for debugging
    category: str                # wyckoff_trading / stock_request / off_topic
    sources: list                # retrieved pairs (best first)
    top_score: float             # best re-ranker score (0-1)
    top_vector_score: float      # best first-stage cosine score
    answer: str
    mode: str                    # dataset / general / off_topic / stock / fallback
    # extra fields used for routing, logging and testing
    route_rule: str              # which rule fired: a-e or fallback
    not_covered: bool            # True if the DATASET answer said NOT_COVERED
    error: str                   # set when a model call fails
    log: bool                    # write general / off_topic questions to logs/unanswered.csv?


# Which node each route rule leads to
ROUTE_TO_NODE = {"a": "stock", "b": "answer_dataset", "c": "off_topic", "d": "off_topic",
                 "e": "answer_general", "fallback": "fallback"}


def choose_route(state, strong=None, off_topic_max=None):
    """The routing rules a-e as a plain function (no model calls), so they are easy to test."""
    strong = config.STRONG if strong is None else strong
    off_topic_max = config.OFF_TOPIC_MAX if off_topic_max is None else off_topic_max
    if state.get("error"):
        return "fallback"
    if state["category"] == "stock_request":
        return "a"
    if state["top_score"] >= strong:
        return "b"
    if state["category"] == "off_topic":
        return "c"
    if state["top_vector_score"] < off_topic_max:
        return "d"
    return "e"


def needs_search_rewrite(state, strong=None, enabled=None):
    """Rewrite the question for a second search only if: the feature is on, no model call failed, it is not a
    stock request (rule a wins anyway) and the first search found no strong match."""
    strong = config.STRONG if strong is None else strong
    enabled = config.SEARCH_REWRITE if enabled is None else enabled
    return (enabled and not state.get("error") and state["category"] != "stock_request"
            and state["top_score"] < strong)


def rewrite_for_search(question, helper_model=None):
    """The question in Wyckoff terminology (helper model). Used only to find more candidate pairs."""
    reply = (search_rewrite_prompt | get_helper_llm(helper_model)).invoke({"question": question})
    return reply.content.strip()


def log_unanswered(state, mode):
    """Append one row to logs/unanswered.csv (header written when the file is new or empty)."""
    path = config.UNANSWERED_LOG_PATH
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "question", "mode", "top_score", "top_vector_score"])
        writer.writerow([datetime.datetime.now().isoformat(timespec="seconds"), state["search_question"], mode,
                         round(state["top_score"], 4), round(state["top_vector_score"], 4)])


def is_just_not_sure(text):
    """True if a general answer is only "I'm not sure" (possibly with a few more words)."""
    t = text.strip().lower().replace("\u2019", "'")
    return (t.startswith("i'm not sure") or t.startswith("i am not sure")) and len(t.split()) <= 12


def failed(step, error):
    """Record a model error: type + short message only (never the key)."""
    logger.warning("%s failed (%s)", step, type(error).__name__)
    return f"{step}: {type(error).__name__}"


def build_graph(llm_model=None, strong=None, off_topic_max=None, helper_model=None, search_rewrite=None):
    """Build and compile the chat graph. The parameters exist for testing (wrong model name, other cutoffs);
    normally they are None and the values from rag/config.py are used.
    llm_model writes the answers; helper_model (smaller) rewrites follow-ups, classifies questions and
    rewrites weak searches; search_rewrite switches the rewrite_search step on/off."""

    def condense(state):
        if not state.get("history"):
            return {"standalone_question": state["question"]}
        try:
            reply = (condense_prompt | get_helper_llm(helper_model)).invoke(
                {"conversation": format_history(state["history"]), "question": state["question"]})
            return {"standalone_question": reply.content.strip() or state["question"]}
        except Exception as e:
            return {"standalone_question": state["question"], "error": failed("condense", e)}

    def classify(state):
        if state.get("error"):
            return {}
        try:
            classifier = classify_prompt | get_helper_llm(helper_model).with_structured_output(QuestionCategory)
            return {"category": classifier.invoke({"question": state["standalone_question"]}).category}
        except Exception as e:
            return {"error": failed("classify", e)}

    def retrieve_impl(state):
        original, standalone = state["question"], state["standalone_question"]
        pairs, used, search_question = retrieve(standalone, section=state.get("section")), "same", standalone
        if standalone.strip().lower() != original.strip().lower():
            # The question was rewritten: search with both versions and keep the one whose best pair
            # gets the higher re-ranker score (protects against a rewrite that changed the topic).
            original_pairs = retrieve(original, section=state.get("section"))
            if original_pairs[0]["score"] > pairs[0]["score"]:
                pairs, used, search_question = original_pairs, "original", original
            else:
                used = "standalone"
        # "Is this about trading at all?" uses the best cosine score over the WHOLE dataset (no section filter),
        # the same score the OFF_TOPIC_MAX cutoff was chosen on in Step 4b.
        best_cosine = vector_retrieve(search_question, k=1)[0]["score"]
        return {"sources": pairs, "top_score": pairs[0]["score"], "top_vector_score": best_cosine,
                "search_question": search_question, "search_used": used}

    def retrieve_node(state):
        try:
            return retrieve_impl(state)
        except Exception as e:
            return {"sources": [], "top_score": 0.0, "top_vector_score": 0.0,
                    "search_question": state["standalone_question"], "search_used": "same",
                    "error": failed("retrieve", e)}

    def rewrite_search(state):
        question = state["search_question"]
        try:
            rewrite = rewrite_for_search(question, helper_model)
        except Exception as e:
            failed("rewrite_search", e)   # search-only step: keep the first search's results, no fallback needed
            return {"search_rewrite": None}
        if not rewrite or rewrite.lower() == question.strip().lower():
            return {"search_rewrite": None}   # nothing to add
        # Candidates from both texts, but the re-ranker scores them against the user's (standalone) question
        try:
            pairs = retrieve(question, section=state.get("section"), extra_query=rewrite)
            if not pairs:
                return {"search_rewrite": None}
        except Exception as e:
            failed("rewrite_retrieve", e)
            return {"search_rewrite": None}
        return {"sources": pairs, "top_score": pairs[0]["score"], "search_rewrite": rewrite,
                "top_score_before_rewrite": state["top_score"]}

    def route(state):
        return {"route_rule": choose_route(state, strong, off_topic_max)}

    def stock(state):
        return {"answer": STOCK_REPLY, "mode": "stock"}

    def answer_dataset(state):
        try:
            reply = (dataset_prompt | get_llm(llm_model)).invoke(
                {"context": format_pairs(state["sources"]), "question": state["search_question"]})
            text = reply.content.strip()
            if text.strip(" .").upper() == "NOT_COVERED":
                return {"not_covered": True}
            if not text:
                raise ValueError("empty answer")
            return {"answer": text, "mode": "dataset", "not_covered": False}
        except Exception as e:
            return {"error": failed("answer_dataset", e)}

    def off_topic(state):
        if state.get("log", True):
            log_unanswered(state, "off_topic")
        return {"answer": OFF_TOPIC_REPLY, "mode": "off_topic"}

    def answer_general(state):
        try:
            reply = (general_prompt | get_llm(llm_model)).invoke(
                {"context": format_pairs(state["sources"]), "question": state["search_question"]})
            text = reply.content.strip()
            if not text:
                raise ValueError("empty answer")
            if state.get("log", True):
                log_unanswered(state, "general")
            if is_just_not_sure(text):
                return {"answer": NOT_SURE_REPLY, "mode": "general"}
            return {"answer": GENERAL_PREFIX + text, "mode": "general"}
        except Exception as e:
            return {"error": failed("answer_general", e)}

    def fallback(state):
        cutoff = config.STRONG if strong is None else strong
        if state.get("sources") and state.get("top_score", 0) >= cutoff and state.get("category") not in {"stock_request", "off_topic"}:
            return {"answer": "Answer service unavailable. Relevant dataset excerpt:\n\n" + state["sources"][0]["answer"],
                    "mode": "fallback"}
        return {"answer": "The answer service is unavailable and no sufficiently relevant dataset excerpt can be shown. Please retry.",
                "mode": "fallback", "sources": []}

    g = StateGraph(ChatState)
    for name, fn in [("condense", condense), ("classify", classify), ("retrieve", retrieve_node),
                     ("rewrite_search", rewrite_search), ("route", route),
                     ("stock", stock), ("answer_dataset", answer_dataset), ("off_topic", off_topic),
                     ("answer_general", answer_general), ("fallback", fallback)]:
        g.add_node(name, fn)

    g.add_edge(START, "condense")
    g.add_edge("condense", "classify")
    g.add_edge("classify", "retrieve")
    g.add_conditional_edges("retrieve",
                            lambda s: "weak" if needs_search_rewrite(s, strong, search_rewrite) else "strong",
                            {"weak": "rewrite_search", "strong": "route"})
    g.add_edge("rewrite_search", "route")
    g.add_conditional_edges("route", lambda s: s["route_rule"], ROUTE_TO_NODE)
    g.add_conditional_edges("answer_dataset",
                            lambda s: "error" if s.get("error") else ("not_covered" if s.get("not_covered") else "done"),
                            {"error": "fallback", "not_covered": "answer_general", "done": END})
    g.add_conditional_edges("answer_general", lambda s: "error" if s.get("error") else "done",
                            {"error": "fallback", "done": END})
    for name in ["stock", "off_topic", "fallback"]:
        g.add_edge(name, END)
    return g.compile()
