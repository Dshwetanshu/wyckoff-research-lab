"""Developer test page for the chatbot backend (NOT the team's final UI).

Start it from the project folder:
    .venv/bin/streamlit run test_ui.py
"""
import time

import streamlit as st

from rag.chatbot import as_sources, run_graph, warm_up
from rag.retriever import valid_sections

st.set_page_config(page_title="Wyckoff chatbot - test page", page_icon="📈")

MODE_COLORS = {"dataset": "green", "general": "orange", "off_topic": "gray", "stock": "blue", "fallback": "red"}

EXAMPLES = {
    "dataset": "What is a spring in the Wyckoff method?",
    "general": "What is the Sharpe ratio?",
    "off-topic": "What's the best pizza place in Boston?",
    "stock": "Backtest the Wyckoff strategy on GOOGL",
    "follow-up": "How should I place a stop after one?",   # needs an earlier question about springs
}
FOLLOW_UP_FIRST = "What is a spring?"


# ---- Load models, index and LLM clients once per server ----
@st.cache_resource(show_spinner=False)
def load_backend():
    return warm_up()


with st.spinner("Loading models, index and LLM clients (first time only)..."):
    warm_up_seconds = load_backend()

if "messages" not in st.session_state:
    st.session_state.messages = []   # [{"role", "content", and for answers: "mode", "sources", "debug"}]


# ---- Sidebar ----
with st.sidebar:
    st.header("Test settings")
    section_choice = st.selectbox("Section", ["All"] + list(valid_sections()))
    section = None if section_choice == "All" else section_choice
    log_questions = st.checkbox("Log questions", value=False,
                                help="Write general / off-topic questions to logs/unanswered.csv")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Example questions")
    clicked = None
    for label, question in EXAMPLES.items():
        if st.button(f"{label}: {question}", key=f"example_{label}", use_container_width=True):
            clicked = label
    st.caption(f"Backend warm-up: {warm_up_seconds:.1f} s (cached after the first load)")


# ---- Showing messages ----
def show_answer(message):
    st.badge(message["mode"], color=MODE_COLORS.get(message["mode"], "gray"))
    st.markdown(message["content"])
    if message["mode"] == "dataset" and message["sources"]:
        with st.expander(f"Sources ({len(message['sources'])})"):
            for s in message["sources"]:
                st.markdown(f"**#{s['id']}** · {s['label']} · re-ranker {s['score']:.3f} · "
                            f"cosine {s['vector_score']:.3f}  \n{s['question']}")
    with st.expander("Debug"):
        st.json(message["debug"])


def show_message(message):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_answer(message)


def answer(question):
    """Send the question plus the earlier conversation to the graph, then show and store both messages."""
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    show_message(user_message)

    with st.spinner("Thinking..."):
        t0 = time.time()
        # run_graph returns the full state; the answer/sources below are built exactly like ask() does
        state = run_graph(question, section=section, history=history, log=log_questions)
        seconds = time.time() - t0

    if state["mode"] == "dataset":
        sources = as_sources(state["sources"])
    elif state["mode"] == "fallback":
        sources = as_sources(state["sources"][:1])
    else:
        sources = []
    debug = {
        "category": state.get("category"),
        "route_rule": state.get("route_rule"),
        "top_score (re-ranker)": round(state["top_score"], 3),
        "top_vector_score (cosine)": round(state["top_vector_score"], 3),
        "standalone_question": state["standalone_question"],
        "search_question": state.get("search_question"),
        "search_used": state.get("search_used"),   # same / standalone / original
        "search_rewrite": state.get("search_rewrite"),   # Wyckoff-terms rewrite (only when the first search was weak)
        "top_score_before_rewrite": (round(state["top_score_before_rewrite"], 3)
                                     if "top_score_before_rewrite" in state else None),
        "not_covered": state.get("not_covered", False),
        "error": state.get("error"),
        "seconds": round(seconds, 2),
    }
    bot_message = {"role": "assistant", "content": state["answer"], "mode": state["mode"],
                   "sources": sources, "debug": debug}
    st.session_state.messages.append(bot_message)
    show_message(bot_message)


# ---- Page ----
st.title("Wyckoff chatbot - test page")
st.caption("Developer test page for the RAG + LangGraph backend. Not the final UI.")

for message in st.session_state.messages:
    show_message(message)

typed = st.chat_input("Ask about the Wyckoff method")
if typed:
    answer(typed)
elif clicked:
    if clicked == "follow-up" and not st.session_state.messages:
        answer(FOLLOW_UP_FIRST)   # give the follow-up something to refer to
    answer(EXAMPLES[clicked])
