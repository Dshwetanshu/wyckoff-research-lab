"""Run 10 varied questions through ask(log=False) and check the return format.
This calls the real models and Groq (needs .env and the index from python -m rag.build_index).

Run from the project folder:  python -m tests.test_ask
"""
import time

from rag import config
from rag.chatbot import ask, run_graph, warm_up
from rag.prompts import NOT_SURE_REPLY

VALID_MODES = {"dataset", "general", "off_topic", "stock", "fallback"}
SOURCE_KEYS = {"id", "question", "label", "score", "vector_score"}

STOP_HISTORY = [
    {"role": "user", "content": "Where should I place a stop on a long Wyckoff trade?"},
    {"role": "assistant", "content": "Place it just below the spring low or the support of the trading range."},
]

# (question, section, history)
QUESTIONS = [
    ("What is a spring in the Wyckoff method?", None, None),
    ("What does a selling climax look like on volume?", None, None),
    ("How do I know if smart money is buying a stock before it goes up?", None, None),
    ("What is the Sharpe ratio?", None, None),
    ("Who won the Super Bowl last year?", None, None),
    ("Can you backtest the Wyckoff method on TSLA for 2023?", None, None),
    ("Where should I put my stop when buying a spring?", "Risk Management", None),
    ("How did Richard Wyckoff start his career?", None, None),
    ("What about for short sellers?", None, STOP_HISTORY),
    ("What is an upthrust after distribution?", None, None),
]


def check_format(result):
    assert isinstance(result, dict) and set(result) == {"answer", "mode", "sources"}, result.keys()
    assert isinstance(result["answer"], str) and result["answer"].strip()
    assert result["mode"] in VALID_MODES
    assert isinstance(result["sources"], list)
    for s in result["sources"]:
        assert set(s) == SOURCE_KEYS and 0 <= s["score"] <= 1
    expected_sources = {"dataset": config.K, "fallback": 1}.get(result["mode"], 0)
    assert len(result["sources"]) == expected_sources, (result["mode"], len(result["sources"]))


def log_size():
    path = config.UNANSWERED_LOG_PATH
    return path.stat().st_size if path.exists() else 0


def follow_up_tests():
    """Condense must rewrite real follow-ups only; a general "I'm not sure" gets the fixed reply."""
    spring_q = "What is a spring in the Wyckoff method?"
    spring = run_graph(spring_q, log=False)
    history = [{"role": "user", "content": spring_q}, {"role": "assistant", "content": spring["answer"]}]

    a_q = "How do I know if smart money is buying a stock?"
    b_q = "How should I place a stop after one?"
    # Not in the data (the Wikipedia pairs now answer "When did Wyckoff get married?", so it can no longer serve here)
    c_q = "What color were Richard Wyckoff's eyes?"
    a = run_graph(a_q, history=history, log=False)
    b = run_graph(b_q, history=history, log=False)
    c = run_graph(c_q, log=False)

    print("\nFollow-up tests (history = the spring question and its answer):")
    for name, s in [("a", a), ("b", b), ("c", c)]:
        print(f"  {name}) {s['question']}\n     standalone: {s['standalone_question']}\n"
              f"     search used: {s['search_used']} | search rewrite: {s.get('search_rewrite')}\n"
              f"     rule {s['route_rule']} | re-ranker {s.get('top_score_before_rewrite', s['top_score']):.3f} -> "
              f"{s['top_score']:.3f} | mode {s['mode']}\n     answer: {s['answer'][:160]}")

    checks = {
        "a) independent question left unchanged": a["standalone_question"].strip() == a_q,
        # its best pair scores below STRONG (about 0.02), so under our cutoffs the correct route is general (rule e)
        "a) mode general": a["mode"] == "general",
        "b) follow-up rewritten to mention the spring": "spring" in b["standalone_question"].lower(),
        "b) mode dataset": b["mode"] == "dataset",
        "c) 'I'm not sure' reply": c["answer"] == NOT_SURE_REPLY and c["mode"] == "general",
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    assert all(checks.values()), [name for name, ok in checks.items() if not ok]


def main():
    size_before = log_size()
    print(f"warm_up(): {warm_up():.2f} s\n")

    results, times = [], []
    for question, section, history in QUESTIONS:
        t0 = time.time()
        result = ask(question, section=section, history=history, log=False)
        times.append(time.time() - t0)
        check_format(result)
        results.append(result)
        extra = (f" [section={section}]" if section else "") + (" [with history]" if history else "")
        print(f"{question}{extra} -> {result['mode']} -> {times[-1]:.2f} s")

    modes = [r["mode"] for r in results]
    assert modes[4] == "off_topic", "Super Bowl question should be off_topic"
    assert modes[5] == "stock", "TSLA backtest should be a stock request"
    assert all(s["label"] == "Risk Management" for s in results[6]["sources"]), "section filter"
    assert log_size() == size_before, "log=False must not write to logs/unanswered.csv"

    print(f"\nfirst ask(): {times[0]:.2f} s | later ask() average: {sum(times[1:]) / len(times[1:]):.2f} s")
    follow_up_tests()
    print("test_ask: all checks passed")


if __name__ == "__main__":
    main()
