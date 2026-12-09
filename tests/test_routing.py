"""Check every route rule (a-e and fallback) with made-up states. No models are loaded and no LLM is called.

Run from the project folder:  python -m tests.test_routing
"""
from rag import config
from rag.graph import ROUTE_TO_NODE, choose_route, is_just_not_sure, needs_search_rewrite

S, O = config.STRONG, config.OFF_TOPIC_MAX


def make_state(category="wyckoff_trading", top_score=0.5, top_vector_score=0.7, error=None):
    state = {"category": category, "top_score": top_score, "top_vector_score": top_vector_score}
    if error:
        state["error"] = error
    return state


# (description, made-up state, expected rule)
CASES = [
    ("a: stock request",                                   make_state("stock_request", 0.0, 0.40), "a"),
    ("a: stock request wins even with a strong match",      make_state("stock_request", 0.99, 0.90), "a"),
    ("b: strong re-ranker score",                           make_state("wyckoff_trading", 0.95, 0.80), "b"),
    ("b: score exactly at STRONG counts as strong",         make_state("wyckoff_trading", S, 0.80), "b"),
    ("b: checked before c (classified off_topic, strong)",  make_state("off_topic", 0.90, 0.80), "b"),
    ("c: classified off_topic, weak match",                 make_state("off_topic", 0.01, 0.70), "c"),
    ("d: classifier said trading but cosine below cutoff",  make_state("wyckoff_trading", 0.01, O - 0.01), "d"),
    ("e: trading question without a strong match",          make_state("wyckoff_trading", S - 0.01, 0.70), "e"),
    ("e: cosine exactly at OFF_TOPIC_MAX is not off-topic", make_state("wyckoff_trading", 0.01, O), "e"),
    ("fallback: a model call failed",                       make_state("stock_request", 0.99, 0.90, error="classify: NotFoundError"), "fallback"),
]

EXPECTED_NODE = {"a": "stock", "b": "answer_dataset", "c": "off_topic", "d": "off_topic",
                 "e": "answer_general", "fallback": "fallback"}


def test_route_rules():
    for description, state, expected in CASES:
        assert choose_route(state) == expected, description


def test_rules_lead_to_the_right_nodes():
    assert ROUTE_TO_NODE == EXPECTED_NODE


def test_custom_cutoffs():
    # build_graph(strong=...) passes its own cutoffs to choose_route
    state = make_state("wyckoff_trading", 0.15, 0.70)
    assert choose_route(state, strong=0.20) == "e"
    assert choose_route(state, strong=0.10) == "b"


def test_not_sure_detection():
    assert is_just_not_sure("I'm not sure.")
    assert is_just_not_sure("I\u2019m not sure when that happened.")
    assert not is_just_not_sure("I'm not sure this applies everywhere, but in general a spring shows that supply "
                                "has been absorbed and demand is taking control of the range.")
    assert not is_just_not_sure("The Sharpe ratio measures risk-adjusted return.")


def test_search_rewrite_trigger():
    # the rewrite runs only for weak searches, never for stock requests or after a model error, and can be switched off
    assert needs_search_rewrite(make_state("wyckoff_trading", S - 0.01), enabled=True)
    assert needs_search_rewrite(make_state("off_topic", 0.0), enabled=True)
    assert not needs_search_rewrite(make_state("wyckoff_trading", S), enabled=True)
    assert not needs_search_rewrite(make_state("stock_request", 0.0), enabled=True)
    assert not needs_search_rewrite(make_state("wyckoff_trading", 0.0, error="classify: X"), enabled=True)
    assert not needs_search_rewrite(make_state("wyckoff_trading", 0.0), enabled=False)


if __name__ == "__main__":
    print(f"STRONG = {S}, OFF_TOPIC_MAX = {O}")
    for description, state, expected in CASES:
        got = choose_route(state)
        print(f"{'PASS' if got == expected else 'FAIL'}  rule {got:<8} -> {ROUTE_TO_NODE[got]:<15} {description}")
    test_route_rules()
    test_rules_lead_to_the_right_nodes()
    test_custom_cutoffs()
    test_not_sure_detection()
    test_search_rewrite_trigger()
    print("test_routing: all checks passed")
