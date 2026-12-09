"""Check the developer test page with Streamlit's AppTest (no browser needed).

Run from the project folder:  python -m tests.test_ui
"""
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "test_ui.py")


def main():
    t0 = time.time()
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    print(f"App loaded in {time.time() - t0:.1f} s | title: {at.title[0].value!r}")
    print("Sidebar section options:", at.sidebar.selectbox[0].options)
    print("Sidebar buttons:", [b.label for b in at.sidebar.button])
    print("Log questions checkbox default:", at.sidebar.checkbox[0].value)

    question = "What is a spring in the Wyckoff method?"
    t0 = time.time()
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    messages = at.session_state["messages"]
    assert len(messages) == 2 and messages[0]["content"] == question
    reply = messages[1]
    assert reply["content"].strip() and reply["mode"] in {"dataset", "general", "off_topic", "stock", "fallback"}
    assert any(reply["content"][:40] in m.value for m in at.markdown), "answer should be shown with st.markdown"
    print(f"\nQ: {question} ({time.time() - t0:.1f} s)")
    print(f"mode: {reply['mode']} | sources: {[s['id'] for s in reply['sources']]}")
    print(f"debug: {reply['debug']}")
    print(f"answer: {reply['content']}")
    print(f"expanders on page: {[e.label for e in at.expander]}")

    # A question with no strong match: the Debug panel must show the Wyckoff-terms search rewrite
    weak = "How do I know if smart money is buying a stock?"
    at.chat_input[0].set_value(weak).run()
    assert not at.exception, at.exception
    debug = at.session_state["messages"][-1]["debug"]
    print(f"\nQ: {weak}\nsearch_rewrite: {debug['search_rewrite']!r} | re-ranker "
          f"{debug['top_score_before_rewrite']} -> {debug['top_score (re-ranker)']} | rule {debug['route_rule']}")
    assert debug["search_rewrite"], "the rewrite should be shown in the debug details"
    print("\ntest_ui: all checks passed")


if __name__ == "__main__":
    main()
