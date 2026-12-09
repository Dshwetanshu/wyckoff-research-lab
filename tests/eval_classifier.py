"""Classifier check (live, calls Groq): general finance questions must get an answer, not the off-topic reply,
and clearly unrelated questions must stay off_topic.

1. The Sharpe ratio, yield curve and MACD questions, 5 times each through ask(log=False): mode must be "general"
   (or "dataset" if the knowledge base happens to cover it) - never "off_topic".
2. The 10 off_topic questions of data/test_questions.csv once each: mode must be "off_topic".

Run from the project folder:  python -m tests.eval_classifier
"""
import pandas as pd

from rag import config
from rag.chatbot import ask, run_graph, warm_up

FINANCE_QUESTIONS = [
    "What is the Sharpe ratio?",
    "What does an inverted yield curve signal about a recession?",
    "How do traders use the MACD histogram to spot momentum shifts?",
]
REPEATS = 5


def main():
    print(f"warm_up(): {warm_up():.1f} s\n")
    ok = True
    print(f"Finance questions, {REPEATS} runs each (must not be off_topic):")
    for q in FINANCE_QUESTIONS:
        runs = [run_graph(q, log=False) for _ in range(REPEATS)]
        modes = [r["mode"] for r in runs]
        good = sum(m != "off_topic" for m in modes)
        ok &= good == REPEATS
        print(f"  {good}/{REPEATS} answered | modes {modes} | classifier {[r.get('category') for r in runs]}\n    {q}")

    tests = pd.read_csv(config.TEST_QUESTIONS_PATH)
    off_topic = tests[tests.type == "off_topic"].test_question.tolist()
    print(f"\nOff-topic questions, once each (must stay off_topic):")
    stayed = 0
    for q in off_topic:
        mode = ask(q, log=False)["mode"]
        stayed += mode == "off_topic"
        print(f"  {'PASS' if mode == 'off_topic' else 'FAIL'}  {mode:9s} {q}")
    ok &= stayed == len(off_topic)
    print(f"\n{stayed}/{len(off_topic)} off-topic questions stayed off_topic")
    print("eval_classifier:", "all checks passed" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
