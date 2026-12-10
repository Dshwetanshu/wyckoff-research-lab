"""Data update check (Dec 2026): does the chatbot work with the team's new Q&A data?

1. 3 random pairs per label (seed 42), each asked with a reworded question through ask(log=False):
   mode, top source, and whether the expected pair is top-1 / top-3 among the shown sources.
2. Re-score the 10 general and 10 off_topic questions of data/test_questions.csv (incl. the search rewrite,
   as the graph does): none may reach STRONG, off_topic ones must stay below OFF_TOPIC_MAX.
3. A few fixed questions, including a follow-up.
4. How many expected pairs of the two older test sets still exist (same question text) in the new data.

Run from the project folder:  python -m tests.eval_new_data
"""
import pandas as pd

from rag import config
from rag.chatbot import ask, warm_up
from rag.graph import rewrite_for_search
from rag.retriever import retrieve, vector_retrieve

SEED = 42
# expected pair id -> reworded question (written by hand from the pairs sampled with seed 42)
REWORDED = {
    1630: "What do you gain by looking at a monthly chart?",
    1614: "After support (the ice) gives way in distribution Phase D, what does price usually do?",
    1513: "Why do sideways ranges make so many traders lose interest?",
    142: "What is the name of Wyckoff's autobiography?",
    6: "How old was Wyckoff when he got his first Wall Street job?",
    97: "Is there a certification program for the Wyckoff method today?",
    692: "Why are investors usually most optimistic right at the top of the market?",
    556: "What's going on in traders' heads when a stock is overbought?",
    647: "How does having the right mindset help a Wyckoff trader succeed over the years?",
    453: "According to Wyckoff, when is buying more of a falling stock a mistake?",
    516: "Why did Wyckoff insist on researching a company before putting money in?",
    402: "If a falling stock goes quiet for a while, why shouldn't I relax?",
    1237: "What's the point of marking the top and bottom of a trading range?",
    1106: "What did Wyckoff mean by reading the tape, and why did it matter so much to him?",
    1197: "What did Wyckoff consider the worst mistake a trader can make?",
    1003: "In Phase A, which event shows that the trend has really changed?",
    1066: "How can buying exhaustion come right after a heavy-volume preliminary supply?",
    952: "Why does Villahermosa see the shakeout as the key Wyckoff event?",
}


WORKBOOK_PAIRS = 1648   # ids 0-1647 come from the workbook; extra CSVs in data/source/ are numbered after them


def sampled_pairs(qa):
    """Sample from the workbook pairs only, so added CSV rows don't change which pairs seed 42 picks."""
    qa = qa[qa.id < WORKBOOK_PAIRS]
    return pd.concat([qa[qa.label == label].sample(3, random_state=SEED) for label in sorted(qa.label.unique())])


def label_tests(qa):
    rows = []
    for pair in sampled_pairs(qa).itertuples():
        question = REWORDED[pair.id]
        result = ask(question, log=False)
        shown = [s["id"] for s in result["sources"]]
        rank = next((i + 1 for i, p in enumerate(retrieve(question)) if p["id"] == pair.id), None)
        rows.append({"label": pair.label, "id": pair.id, "question": question, "mode": result["mode"],
                     "top_source": shown[0] if shown else None, "top1": shown[:1] == [pair.id],
                     "top3": pair.id in shown[:3], "search_rank": rank})
        print(f"[{pair.label}] #{pair.id} {question}\n    mode {result['mode']} | top source {rows[-1]['top_source']} "
              f"| top-1 {rows[-1]['top1']} | top-3 {rows[-1]['top3']} | rank in search (top 4): {rank}")
    df = pd.DataFrame(rows)
    print("\nPer label (top-1 / top-3 among the sources ask() returns):")
    for label, g in df.groupby("label"):
        print(f"  {label:<21} top-1 {g.top1.sum()}/3  top-3 {g.top3.sum()}/3  modes {g['mode'].tolist()}")
    print(f"  {'OVERALL':<21} top-1 {df.top1.sum()}/{len(df)} ({100 * df.top1.mean():.0f}%)  "
          f"top-3 {df.top3.sum()}/{len(df)} ({100 * df.top3.mean():.0f}%)  dataset mode {(df['mode'] == 'dataset').sum()}/{len(df)}")


def cutoff_tests():
    tests = pd.read_csv(config.TEST_QUESTIONS_PATH)
    ok = True
    for kind in ["general", "off_topic"]:
        print(f"\n{kind} questions (re-ranker score after the search rewrite, cosine):")
        scores = []
        for q in tests[tests.type == kind].test_question:
            top = retrieve(q)[0]["score"]
            if top < config.STRONG:   # the graph rewrites weak searches and searches again
                rewrite = rewrite_for_search(q)
                if rewrite and rewrite.lower() != q.lower():
                    top = retrieve(q, extra_query=rewrite)[0]["score"]
            cosine = vector_retrieve(q, k=1)[0]["score"]
            scores.append((top, cosine))
            print(f"  re-ranker {top:.3f} | cosine {cosine:.3f} | {q}")
        top_max, cos_max = max(s[0] for s in scores), max(s[1] for s in scores)
        print(f"  max re-ranker {top_max:.3f} (STRONG {config.STRONG}) | max cosine {cos_max:.3f} "
              f"(OFF_TOPIC_MAX {config.OFF_TOPIC_MAX})")
        ok &= top_max < config.STRONG and (kind != "off_topic" or cos_max < config.OFF_TOPIC_MAX)
    print(f"cutoffs still safe: {ok}")


def fixed_questions():
    print()
    for q in ["How do I know if smart money is buying a stock?", "What is the Sharpe ratio?", "Best pizza in Boston?"]:
        r = ask(q, log=False)
        print(f"{q} -> {r['mode']} | top source {r['sources'][0]['id'] if r['sources'] else None}\n    {r['answer'][:160]}")
    first = ask("What is a spring?", log=False)
    history = [{"role": "user", "content": "What is a spring?"}, {"role": "assistant", "content": first["answer"]}]
    follow = ask("How should I place a stop after one?", history=history, log=False)
    for q, r in [("What is a spring?", first), ("How should I place a stop after one? (follow-up)", follow)]:
        print(f"{q} -> {r['mode']} | sources {[s['id'] for s in r['sources']]}\n    {r['answer'][:200]}")


def old_test_sets(qa):
    old_csv = config.DATA_DIR / "wyckoff_qa_old.csv"   # the CSV before the update (not shipped with the app)
    if not old_csv.exists():
        print(f"\n(part 4 skipped: {old_csv.name} is not in data/)")
        return
    old = pd.read_csv(old_csv).set_index("id")
    new_ids = dict(zip(qa.question.str.lower(), qa.id))
    print()
    for path in [config.TEST_QUESTIONS_PATH, config.REALISTIC_TEST_PATH]:
        t = pd.read_csv(path)
        t = t[t.type == "in_dataset"]
        still = [old.loc[i, "question"].lower() in new_ids for i in t.expected_id]
        same_id = sum(new_ids.get(old.loc[i, "question"].lower()) == i for i in t.expected_id)
        print(f"{path.name}: {sum(still)} of {len(t)} expected pairs still in the new data "
              f"({same_id} with the same id)")


def main():
    print(f"warm_up(): {warm_up():.1f} s\n")
    qa = pd.read_csv(config.QA_CSV_PATH)
    label_tests(qa)
    cutoff_tests()
    fixed_questions()
    old_test_sets(qa)


if __name__ == "__main__":
    main()
