"""Step 7c: does the search rewrite help? Compares retrieval before vs after on both test sets.

For every test question: search as before; if the best re-ranker score is below STRONG, rewrite the question
in Wyckoff terms (helper model) and search again with both texts (exactly what the graph does).
Reports top-1 / top-3 before vs after, the general and off_topic score ranges, and the time added.
Per-question results go to logs/eval_search_rewrite.csv.

Run from the project folder:  python -m tests.eval_search_rewrite
"""
import time

import pandas as pd

from rag import config
from rag.chatbot import warm_up
from rag.graph import rewrite_for_search
from rag.retriever import retrieve

PAUSE = 1.5   # seconds between helper-model calls (not timed), to stay under Groq's per-minute limits


def evaluate_question(question):
    t0 = time.time()
    before = retrieve(question)
    row = {"search_s": time.time() - t0, "rewrite": "", "llm_s": 0.0, "extra_search_s": 0.0}
    after = before
    if before[0]["score"] < config.STRONG:
        time.sleep(PAUSE)
        t0 = time.time()
        rewrite = rewrite_for_search(question)
        row["llm_s"] = time.time() - t0
        row["rewrite"] = rewrite
        if rewrite and rewrite.lower() != question.strip().lower():
            t0 = time.time()
            after = retrieve(question, extra_query=rewrite)
            row["extra_search_s"] = time.time() - t0
    row.update(top_before=before[0]["score"], top_after=after[0]["score"],
               ids_before=[p["id"] for p in before], ids_after=[p["id"] for p in after])
    return row


def main():
    print(f"warm_up(): {warm_up():.1f} s | STRONG = {config.STRONG}\n")
    hard = pd.read_csv(config.TEST_QUESTIONS_PATH).assign(test_set="hard")
    realistic = pd.read_csv(config.REALISTIC_TEST_PATH).assign(test_set="realistic")
    tests = pd.concat([hard, realistic], ignore_index=True)

    rows = []
    for t in tests.itertuples():
        r = evaluate_question(t.test_question)
        r.update(test_set=t.test_set, type=t.type, question=t.test_question, expected_id=t.expected_id)
        rows.append(r)
        print(f"[{t.test_set}/{t.type}] {r['top_before']:.3f} -> {r['top_after']:.3f}  {t.test_question[:70]}"
              + (f"\n      rewrite: {r['rewrite']}" if r["rewrite"] else ""))
    df = pd.DataFrame(rows)
    df["rewritten"] = df["rewrite"] != ""
    for when in ["before", "after"]:
        df[f"top1_{when}"] = [int(e) == ids[0] if t == "in_dataset" else None
                              for e, ids, t in zip(df.expected_id, df[f"ids_{when}"], df.type)]
        df[f"top3_{when}"] = [int(e) in ids[:3] if t == "in_dataset" else None
                              for e, ids, t in zip(df.expected_id, df[f"ids_{when}"], df.type)]
    config.LOGS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.LOGS_DIR / "eval_search_rewrite.csv", index=False)

    print("\n=== Retrieval accuracy (in_dataset questions) ===")
    accuracy_improved, accuracy_dropped = False, False
    for name in ["hard", "realistic"]:
        d = df[(df.test_set == name) & (df.type == "in_dataset")]
        b1, a1, b3, a3 = (100 * d[c].astype(bool).mean() for c in ["top1_before", "top1_after", "top3_before", "top3_after"])
        print(f"{name:<9} n={len(d)}  rewritten={d.rewritten.sum():>2}  top-1 {b1:.1f}% -> {a1:.1f}%   "
              f"top-3 {b3:.1f}% -> {a3:.1f}%")
        accuracy_improved |= a1 > b1 or a3 > b3
        accuracy_dropped |= a1 < b1 or a3 < b3
        for c in ["top1", "top3"]:
            gained = d[~d[f"{c}_before"].astype(bool) & d[f"{c}_after"].astype(bool)]
            lost = d[d[f"{c}_before"].astype(bool) & ~d[f"{c}_after"].astype(bool)]
            for label, part in [("gained", gained), ("lost", lost)]:
                for q in part.itertuples():
                    print(f"    {c} {label}: {q.question[:80]}")

    print("\n=== Best re-ranker score of general / off_topic questions (hard set) ===")
    safe = True
    for kind in ["general", "off_topic"]:
        d = df[df.type == kind]
        print(f"{kind:<10} n={len(d)}  before {d.top_before.min():.3f}-{d.top_before.max():.3f}   "
              f"after {d.top_after.min():.3f}-{d.top_after.max():.3f}   at/above STRONG after: "
              f"{(d.top_after >= config.STRONG).sum()}")
        safe &= bool((d.top_after < config.STRONG).all())
    in_ds = df[df.type == "in_dataset"]
    print(f"in_dataset at/above STRONG: before {(in_ds.top_before >= config.STRONG).sum()} -> "
          f"after {(in_ds.top_after >= config.STRONG).sum()} of {len(in_ds)}")

    print("\n=== Time added by the rewrite ===")
    rw = df[df.rewritten]
    added = rw.llm_s + rw.extra_search_s
    print(f"rewrite ran for {len(rw)} of {len(df)} questions")
    print(f"when it runs: {added.mean():.2f} s on average (helper model {rw.llm_s.mean():.2f} s + extra search "
          f"{rw.extra_search_s.mean():.2f} s), slowest {added.max():.2f} s")
    print(f"averaged over all questions: {added.sum() / len(df):.2f} s")

    keep = accuracy_improved and not accuracy_dropped and safe
    print(f"\nVerdict: accuracy improved={accuracy_improved}, dropped anywhere={accuracy_dropped}, "
          f"general/off_topic all below STRONG={safe} -> {'KEEP' if keep else 'SWITCH OFF'}")


if __name__ == "__main__":
    main()
