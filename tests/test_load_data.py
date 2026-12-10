"""rag.load_data: the workbook plus extra CSVs in data/source/, the answer overrides, and the committed CSV."""
import pandas as pd
import pytest

from rag import config
from rag.load_data import ANSWER_OVERRIDES, apply_answer_overrides, build_qa_csv


def test_committed_csv_matches_a_fresh_build(tmp_path):
    out = tmp_path / "qa.csv"
    build_qa_csv(csv_path=out)
    assert out.read_bytes() == config.QA_CSV_PATH.read_bytes()


def test_extra_csv_rows_follow_the_workbook_and_overrides_apply():
    qa = pd.read_csv(config.QA_CSV_PATH)
    wiki = pd.read_csv(config.SOURCE_DIR / "wikipedia_pairs.csv")
    assert len(qa) == 1693 and qa["id"].tolist() == list(range(1693))
    tail = qa.tail(len(wiki)).reset_index(drop=True)
    assert tail[["question", "answer", "label"]].equals(wiki[["question", "answer", "label"]])
    for question, answer in ANSWER_OVERRIDES.items():
        assert qa.loc[qa["question"] == question, "answer"].tolist() == [answer]


def test_override_for_a_missing_question_fails_loudly():
    df = pd.DataFrame({"question": ["What is a spring?"], "answer": ["A test of support."], "label": ["Timing"]})
    with pytest.raises(ValueError):
        apply_answer_overrides(df, {"Not in the data?": "x"})
