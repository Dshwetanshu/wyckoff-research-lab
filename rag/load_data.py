"""Build data/wyckoff_qa.csv from a Q&A workbook (columns Questions / Answers / Label on every sheet),
followed by any extra CSV files in data/source/ (columns question / answer / label), in file-name order.

Same cleaning rules as Step 1 in wyckoff_rag.ipynb, applied to all rows together: trim and collapse spaces,
skip rows with no question or no answer, merge repeated questions (compared lowercase) keeping the FIRST label
and the LONGER answer, then number the pairs 0, 1, 2, ...  Finally a few answers are replaced (ANSWER_OVERRIDES)
so they agree with the Wikipedia pairs. The source files themselves are only read, never changed.

Run from the project folder (then rebuild the index: python -m rag.build_index):
    python -m rag.load_data
"""
import pandas as pd

from rag import config

# Workbook answers that contradict the Wikipedia pairs (data/source/wikipedia_pairs.csv). The question and label
# stay as they are; only the answer is replaced. Applied on every rebuild, so the workbook itself stays unchanged.
ANSWER_OVERRIDES = {
    "Was Wyckoff successful with his own methods?":
        "It's disputed. Supporters describe him as a successful trader, but contemporaries such as William Feather "
        "said his biggest profits came from publishing, and tax records show he lost money in the markets from "
        "1921 to 1923.",
    "How did Wyckoff's personal values influence his work?":
        "Supporters say concern about the public's heavy losses led him to focus on educating others, while critics "
        "at the time accused him of manipulating stocks he promoted to readers, so his motives remain debated.",
    "What role did generosity play in Wyckoff's life?":
        "Supporters say he devoted himself to teaching the public, but contemporaries such as Louis Guenther accused "
        "him of profiting from readers through stock promotion, so his reputation for generosity is contested.",
}


def clean_text(value):
    """Turn a cell into tidy text: strip the ends and collapse repeated spaces. Empty/NaN -> ""."""
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def load_excel(excel_path):
    """Read every sheet and stack them into one table (question, answer, label, sheet)."""
    sheets = pd.read_excel(excel_path, sheet_name=None)  # dict: sheet name -> DataFrame
    frames = []
    for sheet_name, df in sheets.items():
        df = df[["Questions", "Answers", "Label"]].rename(
            columns={"Questions": "question", "Answers": "answer", "Label": "label"}
        )
        df = df.map(clean_text)       # tidy every cell
        df["sheet"] = sheet_name      # remember the sheet (only used for reporting)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_extra_csvs(source_dir):
    """Read every CSV in the source folder (columns question, answer, label), in file-name order.
    The file name goes in the "sheet" column, like a sheet name for the workbook rows."""
    frames = []
    for csv_path in sorted(source_dir.glob("*.csv")):
        df = pd.read_csv(csv_path, dtype=str)[["question", "answer", "label"]]
        df = df.map(clean_text)
        df["sheet"] = csv_path.name
        frames.append(df)
    return frames


def remove_empty_rows(df):
    """Skip rows that have no question or no answer: they are useless for retrieval."""
    keep = (df["question"] != "") & (df["answer"] != "")
    return df[keep].reset_index(drop=True)


def remove_duplicates(df):
    """Merge repeated questions (compared lowercase) into one row.
    The row keeps the position and label of the FIRST occurrence, but takes the LONGEST answer.
    Returns (kept rows, list of choices made for the report)."""
    df = df.copy()
    key = df["question"].str.lower()
    is_dup = key.duplicated(keep="first")
    choices = []
    for k in key[is_dup].unique():
        group = df[key == k]                          # all copies of this question
        first = group.index[0]                        # the row we keep
        best = group["answer"].str.len().idxmax()     # copy with the longest answer
        choices.append({"question": df.loc[first, "question"], "label_from": df.loc[first, "sheet"],
                        "answer_from": df.loc[best, "sheet"],
                        "answer_lengths": dict(zip(group["sheet"], group["answer"].str.len()))})
        df.loc[first, "answer"] = df.loc[best, "answer"]
    return df[~is_dup].reset_index(drop=True), choices


def apply_answer_overrides(df, overrides=ANSWER_OVERRIDES):
    """Replace the answers of the questions in overrides (matched lowercase). Every question must be present."""
    df = df.copy()
    key = df["question"].str.lower()
    for question, answer in overrides.items():
        match = key == question.lower()
        if match.sum() != 1:
            raise ValueError(f"Answer override: expected 1 row for {question!r}, found {match.sum()}")
        df.loc[match, "answer"] = clean_text(answer)
    return df


def add_ids(df):
    """Number the rows 0, 1, 2, ... and keep only the final columns."""
    df = df.copy()
    df.insert(0, "id", range(len(df)))
    return df[["id", "question", "answer", "label"]]


def build_qa_csv(excel_path=config.QA_SOURCE_PATH, csv_path=config.QA_CSV_PATH, source_dir=config.SOURCE_DIR):
    raw = pd.concat([load_excel(excel_path), *load_extra_csvs(source_dir)], ignore_index=True)
    non_empty = remove_empty_rows(raw)
    deduped, choices = remove_duplicates(non_empty)
    qa = add_ids(apply_answer_overrides(deduped))
    qa.to_csv(csv_path, index=False)
    return raw, non_empty, qa, choices


if __name__ == "__main__":
    raw, non_empty, qa, choices = build_qa_csv()
    print("Rows per sheet / file:", raw["sheet"].value_counts(sort=False).to_dict())
    print("Blank cells:", (raw[["question", "answer", "label"]] == "").sum().to_dict())
    print(f"Empty rows skipped: {len(raw) - len(non_empty)} | duplicates merged: {len(non_empty) - len(qa)}")
    for c in choices:
        print(f"  - {c['question']!r}: label from {c['label_from']}, answer from {c['answer_from']} "
              f"(lengths {c['answer_lengths']})")
    print(f"Answers replaced: {len(ANSWER_OVERRIDES)}")
    print("Pairs per label:", qa["label"].value_counts().sort_index().to_dict())
    print(f"Saved {len(qa)} pairs -> {config.QA_CSV_PATH.relative_to(config.PROJECT_ROOT)}")
