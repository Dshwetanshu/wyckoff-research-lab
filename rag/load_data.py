"""Build data/wyckoff_qa.csv from a Q&A workbook (columns Questions / Answers / Label on every sheet).

Same cleaning rules as Step 1 in wyckoff_rag.ipynb: trim and collapse spaces, skip rows with no question or
no answer, merge repeated questions (compared lowercase) keeping the FIRST label and the LONGER answer,
then number the pairs 0, 1, 2, ...  The workbook itself is only read, never changed.

Run from the project folder (then rebuild the index: python -m rag.build_index):
    python -m rag.load_data
"""
import pandas as pd

from rag import config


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


def add_ids(df):
    """Number the rows 0, 1, 2, ... and keep only the final columns."""
    df = df.copy()
    df.insert(0, "id", range(len(df)))
    return df[["id", "question", "answer", "label"]]


def build_qa_csv(excel_path=config.QA_SOURCE_PATH, csv_path=config.QA_CSV_PATH):
    raw = load_excel(excel_path)
    non_empty = remove_empty_rows(raw)
    deduped, choices = remove_duplicates(non_empty)
    qa = add_ids(deduped)
    qa.to_csv(csv_path, index=False)
    return raw, non_empty, qa, choices


if __name__ == "__main__":
    raw, non_empty, qa, choices = build_qa_csv()
    print("Rows per sheet:", raw["sheet"].value_counts(sort=False).to_dict())
    print("Blank cells:", (raw[["question", "answer", "label"]] == "").sum().to_dict())
    print(f"Empty rows skipped: {len(raw) - len(non_empty)} | duplicates merged: {len(non_empty) - len(qa)}")
    for c in choices:
        print(f"  - {c['question']!r}: label from {c['label_from']}, answer from {c['answer_from']} "
              f"(lengths {c['answer_lengths']})")
    print("Pairs per label:", qa["label"].value_counts().sort_index().to_dict())
    print(f"Saved {len(qa)} pairs -> {config.QA_CSV_PATH.relative_to(config.PROJECT_ROOT)}")
