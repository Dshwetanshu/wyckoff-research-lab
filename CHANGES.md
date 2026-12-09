# Changes since wyckoff_final_project_share.zip (the version with Stock Analysis)

This update has two parts: the team's new Q&A data (1,648 pairs) and voice on the **Ask Wyckoff** page.
Your `rag/` edits and the Stock Analysis work (`stocks/`, `ui/stock_analysis.py`, `trading/forecast.py`, `ui/backtest.py`, the stock data files) are kept as they are. The zip holds only new or changed files, at the same paths as in your project.

## How to merge

1. **Data and index:** copy these over your old ones. Nobody edits them by hand.
   - `data/wyckoff_qa.csv`
   - `data/source/`
   - `index/bge-small-en-v1.5/`
2. **New files:** copy them in. They don't exist in your copy yet.
3. **Changed code files:** if you edited one of them since you sent the zip, merge by hand. Only the lines listed below changed.
   - `app.py` and `README.md` use Windows line endings (CRLF), like yours.
   - `app.py` and `README.md` are YOUR new versions with my changes merged in: the Stock Analysis import, the 4-page radio, the `render_stock_analysis()` branch and your Method caption are all kept.
   - In `app.py`, most of the diff is re-indentation. `git diff -w` shows the real change, about 30 lines.
4. Run `pip install -r requirements.txt`. That only pins `groq`, which is already in both lock files.
5. Run the tests: `python -m pytest -q`. Expect 51 passed.

## Data update

| File | Change |
|---|---|
| `data/wyckoff_qa.csv` | Rebuilt from the team's updated workbook. 1,648 pairs (was 1,598), with 2 repeated questions merged. Same columns `id,question,answer,label`, and the 6 labels are unchanged. Personal Life, Psychology and Strategy Development are almost the same as before. Adaptability, Risk Management and Timing were largely rewritten, so many ids now point to different questions. |
| `data/source/Wyckoff_Structured_Data_updated.xlsx` | **New.** Unmodified copy of the team's workbook (6 sheets, 1,650 rows), the source of the CSV. |
| `index/bge-small-en-v1.5/` | Rebuilt with `python -m rag.build_index`: 1,648 vectors, dimension 384. |
| `rag/load_data.py` | **New.** `python -m rag.load_data` rebuilds the CSV from the workbook, using the same cleaning rules as notebook Step 1. Rebuild the index after running it. |
| `rag/config.py` | Added `SOURCE_DIR` and `QA_SOURCE_PATH` (the new workbook) after `QA_CSV_PATH`. Added `WHISPER_MODEL` and `WHISPER_PROMPT` at the end. Nothing else changed. |
| `tests/eval_new_data.py` | **New.** `python -m tests.eval_new_data` (live, calls Groq): 18 reworded questions, a re-check of the cutoffs, and a few fixed questions. |

`data/Wyckoff_Structured_Data.xlsx` (the original workbook) is unchanged but is no longer the source. Re-running notebook Step 1 would rebuild the CSV from the **old** workbook.

## Voice on Ask Wyckoff

| File | Change |
|---|---|
| `app.py` | Your new version, changed on the Ask Wyckoff page only (`chat_page`, plus the small `sync_read_aloud` helper). The chat bar uses Streamlit's built-in mic (`st.chat_input(..., accept_audio=True)`): a small mic icon inside the bar, next to the send arrow. There is no separate recorder box. A recording arrives as a 16 kHz WAV and is transcribed, then asked like a typed question, including history, scope and the stock link. Its message is captioned "🎤 Transcribed from your recording". An empty, silent or failed recording shows a short `st.warning`. Just above the chat bar, pinned with `st.bottom`, is one small row: the **Read answers aloud** toggle and a borderless **Stop speaking** button. The toggle keeps its value across pages, using the same pattern as the extension toggle. Messages are drawn inside a `chat_area` container. Backtest Lab, Stock Analysis and Method & Evidence are unchanged. |
| `ui/speech.py` | **New.** Read-aloud through the browser's Web Speech API, run in a 1-pixel `st.iframe`. The answer is passed only as a JSON string with every `<` escaped, so it can never become HTML or script. |
| `rag/voice.py` | **New.** `transcribe()` sends the recording to Groq Whisper (`whisper-large-v3-turbo`, same `GROQ_API_KEY`) with a prompt of Wyckoff terms. Empty, too-short and silent recordings are rejected before any API call. `speakable_text()` removes markdown and the general-answer prefix. |
| `requirements.txt` | Pinned `groq==1.7.0`. It was already installed as a `langchain-groq` dependency, so there are no new packages. |
| `tests/test_voice_ui.py` | **New** (pytest, offline: Whisper and `ask` are faked; AppTest cannot record, so a recording is simulated through `st.chat_input`). Checks that the mic is in the chat bar and the old recorder box is gone, that a recording is answered once and captioned, that a silent recording warns, that read-aloud is escaped and has no prefix, that Stop sends `cancel()`, and that the toggle survives a page change. |
| `tests/test_voice.py` | **New.** `python -m tests.test_voice` (live): real Whisper on recordings made with macOS `say`, plus the error cases. The `say` part is skipped on Windows and Linux. |
| `README.md` | Your new version, with three additions. Ask Wyckoff bullet: voice and read-aloud. Knowledge-update paragraph: the new workbook and `rag.load_data`. Tests section: the live checks. |

## Test results (macOS, Python 3.12, your pinned requirements)

- `pytest -q`: 51 passed. That is your 47, including the 4 in `tests/test_stock_analysis.py`, plus 4 new.
- Passed: `tests.test_routing`, `tests.test_voice` and `tests.test_offline` (0 Hugging Face lookups).
- `tests.test_ask` passes everything except check (a). "How do I know if smart money is buying a stock?" now gets a **dataset** answer instead of a general one. The reason is a new Risk Management pair (#289) that contains the words "smart money" (re-ranker score 0.204). It is a word match, not a real answer. The test was left unchanged.
- 18 reworded questions: top-1 10/18, top-3 15/18, dataset mode 16/18. The cutoffs are still safe: general questions score at most 0.052 against STRONG 0.10, and off-topic ones at most 0.557 against OFF_TOPIC_MAX 0.56.
- Live app in Chrome:
  - All four pages load without errors: Backtest Lab, Stock Analysis (META forecast and 2025 strategy check), Ask Wyckoff, and Method & Evidence.
  - A backtest runs (META: 4 metrics, 2 charts).
  - The mic icon sits inside the chat bar, 8 px left of the send arrow, and the speech row sits 16 px above the bar.
  - A typed question and a voice question recorded with the chat-bar mic are both answered from the dataset and read aloud, and Stop works.
