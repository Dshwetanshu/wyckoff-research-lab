# Wyckoff Research Lab

Explore price and volume, follow a long-or-cash strategy, and ask questions grounded in a Wyckoff knowledge base.

## Run

**Windows shared bundle:** unzip the entire folder, install Python 3.12 or 3.13 if needed, then double-click
`setup_windows.cmd` once to install dependencies. After that, double-click `start_windows.cmd` and open
http://127.0.0.1:18780. The bundle contains the existing `.env` API configuration, the search index and saved
example prices and the frozen META forecast weights. The first chat request automatically
downloads the required models (about 1.3 GB), so allow extra time and keep an internet connection available.
Subsequent runs reuse the local model cache. Keep this credential-bearing bundle within the team;
do not publish it or commit `.env`.

For manual Windows setup with uv, use your installed Python version (3.12 or 3.13). For example:

```powershell
uv --cache-dir .uv-cache venv .venv-win --python 3.13
uv --cache-dir .uv-cache pip install --python .venv-win/Scripts/python.exe -r requirements-windows-lock.txt
# Only if index/ is absent or the Q&A data has changed:
.venv-win/Scripts/python.exe -m rag.build_index
.venv-win/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 18780
```

On macOS or Linux:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m rag.build_index
./run_app.sh        # = .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 18780
```

If uv is unavailable, create an environment with `python -m venv`, activate it and use
`python -m pip install -r requirements.txt` (Windows can use `requirements-windows-lock.txt`).
Virtual environments, downloaded models, Git history and runtime logs are excluded from the shared bundle.
The search index is included; rebuild it only if it is missing or the Q&A data has changed. Embedding and
reranking models download automatically when first needed. Chat needs internet access to Groq; uncached
prices also need network access. Run `scripts/prepare_demo.py` with your environment's Python to prefetch
the example stocks if their cache is absent.

Open http://127.0.0.1:18780. With the environment already installed, `./run_app.ps1` also launches the app.
Create `.env` from `.env.example` if it does not already exist and set `GROQ_API_KEY` for chat. Never commit it.
The local model cache is loaded first; missing models download when the index is built. A migrated cache with
text pointers can be restored with `scripts/repair_model_cache.py`. Do not copy virtual environments between systems.

## Deploy on Streamlit Community Cloud

The repository is ready for share.streamlit.io: main file `app.py`, Python 3.12, dependencies from
`requirements.txt` (on Linux, torch comes from the PyTorch CPU index as `2.15.0+cpu`, without CUDA libraries).
Add the Groq key under the app's **Settings > Secrets** as `GROQ_API_KEY = "..."`; it is never stored in the
repository. `data/` and `index/` are included. The embedding and re-ranking models (about 1.2 GB) download
automatically on the first question. Measured peak memory with the models on CPU is about 1.6 GB.
Locally, `./run_app.sh` (macOS/Linux) or `run_app.ps1` / `start_windows.cmd` (Windows) serve the app on
http://127.0.0.1:18780; a plain `streamlit run app.py` uses the default port 8501.

## Workspaces

- **Backtest Lab:** stock, date range and window controls; price/volume chart; signal timeline; position history;
  additive performance and downloadable results. Start with META. The GOOGL course preset restores the original
  dates and 40-session window. Its reference score is 36.74% on the bundled snapshot.
- **Stock Analysis:** daily META close forecasts for 2025, with the actual close, previous-close benchmark,
  dollar RMSE and CSV export. Select **2025 strategy check** for the team's out-of-sample backtest.
  Both views run on the bundled data.
- **Ask Wyckoff:** questions, follow-ups, topic filters and retrieved Q&A evidence. Stock requests link to Backtest Lab.
  Questions can also be spoken: the mic icon inside the chat bar (next to the send arrow) records a question,
  sends it to Groq Whisper (`whisper-large-v3-turbo`, same `GROQ_API_KEY`) and asks the transcript. In the row just
  above the chat bar, **Read answers aloud** speaks each new answer with the browser's built-in speech (nothing extra
  is sent to a server) and **Stop speaking** ends it. Empty, silent or failed recordings show a short warning
  instead of an answer.
- **Method & Evidence:** principles, events, interpretation, parameter choice and references.

The standard view preserves the reference signal and additive-score conventions. Aggregate score is the sum
of signal-day returns minus one; it is not compounded portfolio return. Date inputs are inclusive and the
lookback warms up within the selected interval.

An optional switch at the end of Method & Evidence enables adaptive research for the current session.
It is off by default. Enabling it adds a three-portfolio comparison: standard signals, adaptive campaigns,
and buy-and-hold. All use the same initial capital, next-open execution and costs. The adaptive model uses
trend confirmation, supply tests, frozen support, an ATR trailing threshold and risk-capped position sizes.
Thresholds are evaluated at close, not simulated as intraday stop orders. Turning the switch off removes
comparison results and controls; it does not change the standard model or chat behavior.

Historical examples are selected illustrations and include a counterexample. They do not establish general
outperformance. Changing parameters requires a new run. Data is from Yahoo Finance via yfinance, adjusted
for corporate actions, with timestamped local caching and explicit refresh. No synthetic prices are used.

### Reproducing the META forecast

The forecast uses the Round 24 close-only checkpoint `2024-12-31-base.keras` from run
`bca00942447d4ff885dee8715e608752`. Minimum training loss selected epoch 446. The five weight
arrays and the training price scaler are stored in `data/forecast/meta_close_lstm.npz`. The price
snapshot `data/forecast/meta_close.csv` contains the last 30 closes of 2024 from the Round 10 price
series and the 250 actual 2025 closes from Round 24. For each target date the inference window ends
on the preceding trading day. The actual close on the target date is used to score the forecast.
The frozen LSTM scores $16.4871 RMSE against $15.0778 for the previous close.

`trading/forecast.py` runs inference and evaluates both forecasts on matching dates.
`ui/stock_analysis.py` displays the results. Future predictor changes can be made independently of
the backtest and chat modules.

### Team stock module

Under **Backtest Lab**, select **Fixed baseline / enhanced strategy** to run the fixed baseline or enhanced
strategy from `stock_tab.zip`. Their original signal, execution and scoring functions are in
`stocks/wyckoff.py` and `stocks/metrics.py`. The five adjusted-price snapshots in `data/` cover
META, AAPL, MSFT, NVDA and AMZN from 2020 through 2025.

**Stock Analysis → 2025 strategy check** runs the full history using the team's default settings and
scores the 2025 segment. On META the fixed baseline returned +27.1%, the enhanced strategy returned
−11.4%, and buy & hold returned +13.1%. The enhanced strategy opened three positions in 2025.
Its 2025 return also includes the part of a November 2024 position held through March 4, 2025.

**Stock Analysis → META price forecast** also offers the team's saved 120-close LSTM predictions.
The 250-session RMSE is $15.0176. The training targets end in 2024, but the original training script
fit its MinMax scaler on prices through 2025. The default 30-close model fixed both its weights and its
scaler by the end of 2024. For each model the previous-close benchmark includes the first trading day
of 2025 using the final 2024 close. The archive contains the team's optional retraining script.

## Modules

- `trading/strategy.py`: standard signals and reference statistics.
- `trading/enhanced.py`: adaptive campaign state and parameters.
- `trading/backtest.py`: share/cash execution and portfolio accounting.
- `trading/research.py`: opt-in orchestration.
- `trading/market_data.py`: validation, download and cache provenance.
- `rag/`: retrieval, generation and conversation routing.
- `ui/`: charts, workspaces and methodology content.

## Tests and data maintenance

```powershell
.venv-win/Scripts/python.exe -m pytest -q
.venv-win/Scripts/python.exe scripts/smoke_chat.py
# Live checks (need .env and network): routing/answers, Whisper, and the 18 reworded questions on the new data
.venv-win/Scripts/python.exe -m tests.test_ask
.venv-win/Scripts/python.exe -m tests.test_voice
.venv-win/Scripts/python.exe -m tests.eval_new_data
.venv-win/Scripts/python.exe -m tests.eval_classifier   # finance questions answered, off-topic ones refused
```

`tests/test_voice.py` records test questions with the macOS `say` command; elsewhere that part is skipped.

Automated tests use synthetic fixtures only for controlled assertions; these are never shown as market data.
The chat smoke test needs network access and a configured API key. `scripts/prepare_demo.py` can cache real
default examples for a presentation. The app remains usable for cached analysis when chat is unavailable.

The public chat API is `ask(question, section=None, history=None, log=True)`, returning `answer`, `mode`, and
`sources`. Valid modes are dataset, general, off_topic, stock and fallback. Fallback can have no source if
there is no sufficiently relevant excerpt. History excludes the current question.

To update knowledge, regenerate `data/wyckoff_qa.csv` with stable IDs and the columns `id,question,answer,label`,
rebuild the index with `python -m rag.build_index`, then restart the app. The current CSV (2,669 pairs) comes from
the team's updated workbook `data/source/Wyckoff_Structured_Data_updated.xlsx` (1,648 pairs) followed by any extra
CSV files in `data/source/` with the columns `question,answer,label`, in file-name order (now `wikipedia_pairs.csv`,
45 pairs, then `wyckoff_team_additions_091502.csv`, 976 pairs), via
`python -m rag.load_data` (same cleaning rules as notebook Step 1, applied to all rows together; repeated questions
keep the first label and the longer answer). Three workbook answers about Wyckoff's success and motives are
replaced in that step (`ANSWER_OVERRIDES` in `rag/load_data.py`) so they agree with the Wikipedia pairs.
`data/Wyckoff_Structured_Data.xlsx` is the original workbook and is no longer the source. The index builder reads the CSV,
not the original workbook. Keep evaluation IDs and bibliographic metadata consistent with the updated data.
The application does not alter the source Q&A or retrain models during page refreshes.
