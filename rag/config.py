"""Project settings in one place. The notebook (and later the rag/*.py files) import these."""
from pathlib import Path

# Project root = the folder that contains rag/ (works no matter where Python is started).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---- Files and folders ----
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / "index"            # FAISS indexes are saved here
LOGS_DIR = PROJECT_ROOT / "logs"
MODEL_CACHE_DIR = PROJECT_ROOT / "models"     # downloaded models stay inside the project (gitignored)
ENV_PATH = PROJECT_ROOT / ".env"              # holds GROQ_API_KEY; never printed, never committed

EXCEL_PATH = DATA_DIR / "Wyckoff_Structured_Data.xlsx"   # our Q&A dataset (read-only: never modify)
QA_CSV_PATH = DATA_DIR / "wyckoff_qa.csv"                 # cleaned table from Step 1: id, question, answer, label

# Data update (Dec 2026): the team's new Q&A workbook replaces the Excel above as the source of wyckoff_qa.csv.
# Extra CSV files in SOURCE_DIR (question, answer, label), such as wikipedia_pairs.csv, are added after it.
# Rebuild with: python -m rag.load_data, then python -m rag.build_index
SOURCE_DIR = DATA_DIR / "source"                                        # unmodified copies of the team's files
QA_SOURCE_PATH = SOURCE_DIR / "Wyckoff_Structured_Data_updated.xlsx"    # 6 sheets: Questions / Answers / Label

# ---- Final retrieval settings (chosen in Steps 4 and 4b) ----
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"    # first-stage search over Question+Answer text
RERANKER_MODEL = "BAAI/bge-reranker-base"     # cross-encoder that re-scores the first-stage results
RERANK_CANDIDATES = 20                        # how many search results the re-ranker re-scores
K = 4                                         # how many Q&A pairs we keep and give to the answer model

# Two cutoffs, each on a DIFFERENT score:
STRONG = 0.10         # re-ranker score, 0-1 after sigmoid: "does a pair actually answer the question?"
                      # (lowered from 0.20 in Step 7a: dataset answers are safer than general ones,
                      #  and the NOT_COVERED reply catches pairs that do not fit)
OFF_TOPIC_MAX = 0.56  # first-stage bge-small cosine score: "is this about trading at all?"

# Search rewrite (Step 7c): if the best re-ranker score is below STRONG, the helper model rewrites the question
# in Wyckoff terms ("smart money" -> "large operators") and we search again with both texts.
# The re-ranker still scores against the user's question. Set to False to switch it off.
SEARCH_REWRITE = True

# ---- Answer model (Groq via langchain-groq; the API key comes from .env) ----
LLM_MODEL = "openai/gpt-oss-120b"          # writes the DATASET and GENERAL answers
HELPER_LLM_MODEL = "openai/gpt-oss-20b"    # small jobs: rewriting follow-ups and classifying questions.
                                           # Groq's rate limits are per model, so this spreads the load.
TEMPERATURE = 0
MAX_RETRIES = 4                            # Groq client retries (with waits) after errors such as rate limits

# ---- Step 2: indexes built for comparison ----
EMBEDDING_MODELS = [
    "sentence-transformers/paraphrase-MiniLM-L6-v2",  # professor's suggestion
    "BAAI/bge-small-en-v1.5",
]

# Text added in front of the user's QUESTION (not the stored documents), as each model card recommends.
# bge-v1.5 model card: use this instruction for short-query -> passage retrieval. MiniLM needs none.
QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}

# ---- Step 4 / 4b: evaluation ----
TEST_QUESTIONS_PATH = DATA_DIR / "test_questions.csv"             # hard set: 40 in_dataset + 10 general + 10 off_topic
REALISTIC_TEST_PATH = DATA_DIR / "test_questions_realistic.csv"   # 40 in_dataset rows using Wyckoff terms
BGE_BASE_MODEL = "BAAI/bge-base-en-v1.5"                          # larger embedding model that was compared
RERANKER_MODELS = ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"]  # re-rankers that were compared

# ---- Step 6: chat graph ----
HISTORY_TURNS = 3                                   # earlier turns (question + answer) used to rewrite follow-ups
UNANSWERED_LOG_PATH = LOGS_DIR / "unanswered.csv"   # every general / off_topic question is logged here
GRAPH_DOC_PATH = PROJECT_ROOT / "docs" / "graph.md" # Mermaid diagram of the graph

# ---- Voice on the Ask Wyckoff page (Groq Whisper, same GROQ_API_KEY) ----
WHISPER_MODEL = "whisper-large-v3-turbo"
# Whisper reads this as earlier text, which makes it spell these terms correctly
WHISPER_PROMPT = "Wyckoff, spring, upthrust, UTAD, accumulation, distribution, Composite Man, selling climax."
