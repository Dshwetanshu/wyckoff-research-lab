"""Build the final search index (bge-small, Question+Answer text) from data/wyckoff_qa.csv.

index/ is not in git, so run this once after cloning:
    python -m rag.build_index
"""
import time

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from rag import config
from rag.retriever import get_embeddings, index_dir


def make_documents(qa):
    """One Document per Q&A pair. The text is what gets embedded; metadata travels along for citing sources."""
    return [
        Document(
            page_content=f"Question: {row.question}\nAnswer: {row.answer}",
            metadata={"id": int(row.id), "question": row.question, "answer": row.answer, "label": row.label},
        )
        for row in qa.itertuples()
    ]


def build_index(model_name=config.EMBEDDING_MODEL):
    """Embed every pair, build a cosine (inner-product) FAISS index and save it in index/<model>/."""
    docs = make_documents(pd.read_csv(config.QA_CSV_PATH))
    store = FAISS.from_documents(docs, get_embeddings(model_name), distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
    folder = index_dir(model_name)
    store.save_local(str(folder))
    return store, folder


if __name__ == "__main__":
    t0 = time.time()
    store, folder = build_index()
    print(f"Built {store.index.ntotal} vectors (dimension {store.index.d}) in {time.time() - t0:.1f} s "
          f"-> {folder.relative_to(config.PROJECT_ROOT)}/")
