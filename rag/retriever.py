"""Search the Q&A dataset.

Two stages:
1. vector_retrieve(): bge-small embeddings + FAISS (cosine similarity) find the closest pairs.
2. retrieve(): the bge-reranker reads the question together with each of the top 20 pairs,
   re-scores them (0-1) and keeps the best K.
Models and indexes are loaded once and then reused (cached).
Models are read from models/ without contacting Hugging Face; they are downloaded only if they are not there yet.
"""
import logging
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from rag import config

logger = logging.getLogger(__name__)


def short_name(model_name):
    """'BAAI/bge-small-en-v1.5' -> 'bge-small-en-v1.5' (used as the index folder name)."""
    return model_name.split("/")[-1]


def index_dir(model_name):
    return config.INDEX_DIR / short_name(model_name)


def load_model(load, model_name):
    """Offline first: load(model_name, local_files_only=True) reads the model from models/ and never contacts
    Hugging Face (so a slow or missing internet connection cannot stall startup). If the model is not
    downloaded yet (new laptop, first build_index), load it normally, which downloads it into models/."""
    try:
        return load(model_name, local_files_only=True)
    except Exception as e:
        logger.warning("%s is not in %s yet (%s); downloading it from Hugging Face",
                       model_name, config.MODEL_CACHE_DIR.name, type(e).__name__)
        return load(model_name, local_files_only=False)


def get_embeddings(model_name):
    """Load an embedding model. normalize_embeddings=True gives vectors of length 1, so inner product =
    cosine similarity. Questions get the model's query instruction if its model card recommends one."""
    encode_kwargs = {"normalize_embeddings": True}
    # query_encode_kwargs REPLACES encode_kwargs for questions, so it must repeat normalize_embeddings
    query_kwargs = dict(encode_kwargs)
    if model_name in config.QUERY_INSTRUCTIONS:
        query_kwargs["prompt"] = config.QUERY_INSTRUCTIONS[model_name]
    return load_model(lambda name, local_files_only: HuggingFaceEmbeddings(
        model_name=name,
        cache_folder=str(config.MODEL_CACHE_DIR),
        model_kwargs={"local_files_only": local_files_only},
        encode_kwargs=encode_kwargs,
        query_encode_kwargs=query_kwargs,
    ), model_name)


def load_index(model_name):
    """Load a saved FAISS index. The distance setting is NOT stored in the saved files, so we pass
    MAX_INNER_PRODUCT again (otherwise LangChain treats scores as distances, lower = better).
    allow_dangerous_deserialization=True is needed to read the saved docstore; safe because we build it ourselves."""
    folder = index_dir(model_name)
    if not (folder / "index.faiss").exists():
        raise FileNotFoundError(f"No search index in {folder}. Build it first: python -m rag.build_index")
    return FAISS.load_local(
        str(folder),
        get_embeddings(model_name),
        allow_dangerous_deserialization=True,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


@lru_cache(maxsize=None)
def get_index(model_name):
    """Load an index the first time it is asked for; later calls reuse it."""
    return load_index(model_name)


@lru_cache(maxsize=None)
def valid_sections():
    """The labels that can be passed as section (read from our cleaned dataset)."""
    return tuple(sorted(pd.read_csv(config.QA_CSV_PATH)["label"].unique()))


def vector_retrieve(question, k=config.K, section=None, model=config.EMBEDDING_MODEL):
    """First stage: the k pairs with the highest cosine similarity, best first:
    [{"id", "question", "answer", "label", "score"}, ...]"""
    store = get_index(model)
    if section is None:
        hits = store.similarity_search_with_score(question, k=k)
    else:
        if section not in valid_sections():
            raise ValueError(f"Unknown section {section!r}. Valid sections: {list(valid_sections())}")
        # LangChain filters AFTER fetching fetch_k candidates; fetching the whole index (fast for 1,598 pairs)
        # guarantees k results from the section.
        hits = store.similarity_search_with_score(question, k=k, filter={"label": section}, fetch_k=store.index.ntotal)
    results = [{**doc.metadata, "score": float(score)} for doc, score in hits]
    return sorted(results, key=lambda r: r["score"], reverse=True)


@lru_cache(maxsize=None)
def get_reranker():
    """Load the re-ranker (cross-encoder) once; later calls reuse it."""
    return load_model(lambda name, local_files_only: CrossEncoder(
        name, cache_folder=str(config.MODEL_CACHE_DIR), local_files_only=local_files_only), config.RERANKER_MODEL)


def rerank_scores(question, pairs):
    """How well each pair answers the question. The cross-encoder's raw score goes through a sigmoid -> 0-1."""
    if not pairs:
        return []
    texts = [(question, f"Question: {p['question']}\nAnswer: {p['answer']}") for p in pairs]
    logits = get_reranker().predict(texts, activation_fn=torch.nn.Identity())
    return (1 / (1 + np.exp(-np.asarray(logits)))).tolist()


def retrieve(question, k=config.K, section=None, model=config.EMBEDDING_MODEL, extra_query=None):
    """Final search: top 20 by cosine similarity (respecting section), re-ranked, best k returned as
    [{"id", "question", "answer", "label", "score" (re-ranker, 0-1), "vector_score" (cosine)}, ...]

    extra_query (optional, e.g. the question rewritten in Wyckoff terms): its top 20 are added to the candidates
    (no duplicates), but the re-ranker still scores every candidate against `question`, so the score keeps
    meaning "does this pair answer what the user asked?". vector_score is the cosine with whichever text found
    the pair (the question first)."""
    candidates = vector_retrieve(question, k=config.RERANK_CANDIDATES, section=section, model=model)
    if extra_query:
        seen = {c["id"] for c in candidates}
        extra = vector_retrieve(extra_query, k=config.RERANK_CANDIDATES, section=section, model=model)
        candidates += [c for c in extra if c["id"] not in seen]
    scores = rerank_scores(question, candidates)
    results = [{"id": c["id"], "question": c["question"], "answer": c["answer"], "label": c["label"],
                "score": float(s), "vector_score": c["score"]}
               for c, s in zip(candidates, scores)]
    return sorted(results, key=lambda r: r["score"], reverse=True)[:k]
