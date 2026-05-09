"""
Two-stage retrieval pipeline:
  Stage 1 — Bi-encoder (Jina):  fast approximate search → top-K candidates
  Stage 2 — Cross-encoder:      precise re-ranking     → top-N final chunks

Returns chunks with similarity scores used downstream by the confidence gate.
"""

from __future__ import annotations
from typing import List, Dict, Any

import config
from rag.vector_store import get_vector_store


def _get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANKER_MODEL)


_reranker = None


def retrieve_and_rerank(query: str) -> List[Dict[str, Any]]:
    """
    Returns top-N chunks after two-stage retrieval.

    Each item: {
        "content":  str,
        "metadata": dict,
        "score":    float  (cross-encoder relevance score, higher = more relevant)
    }
    """
    global _reranker

    store = get_vector_store()

    # Stage 1: bi-encoder similarity search
    results = store.similarity_search_with_relevance_scores(
        query,
        k=config.RETRIEVAL_TOP_K,
    )

    if not results:
        return []

    candidates = [
        {"content": doc.page_content, "metadata": doc.metadata, "bi_score": score}
        for doc, score in results
    ]

    # Stage 2: cross-encoder re-ranking
    if _reranker is None:
        _reranker = _get_reranker()

    pairs = [(query, c["content"]) for c in candidates]
    ce_scores = _reranker.predict(pairs).tolist()

    for candidate, ce_score in zip(candidates, ce_scores):
        candidate["score"] = float(ce_score)

    # Sort by cross-encoder score (descending) and keep top-N
    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
    return ranked[:config.RERANK_TOP_K]


def get_top_score(chunks: List[Dict[str, Any]]) -> float:
    """Returns the highest cross-encoder score from a list of ranked chunks."""
    if not chunks:
        return 0.0
    return max(c["score"] for c in chunks)
