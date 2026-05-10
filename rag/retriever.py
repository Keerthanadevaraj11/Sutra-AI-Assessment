"""
Two-stage retrieval pipeline:
  Stage 1 — Bi-encoder (Jina):  fast approximate search → top-K candidates
  Stage 2 — Cross-encoder:      precise re-ranking     → top-N final chunks

Returns chunks with similarity scores used downstream by the confidence gate.
"""

from __future__ import annotations
import re
import time
from typing import List, Dict, Any

import config
from rag.vector_store import get_vector_store
from logger import get_logger

log = get_logger(__name__)


def _indian_fmt(n: int) -> str:
    """Format an integer in Indian comma notation: 300000 → '3,00,000'."""
    s = str(n)
    if len(s) <= 3:
        return s
    result = s[-3:]
    s = s[:-3]
    while s:
        result = s[-2:] + "," + result
        s = s[:-2]
    return result.lstrip(",")


def _normalize_query(query: str) -> str:
    """
    Expand Indian number notation so the cross-encoder can match document ranges.
    '₹3 lakh' → '₹3 lakh (₹3,00,000)'
    '5 crore' → '5 crore (₹5,00,00,000)'
    """
    def expand_lakh(m: re.Match) -> str:
        num = float(m.group(1))
        inr = _indian_fmt(int(num * 100_000))
        return f"{m.group(0)} (₹{inr})"

    def expand_crore(m: re.Match) -> str:
        num = float(m.group(1))
        inr = _indian_fmt(int(num * 10_000_000))
        return f"{m.group(0)} (₹{inr})"

    query = re.sub(r"(\d+(?:\.\d+)?)\s*lakh", expand_lakh, query, flags=re.IGNORECASE)
    query = re.sub(r"(\d+(?:\.\d+)?)\s*crore", expand_crore, query, flags=re.IGNORECASE)
    return query


def _get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANKER_MODEL)


_reranker = None


def warm_reranker() -> None:
    """Load the cross-encoder into memory at startup so the first query doesn't pay the load cost."""
    global _reranker
    if _reranker is None:
        log.info("Pre-warming cross-encoder model '%s'...", config.RERANKER_MODEL)
        t0 = time.perf_counter()
        _reranker = _get_reranker()
        log.info("Cross-encoder pre-warmed in %.3fs", time.perf_counter() - t0)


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

    # Normalize Indian number notation before both retrieval stages so the
    # cross-encoder can match numeric ranges in the document (e.g. '₹3 lakh'
    # → '₹3 lakh (₹3,00,000)' matches the '₹50,001 to ₹5,00,000' tier text).
    normalized_query = _normalize_query(query)
    if normalized_query != query:
        log.info("Query normalized: %r → %r", query[:60], normalized_query[:80])

    # Stage 1: bi-encoder similarity search
    t1 = time.perf_counter()
    results = store.similarity_search_with_relevance_scores(
        normalized_query,
        k=config.RETRIEVAL_TOP_K,
    )
    log.info("Stage 1 bi-encoder: %.3fs | candidates=%d", time.perf_counter() - t1, len(results))

    if not results:
        log.warning("Stage 1 returned 0 results — vector store may be empty")
        return []

    candidates = [
        {"content": doc.page_content, "metadata": doc.metadata, "bi_score": score}
        for doc, score in results
    ]

    # Stage 2: cross-encoder re-ranking
    if _reranker is None:
        log.info("Loading cross-encoder model '%s'...", config.RERANKER_MODEL)
        t_load = time.perf_counter()
        _reranker = _get_reranker()
        log.info("Cross-encoder loaded in %.3fs", time.perf_counter() - t_load)

    t2 = time.perf_counter()
    pairs = [(normalized_query, c["content"]) for c in candidates]
    ce_scores = _reranker.predict(pairs).tolist()
    log.info("Stage 2 cross-encoder: %.3fs | scored %d pairs", time.perf_counter() - t2, len(pairs))

    for candidate, ce_score in zip(candidates, ce_scores):
        candidate["score"] = float(ce_score)

    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
    top = ranked[:config.RERANK_TOP_K]

    log.info("Reranking done | top-%d scores: %s",
             len(top), [round(c["score"], 3) for c in top])
    return top


def get_top_score(chunks: List[Dict[str, Any]]) -> float:
    """Returns the highest cross-encoder score from a list of ranked chunks."""
    if not chunks:
        return 0.0
    return max(c["score"] for c in chunks)
