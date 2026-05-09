"""
Guardrail 2 — Minimum Retrieval Confidence Gate

Why it's needed:
  Without a confidence threshold, the LLM would attempt to answer even when the
  retrieved chunks are irrelevant — producing hallucinated or fabricated responses
  that appear authoritative but have no grounding in the actual documents.

Risk mitigated:
  Prevents the system from generating plausible-sounding but unsupported answers.
  Forces an explicit "I don't know" when the knowledge base doesn't cover the question,
  which is safer and more honest than a confidently wrong answer.

How it works:
  After the two-stage retrieval (bi-encoder → cross-encoder), the highest cross-encoder
  relevance score is compared against CONFIDENCE_THRESHOLD (default: 0.35).
  If the top score is below the threshold, the confidence gate routes to the abstain
  node rather than the generation node.

Known limitations:
  - The threshold (0.35) is a heuristic; optimal value depends on the specific
    cross-encoder model and document domain. May need tuning per deployment.
  - Cross-encoder scores are not calibrated probabilities — a score of 0.35 does not
    mean 35% confidence. Treat the threshold as a relative signal, not an absolute one.
  - Very short or keyword-heavy questions may score well even on irrelevant chunks
    (false positives that pass the gate).
"""

from __future__ import annotations
from typing import List, Dict, Any

import config


def passes_confidence_gate(chunks: List[Dict[str, Any]]) -> bool:
    """
    Returns True if the best-ranked chunk exceeds the confidence threshold.

    Args:
        chunks: Reranked list of dicts with a "score" key (cross-encoder score).
    """
    if not chunks:
        return False
    top_score = max(c.get("score", 0.0) for c in chunks)
    return top_score >= config.CONFIDENCE_THRESHOLD


def get_confidence_label(score: float) -> str:
    """Human-readable confidence label for UI display."""
    if score >= 0.7:
        return "High"
    elif score >= 0.4:
        return "Medium"
    elif score >= config.CONFIDENCE_THRESHOLD:
        return "Low"
    else:
        return "Insufficient"


def get_confidence_color(score: float) -> str:
    """Streamlit-compatible colour string for confidence badge."""
    label = get_confidence_label(score)
    return {
        "High":         "green",
        "Medium":       "orange",
        "Low":          "red",
        "Insufficient": "gray",
    }[label]
