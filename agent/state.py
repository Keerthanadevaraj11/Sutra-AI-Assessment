"""LangGraph state definition shared across all nodes."""

from __future__ import annotations
from typing import Annotated, Any, List, Optional
import operator

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # Conversation history (accumulates across turns via MemorySaver)
    messages: Annotated[List[BaseMessage], operator.add]

    # Current turn
    current_question: str
    original_question: str      # unchanged after clarification rewrites

    # Ambiguity
    needs_clarification: bool
    clarification_rounds: int   # max = config.MAX_CLARIFICATION_ROUNDS
    clarification_questions: List[str]

    # Routing
    query_type: str             # "document" | "structured" | "both"

    # Retrieval
    retrieved_chunks: List[dict]    # raw bi-encoder results
    reranked_chunks: List[dict]     # after cross-encoder
    top_confidence_score: float

    # Structured data result
    structured_result: Optional[str]
    structured_code: Optional[str]  # pandas/SQL code executed (for citation)

    # Output
    answer: str
    citations: List[dict]
    abstained: bool             # True when confidence gate refuses to answer

    # Guardrails
    is_injection: bool
    low_doc_confidence: bool    # True when doc confidence is low for "both" queries
