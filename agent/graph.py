"""
LangGraph state machine for the NovaTrade RAG assistant.

Flow:
  input_guard
    ├── [injection]  → refuse_injection → END
    └── [ok]         → check_ambiguity
                          ├── [ambiguous]  → ask_clarification → END (waits for user)
                          └── [clear]      → classify_query
                                                ├── "structured" → query_structured → generate_answer
                                                ├── "document"   → retrieve_docs → confidence_gate
                                                │                      ├── [low]   → abstain → END
                                                │                      └── [ok]    → generate_answer
                                                └── "both"       → retrieve_docs → confidence_gate
                                                                       └── → query_structured → generate_answer
  generate_answer → END
"""

from __future__ import annotations
import time

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from logger import get_logger

log = get_logger(__name__)
from agent.nodes import (
    input_guard_node,
    refuse_injection_node,
    check_ambiguity_node,
    ask_clarification_node,
    classify_query_node,
    retrieve_documents_node,
    query_structured_node,
    generate_answer_node,
    abstain_node,
)
import config


# ── Routing functions ─────────────────────────────────────────────────────────

def _route_after_guard(state: AgentState) -> str:
    return "refuse_injection" if state.get("is_injection") else "check_ambiguity"


def _route_after_ambiguity(state: AgentState) -> str:
    return "ask_clarification" if state.get("needs_clarification") else "classify_query"


def _route_after_classify(state: AgentState) -> str:
    qt = state.get("query_type", "document")
    if qt == "structured":
        return "query_structured"
    # "document" and "both" both start with retrieval
    return "retrieve_documents"


def _route_after_retrieval(state: AgentState) -> str:
    score = state.get("top_confidence_score", 0.0)
    qt = state.get("query_type", "document")

    if score < config.CONFIDENCE_THRESHOLD:
        if qt == "both":
            # Low doc confidence but structured data may still answer partially
            return "query_structured"
        return "abstain"

    if qt == "both":
        return "query_structured"

    return "generate_answer"


def _route_after_structured(state: AgentState) -> str:
    return "generate_answer"


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("input_guard",       input_guard_node)
    builder.add_node("refuse_injection",  refuse_injection_node)
    builder.add_node("check_ambiguity",   check_ambiguity_node)
    builder.add_node("ask_clarification", ask_clarification_node)
    builder.add_node("classify_query",    classify_query_node)
    builder.add_node("retrieve_documents",retrieve_documents_node)
    builder.add_node("query_structured",  query_structured_node)
    builder.add_node("generate_answer",   generate_answer_node)
    builder.add_node("abstain",           abstain_node)

    # Entry point
    builder.set_entry_point("input_guard")

    # Edges
    builder.add_conditional_edges("input_guard",        _route_after_guard)
    builder.add_edge("refuse_injection",                END)

    builder.add_conditional_edges("check_ambiguity",    _route_after_ambiguity)
    builder.add_edge("ask_clarification",               END)

    builder.add_conditional_edges("classify_query",     _route_after_classify)

    builder.add_conditional_edges("retrieve_documents", _route_after_retrieval)
    builder.add_edge("abstain",                         END)

    builder.add_conditional_edges("query_structured",   _route_after_structured)

    builder.add_edge("generate_answer",                 END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# Singleton — compiled once, reused across all Streamlit sessions
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def invoke(question: str, thread_id: str) -> AgentState:
    """
    Invoke the graph for a single user turn.

    Args:
        question:  The user's message text.
        thread_id: Session ID (from Streamlit session state).

    Returns:
        The final AgentState after the graph run.
    """
    from langchain_core.messages import HumanMessage

    graph = get_graph()
    config_dict = {"configurable": {"thread_id": thread_id}}

    log.info("━━━ NEW REQUEST | thread=%s | question=%r", thread_id[:8], question[:80])
    t0 = time.perf_counter()

    result = graph.invoke(
        {
            "messages":              [HumanMessage(content=question)],
            "current_question":      question,
            "original_question":     question,
            "needs_clarification":   False,
            # clarification_rounds intentionally omitted — persists from MemorySaver
            # checkpoint so the rewrite path fires correctly on follow-up turns.
            # Nodes reset it to 0 once an answer or abstention is produced.
            "clarification_questions": [],
            "query_type":            "document",
            "retrieved_chunks":      [],
            "reranked_chunks":       [],
            "top_confidence_score":  0.0,
            "structured_result":     None,
            "structured_code":       None,
            "answer":                "",
            "citations":             [],
            "abstained":             False,
            "is_injection":          False,
            "low_doc_confidence":    False,
        },
        config=config_dict,
    )
    total = time.perf_counter() - t0
    log.info("━━━ REQUEST DONE | thread=%s | total=%.3fs | query_type=%s | abstained=%s",
             thread_id[:8], total,
             result.get("query_type", "?"),
             result.get("abstained", False))
    return result
