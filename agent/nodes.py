"""
LangGraph node functions.

Each node receives the full AgentState and returns a dict of state updates.
Nodes are pure functions — no side effects on the state object itself.
"""

from __future__ import annotations
import json
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

import config
from agent.state import AgentState
from agent.prompts import (
    AMBIGUITY_CHECK_PROMPT,
    QUERY_REWRITE_PROMPT,
    QUERY_CLASSIFICATION_PROMPT,
    ANSWER_GENERATION_PROMPT,
    ANSWER_WITH_LOW_DOC_CONFIDENCE_PROMPT,
    ABSTAIN_PROMPT,
    CLARIFICATION_PROMPT,
)
from agent.tools import run_structured_query
from guardrails.injection_detector import is_prompt_injection
from rag.retriever import retrieve_and_rerank, get_top_score


_QUOTA_MSG = (
    "I'm unable to respond right now — the Gemini API quota for this key has been "
    "exhausted. Please wait for the daily quota to reset or update GEMINI_API_KEY in "
    "the .env file with a fresh key from https://aistudio.google.com/apikey"
)


def _get_llm(json_mode: bool = False):
    from langchain_ollama import ChatOllama
    kwargs = dict(model=config.OLLAMA_MODEL, temperature=0, base_url=config.OLLAMA_BASE_URL)
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)


def _safe_invoke(llm: ChatOllama, prompt: str) -> str:
    """Invoke the LLM; return a user-friendly message on API errors."""
    try:
        return llm.invoke(prompt).content
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            return _QUOTA_MSG
        if "API_KEY_INVALID" in err or "API Key not found" in err or "INVALID_ARGUMENT" in err:
            return (
                "Invalid Gemini API key. Please update GEMINI_API_KEY in the .env file "
                "with a valid key from https://aistudio.google.com/apikey"
            )
        raise


def _parse_json_response(text: str) -> dict:
    """Extract JSON from an LLM response that may contain surrounding text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


def _history_summary(messages: List[Any], n: int = 6) -> str:
    """Format the last n messages as a readable history string."""
    recent = messages[-n:] if len(messages) > n else messages
    lines = []
    for msg in recent:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {msg.content}")
    return "\n".join(lines) if lines else "No prior conversation."


def _format_doc_context(chunks: List[dict]) -> str:
    """Format retrieved chunks into a readable context block with source labels."""
    if not chunks:
        return "No relevant document passages found."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        source = meta.get("doc_display_name", meta.get("source_file", "Unknown"))
        section = meta.get("section", meta.get("heading_path", ""))
        label = f"[Source {i}: {source}" + (f" — {section}" if section else "") + "]"
        parts.append(f"{label}\n{chunk['content']}")
    return "\n\n---\n\n".join(parts)


def _build_citations(chunks: List[dict]) -> List[dict]:
    """Build citation objects from ranked chunks."""
    citations = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        citations.append({
            "source_file":    meta.get("source_file", ""),
            "display_name":   meta.get("doc_display_name", ""),
            "doc_type":       meta.get("doc_type", ""),
            "section":        meta.get("section", meta.get("heading_path", "")),
            "email_subject":  meta.get("email_subject", ""),
            "snippet":        chunk["content"][:300].replace("\n", " ") + "...",
            "score":          round(chunk.get("score", 0.0), 3),
        })
    return citations


# ── Node: input_guard ─────────────────────────────────────────────────────────

def input_guard_node(state: AgentState) -> dict:
    question = state["current_question"]
    injection_detected = is_prompt_injection(question)
    return {"is_injection": injection_detected}


# ── Node: refuse_injection ────────────────────────────────────────────────────

def refuse_injection_node(state: AgentState) -> dict:
    answer = (
        "I'm sorry, but I cannot process that request. "
        "The input appears to contain instructions that could manipulate the assistant's behaviour. "
        "Please ask a genuine business question about NovaTrade Logistics operations."
    )
    return {
        "answer": answer,
        "citations": [],
        "abstained": True,
        "messages": [AIMessage(content=answer)],
    }


# ── Node: check_ambiguity ─────────────────────────────────────────────────────

def check_ambiguity_node(state: AgentState) -> dict:
    question = state["current_question"]
    messages = state.get("messages", [])
    clarification_rounds = state.get("clarification_rounds", 0)

    # If we've already done clarification rounds, rewrite the question and proceed
    if clarification_rounds > 0:
        history = _history_summary(messages)
        llm = _get_llm()
        rewritten = _safe_invoke(
            llm, QUERY_REWRITE_PROMPT.format(history=history, question=question)
        ).strip().strip('"')
        return {
            "current_question": rewritten,
            "needs_clarification": False,
        }

    history = _history_summary(messages)
    llm = _get_llm(json_mode=True)

    response = _safe_invoke(
        llm, AMBIGUITY_CHECK_PROMPT.format(history=history, question=question)
    )

    parsed = _parse_json_response(response)

    is_ambiguous = parsed.get("is_ambiguous", False)

    # Force-proceed if we've hit max rounds
    if clarification_rounds >= config.MAX_CLARIFICATION_ROUNDS:
        is_ambiguous = False

    return {
        "needs_clarification": is_ambiguous,
        "clarification_questions": parsed.get("clarifying_questions", []),
    }


# ── Node: ask_clarification ───────────────────────────────────────────────────

def ask_clarification_node(state: AgentState) -> dict:
    question = state["current_question"]
    cq = state.get("clarification_questions", [])
    llm = _get_llm()

    cq_text = "\n".join(f"- {q}" for q in cq) if cq else "- Could you please be more specific?"

    response = _safe_invoke(
        llm,
        CLARIFICATION_PROMPT.format(
            question=question,
            reason="The question needs more context to retrieve the right information.",
            clarifying_questions=cq_text,
        ),
    )

    return {
        "answer": response,
        "citations": [],
        "abstained": False,
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
        "messages": [AIMessage(content=response)],
    }


# ── Node: classify_query ──────────────────────────────────────────────────────

def classify_query_node(state: AgentState) -> dict:
    question = state["current_question"]
    llm = _get_llm(json_mode=True)

    response = _safe_invoke(llm, QUERY_CLASSIFICATION_PROMPT.format(question=question))

    parsed = _parse_json_response(response)
    query_type = parsed.get("query_type", "document")

    # Validate — default to "document" for unknown values
    if query_type not in ("document", "structured", "both"):
        query_type = "document"

    return {"query_type": query_type}


# ── Node: retrieve_documents ──────────────────────────────────────────────────

def retrieve_documents_node(state: AgentState) -> dict:
    question = state["current_question"]
    chunks = retrieve_and_rerank(question)
    top_score = get_top_score(chunks)
    return {
        "reranked_chunks": chunks,
        "top_confidence_score": top_score,
        "low_doc_confidence": top_score < config.CONFIDENCE_THRESHOLD,
    }


# ── Node: query_structured_data ───────────────────────────────────────────────

def query_structured_node(state: AgentState) -> dict:
    question = state["current_question"]
    result = run_structured_query(question)

    if result["success"]:
        return {
            "structured_result": result["answer"],
            "structured_code":   result["code_used"],
        }
    else:
        return {
            "structured_result": f"Could not retrieve structured data: {result['error']}",
            "structured_code":   "",
        }


# ── Node: generate_answer ─────────────────────────────────────────────────────

def generate_answer_node(state: AgentState) -> dict:
    question = state["current_question"]
    query_type = state.get("query_type", "document")
    reranked = state.get("reranked_chunks", [])
    structured_result = state.get("structured_result")
    structured_code = state.get("structured_code", "")
    low_doc_confidence = state.get("low_doc_confidence", False)

    llm = _get_llm()

    # Build structured data section for prompt
    structured_section = ""
    if structured_result:
        code_note = f"\nCode/query used: {structured_code}" if structured_code else ""
        structured_section = (
            f"Structured data result (from branch_inventory_data.xlsx):\n"
            f"{structured_result}{code_note}"
        )

    if query_type == "both" and low_doc_confidence:
        # Document retrieval was weak — answer from structured data with caveat
        prompt = ANSWER_WITH_LOW_DOC_CONFIDENCE_PROMPT.format(
            structured_section=structured_section,
            question=question,
        )
    else:
        doc_context = _format_doc_context(reranked)
        prompt = ANSWER_GENERATION_PROMPT.format(
            doc_context=doc_context,
            structured_section=structured_section,
            question=question,
        )

    answer = _safe_invoke(llm, prompt)

    # Build citations
    citations = _build_citations(reranked)
    if structured_result and structured_code:
        citations.append({
            "source_file":  "branch_inventory_data.xlsx",
            "display_name": "Branch Inventory Data (Spreadsheet)",
            "doc_type":     "spreadsheet",
            "section":      "Analytical query",
            "snippet":      structured_result[:300],
            "code":         structured_code,
            "score":        1.0,
        })

    return {
        "answer": answer,
        "citations": citations,
        "abstained": False,
        "messages": [AIMessage(content=answer)],
    }


# ── Node: abstain ─────────────────────────────────────────────────────────────

def abstain_node(state: AgentState) -> dict:
    question = state["current_question"]
    score = state.get("top_confidence_score", 0.0)
    llm = _get_llm()

    answer = _safe_invoke(
        llm,
        ABSTAIN_PROMPT.format(
            score=score,
            threshold=config.CONFIDENCE_THRESHOLD,
            question=question,
        ),
    )

    return {
        "answer": answer,
        "citations": [],
        "abstained": True,
        "messages": [AIMessage(content=answer)],
    }
