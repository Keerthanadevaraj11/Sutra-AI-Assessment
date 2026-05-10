"""
LangGraph node functions.

Each node receives the full AgentState and returns a dict of state updates.
Nodes are pure functions — no side effects on the state object itself.
"""

from __future__ import annotations
import json
import re
import time
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import config
from logger import get_logger

log = get_logger(__name__)
from agent.state import AgentState
from agent.prompts import (
    AMBIGUITY_CHECK_PROMPT,
    QUERY_REWRITE_PROMPT,
    QUERY_CLASSIFICATION_PROMPT,
    QUERY_DECOMPOSITION_PROMPT,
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

_API_KEY_MSG = (
    "Invalid Gemini API key. Please update GEMINI_API_KEY in the .env file "
    "with a valid key from https://aistudio.google.com/apikey"
)

_LLM_ERROR_STRINGS = (_QUOTA_MSG, _API_KEY_MSG)


def _is_llm_error(text: str) -> bool:
    """Return True if the text is a known LLM error message, not a real response."""
    return any(text.strip().startswith(e[:40]) for e in _LLM_ERROR_STRINGS)


def _get_llm(json_mode: bool = False):
    kwargs = dict(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0,
    )
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
    return ChatGoogleGenerativeAI(**kwargs)


def _safe_invoke(llm: ChatGoogleGenerativeAI, prompt: str, label: str = "LLM") -> str:
    """Invoke the LLM; return a user-friendly message on API errors."""
    t0 = time.perf_counter()
    try:
        response = llm.invoke(prompt).content
        elapsed = time.perf_counter() - t0
        log.info("Gemini call [%s]: %.3fs  |  prompt=%d chars  response=%d chars",
                 label, elapsed, len(prompt), len(response))
        return response
    except Exception as e:
        elapsed = time.perf_counter() - t0
        err = str(e)
        log.warning("Gemini call [%s] FAILED after %.3fs: %s", label, elapsed, err[:120])
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            return _QUOTA_MSG
        if "API_KEY_INVALID" in err or "API Key not found" in err or "INVALID_ARGUMENT" in err:
            return _API_KEY_MSG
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


_CLEARLY_SPECIFIC_RE = re.compile(
    r'(?:'
    r'\bsla\b|service.level.agreement|escalation.level|approval.tier'
    r'|reorder.point|inventory.aging|procurement.approval'
    r'|\d[\d,.]*\s*(?:lakh|crore|rupee|₹)'
    r'|\btier\s*\d+|level\s*\d+'
    r'|q[1-4]\s*20\d{2}'
    r'|\bsku\b'
    r'|\b(?:red|amber|green)\s+zone\b'
    r'|\btax\s+rate\b'
    r'|\bhow\s+many\s+\w+'
    r'|\bwhich\s+branch\s+(?:has|had|have)\b'
    r')',
    re.IGNORECASE,
)


def _is_clearly_specific(question: str) -> bool:
    """
    Returns True for questions that reference specific amounts, named processes,
    or defined KPIs — these are never genuinely ambiguous and should bypass the
    LLM ambiguity check entirely to avoid over-cautious clarification requests.
    """
    return bool(_CLEARLY_SPECIFIC_RE.search(question))


_REFERENTIAL_RE = re.compile(
    r'\b(that|those|this|these|it|its|the same|there|them|they|their|'
    r'the (?:process|policy|document|report|escalation|sla|workflow|procedure|level|tier|formula|rule))\b',
    re.IGNORECASE,
)


def _needs_context_rewrite(question: str, messages: List[Any]) -> bool:
    """True if question has referential terms that need expanding from conversation history."""
    if len(messages) <= 1:
        return False
    return bool(_REFERENTIAL_RE.search(question))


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
            "email_from":     meta.get("email_from", ""),
            "email_date":     meta.get("email_date", ""),
            "page_number":    meta.get("page_number"),
            "total_pages":    meta.get("total_pages"),
            "snippet":        chunk["content"],
            "score":          round(chunk.get("score", 0.0), 3),
        })
    return citations


# ── Node: input_guard ─────────────────────────────────────────────────────────

def input_guard_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    log.info("input_guard | question=%r", question[:80])
    injection_detected = is_prompt_injection(question)
    log.info("input_guard | done in %.3fs | injection=%s", time.perf_counter() - t0, injection_detected)
    return {"is_injection": injection_detected}


# ── Node: refuse_injection ────────────────────────────────────────────────────

def refuse_injection_node(state: AgentState) -> dict:
    log.info("refuse_injection | blocking request")
    answer = (
        "I'm sorry, but I cannot process that request. "
        "The input appears to contain instructions that could manipulate the assistant's behaviour. "
        "Please ask a genuine business question about NovaTrade Logistics operations."
    )
    return {
        "answer": answer,
        "citations": [],
        "abstained": True,
        "clarification_rounds": 0,
        "messages": [AIMessage(content=answer)],
    }


# ── Node: check_ambiguity ─────────────────────────────────────────────────────

def check_ambiguity_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    messages = state.get("messages", [])
    clarification_rounds = state.get("clarification_rounds") or 0
    log.info("check_ambiguity | clarification_rounds=%d | question=%r",
             clarification_rounds, question[:80])

    # Fast pre-check: skip the LLM ambiguity call for clearly specific questions
    # (named processes, amounts, SLAs, tiers, etc.).  Still run context-rewrite
    # if the question has referential pronouns ("that SLA", "the process", etc.).
    if clarification_rounds == 0 and _is_clearly_specific(question):
        if _needs_context_rewrite(question, messages):
            log.info("check_ambiguity | clearly specific but has referential terms — rewriting")
            history = _history_summary(messages[:-1] if messages else [])
            llm = _get_llm()
            rewritten = _safe_invoke(
                llm, QUERY_REWRITE_PROMPT.format(history=history, question=question),
                label="rewrite_for_context",
            ).strip().strip('"')
            log.info("check_ambiguity | rewritten: %r → %r", question[:60], rewritten[:80])
            return {
                "current_question": rewritten,
                "needs_clarification": False,
                "clarification_questions": [],
            }
        log.info("check_ambiguity | clearly specific — skipping LLM check")
        return {"needs_clarification": False, "clarification_questions": []}

    # If we've already done clarification rounds, rewrite the question and proceed
    if clarification_rounds > 0:
        log.info("check_ambiguity | rewrite path (prior clarification detected)")
        # Exclude the current HumanMessage (last item) so the question
        # doesn't appear twice — once in history and once as "Original question".
        history = _history_summary(messages[:-1] if messages else [])
        llm = _get_llm()
        rewritten = _safe_invoke(
            llm, QUERY_REWRITE_PROMPT.format(history=history, question=question),
            label="rewrite_question",
        ).strip().strip('"')
        log.info("check_ambiguity | rewritten question=%r | %.3fs",
                 rewritten[:80], time.perf_counter() - t0)
        return {
            "current_question": rewritten,
            "needs_clarification": False,
        }

    history = _history_summary(messages)
    llm = _get_llm(json_mode=True)

    response = _safe_invoke(
        llm, AMBIGUITY_CHECK_PROMPT.format(history=history, question=question),
        label="ambiguity_check",
    )

    # If the LLM call failed, surface the error immediately rather than
    # silently falling through to defaults (is_ambiguous=False, wrong routing).
    if _is_llm_error(response):
        log.warning("check_ambiguity | LLM error — surfacing to user")
        return {
            "answer": response,
            "abstained": True,
            "citations": [],
            "clarification_rounds": 0,
            "messages": [AIMessage(content=response)],
            "needs_clarification": False,
        }

    parsed = _parse_json_response(response)
    is_ambiguous = parsed.get("is_ambiguous", False)

    # Force-proceed if we've hit max rounds
    if clarification_rounds >= config.MAX_CLARIFICATION_ROUNDS:
        is_ambiguous = False

    log.info("check_ambiguity | is_ambiguous=%s | reason=%s | %.3fs",
             is_ambiguous, parsed.get("reason", "")[:60], time.perf_counter() - t0)

    # Even when not ambiguous, rewrite follow-up questions that contain referential
    # pronouns ("that SLA", "the process", "it") so the retrieval query is fully
    # self-contained and doesn't score poorly against the vector store.
    if not is_ambiguous and _needs_context_rewrite(question, messages):
        log.info("check_ambiguity | referential follow-up detected — rewriting for retrieval")
        history = _history_summary(messages[:-1] if messages else [])
        llm = _get_llm()
        rewritten = _safe_invoke(
            llm, QUERY_REWRITE_PROMPT.format(history=history, question=question),
            label="rewrite_for_context",
        ).strip().strip('"')
        log.info("check_ambiguity | rewritten: %r → %r", question[:60], rewritten[:80])
        return {
            "current_question": rewritten,
            "needs_clarification": False,
            "clarification_questions": [],
        }

    return {
        "needs_clarification": is_ambiguous,
        "clarification_questions": parsed.get("clarifying_questions", []),
    }


# ── Node: ask_clarification ───────────────────────────────────────────────────

def ask_clarification_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    cq = state.get("clarification_questions", [])
    new_rounds = (state.get("clarification_rounds") or 0) + 1
    log.info("ask_clarification | round=%d | %d clarifying questions", new_rounds, len(cq))
    llm = _get_llm()

    cq_text = "\n".join(f"- {q}" for q in cq) if cq else "- Could you please be more specific?"

    response = _safe_invoke(
        llm,
        CLARIFICATION_PROMPT.format(
            question=question,
            reason="The question needs more context to retrieve the right information.",
            clarifying_questions=cq_text,
        ),
        label="ask_clarification",
    )
    log.info("ask_clarification | done in %.3fs", time.perf_counter() - t0)
    return {
        "answer": response,
        "citations": [],
        "abstained": False,
        "clarification_rounds": new_rounds,
        "messages": [AIMessage(content=response)],
    }


# ── Node: classify_query ──────────────────────────────────────────────────────

def classify_query_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    log.info("classify_query | question=%r", question[:80])
    llm = _get_llm(json_mode=True)

    response = _safe_invoke(llm, QUERY_CLASSIFICATION_PROMPT.format(question=question),
                            label="classify_query")

    if _is_llm_error(response):
        log.warning("classify_query | LLM error — surfacing to user")
        return {
            "answer": response,
            "abstained": True,
            "citations": [],
            "clarification_rounds": 0,
            "messages": [AIMessage(content=response)],
            "query_type": "document",
        }

    parsed = _parse_json_response(response)
    query_type = parsed.get("query_type", "document")

    # Validate — default to "document" for unknown values
    if query_type not in ("document", "structured", "both"):
        query_type = "document"

    log.info("classify_query | query_type=%s | reason=%s | %.3fs",
             query_type, parsed.get("reason", "")[:60], time.perf_counter() - t0)
    return {"query_type": query_type}


# ── Query decomposition helpers ───────────────────────────────────────────────

_COMPOUND_INDICATORS = (" and ", " & ", " also ", " as well as ", ", and ")


def _looks_compound(query: str) -> bool:
    """Fast heuristic gate — only call LLM decomposer when query might be compound."""
    q = query.lower()
    return any(ind in q for ind in _COMPOUND_INDICATORS)


def _decompose_query(question: str) -> List[str]:
    """
    Use LLM to split compound queries into focused sub-queries.
    Returns [question] unchanged for single-topic questions.
    Only called when _looks_compound() is True to avoid unnecessary LLM overhead.
    """
    t0 = time.perf_counter()
    try:
        llm = _get_llm(json_mode=True)
        response = _safe_invoke(
            llm,
            QUERY_DECOMPOSITION_PROMPT.format(question=question),
            label="decompose_query",
        )
        if _is_llm_error(response):
            return [question]
        parsed = _parse_json_response(response)
        sub_queries = parsed.get("sub_queries", [])
        if not sub_queries or not isinstance(sub_queries, list):
            return [question]
        # Strip empty strings, cap at 4 sub-queries to avoid runaway retrieval
        sub_queries = [q.strip() for q in sub_queries if q.strip()][:4]
        log.info("decompose_query | %d sub-queries in %.3fs: %s",
                 len(sub_queries), time.perf_counter() - t0, sub_queries)
        return sub_queries if sub_queries else [question]
    except Exception:
        return [question]


def _merge_retrieved_chunks(results_per_query: List[List[dict]]) -> List[dict]:
    """
    Merge chunk lists from multiple sub-query retrievals.
    Deduplicates by chunk_id, keeping the highest cross-encoder score for each.
    Returns all unique chunks sorted by score descending.
    """
    seen: Dict[str, dict] = {}
    for chunks in results_per_query:
        for chunk in chunks:
            cid = chunk["metadata"].get("chunk_id") or chunk["content"][:80]
            if cid not in seen or chunk["score"] > seen[cid]["score"]:
                seen[cid] = chunk
    return sorted(seen.values(), key=lambda x: x["score"], reverse=True)


# ── Node: retrieve_documents ──────────────────────────────────────────────────

def retrieve_documents_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]

    if _looks_compound(question):
        sub_queries = _decompose_query(question)
    else:
        sub_queries = [question]

    if len(sub_queries) > 1:
        log.info("retrieve_documents | compound query → %d sub-queries: %s",
                 len(sub_queries), sub_queries)
        all_chunks = [retrieve_and_rerank(q) for q in sub_queries]
        chunks = _merge_retrieved_chunks(all_chunks)
    else:
        log.info("retrieve_documents | single query → vector store")
        chunks = retrieve_and_rerank(question)

    top_score = get_top_score(chunks)
    low_conf = top_score < config.CONFIDENCE_THRESHOLD
    log.info("retrieve_documents | done in %.3fs | chunks=%d | top_score=%.3f | low_conf=%s",
             time.perf_counter() - t0, len(chunks), top_score, low_conf)
    return {
        "reranked_chunks": chunks,
        "top_confidence_score": top_score,
        "low_doc_confidence": low_conf,
    }


# ── Node: query_structured_data ───────────────────────────────────────────────

def query_structured_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    log.info("query_structured | running pandas CSV agent...")
    result = run_structured_query(question)
    elapsed = time.perf_counter() - t0

    if result["success"]:
        log.info("query_structured | success in %.3fs | answer_len=%d",
                 elapsed, len(result["answer"]))
        return {
            "structured_result": result["answer"],
            "structured_code":   result["code_used"],
        }
    else:
        log.warning("query_structured | failed in %.3fs | error=%s",
                    elapsed, str(result["error"])[:120])
        # Return None so generate_answer_node doesn't inject the error string
        # into the LLM prompt as if it were real structured data.
        return {
            "structured_result": None,
            "structured_code":   "",
        }


# ── Node: generate_answer ─────────────────────────────────────────────────────

def generate_answer_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    query_type = state.get("query_type", "document")
    reranked = state.get("reranked_chunks", [])
    structured_result = state.get("structured_result")
    structured_code = state.get("structured_code", "")
    low_doc_confidence = state.get("low_doc_confidence", False)
    messages = state.get("messages", [])
    log.info("generate_answer | query_type=%s | doc_chunks=%d | has_structured=%s | history_msgs=%d",
             query_type, len(reranked), bool(structured_result), len(messages))

    llm = _get_llm()

    # Build conversation history section (exclude current HumanMessage at the end)
    prior_messages = messages[:-1] if messages else []
    history_section = ""
    if prior_messages:
        history_text = _history_summary(prior_messages)
        history_section = (
            f"Conversation history (for context only — do not use as a factual source):\n"
            f"{history_text}"
        )

    # Build structured data section for prompt
    structured_section = ""
    if structured_result:
        code_note = f"\nCode/query used: {structured_code}" if structured_code else ""
        structured_section = (
            f"Structured data result (from branch_inventory_data.xlsx):\n"
            f"{structured_result}{code_note}"
        )

    # Only use chunks that have a positive cross-encoder score in the LLM context.
    # Negative scores mean the reranker found the chunk irrelevant to the query.
    relevant_chunks = [c for c in reranked if c.get("score", 0.0) > 0]
    context_chunks = relevant_chunks if relevant_chunks else reranked  # fallback: use all

    if query_type == "both" and low_doc_confidence:
        # Document retrieval was weak — answer from structured data with caveat
        log.info("generate_answer | using low-confidence prompt (doc retrieval weak)")
        prompt = ANSWER_WITH_LOW_DOC_CONFIDENCE_PROMPT.format(
            structured_section=structured_section,
            question=question,
        )
    else:
        doc_context = _format_doc_context(context_chunks)
        prompt = ANSWER_GENERATION_PROMPT.format(
            doc_context=doc_context,
            structured_section=structured_section,
            history_section=history_section,
            question=question,
        )

    answer = _safe_invoke(llm, prompt, label="generate_answer")

    # Citations: only show chunks the reranker considered relevant (score > 0)
    citations = _build_citations(relevant_chunks)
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

    log.info("generate_answer | done in %.3fs | answer_len=%d | citations=%d",
             time.perf_counter() - t0, len(answer), len(citations))
    return {
        "answer": answer,
        "citations": citations,
        "abstained": False,
        "clarification_rounds": 0,  # reset so next question starts fresh
        "messages": [AIMessage(content=answer)],
    }


# ── Node: abstain ─────────────────────────────────────────────────────────────

def abstain_node(state: AgentState) -> dict:
    t0 = time.perf_counter()
    question = state["current_question"]
    score = state.get("top_confidence_score", 0.0)
    log.info("abstain | score=%.3f below threshold=%.2f — refusing to answer",
             score, config.CONFIDENCE_THRESHOLD)
    llm = _get_llm()

    answer = _safe_invoke(
        llm,
        ABSTAIN_PROMPT.format(
            score=score,
            threshold=config.CONFIDENCE_THRESHOLD,
            question=question,
        ),
        label="abstain",
    )
    log.info("abstain | done in %.3fs", time.perf_counter() - t0)
    return {
        "answer": answer,
        "citations": [],
        "abstained": True,
        "clarification_rounds": 0,  # reset so next question starts fresh
        "messages": [AIMessage(content=answer)],
    }
