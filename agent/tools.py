"""
LangGraph-compatible tools:
  - query_structured_data: wraps the LangChain CSV/pandas agent for XLSX queries
"""

from __future__ import annotations
import os
import time
import pandas as pd

import config
from logger import get_logger

log = get_logger(__name__)


_csv_agent = None
_df: pd.DataFrame | None = None


def _build_csv_agent():
    from langchain_experimental.agents import create_pandas_dataframe_agent
    from langchain_google_genai import ChatGoogleGenerativeAI

    global _csv_agent, _df

    t0 = time.perf_counter()
    log.info("Building CSV agent from '%s'...", config.EXCEL_FILE)

    llm = ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0,
    )

    _df = pd.read_excel(config.EXCEL_FILE)
    log.info("Loaded XLSX: %d rows x %d cols", len(_df), len(_df.columns))

    _csv_agent = create_pandas_dataframe_agent(
        llm=llm,
        df=_df,
        verbose=False,
        return_intermediate_steps=True,
        allow_dangerous_code=True,
        agent_type="tool-calling",
    )

    log.info("CSV agent ready in %.3fs", time.perf_counter() - t0)
    return _csv_agent


def get_csv_agent():
    global _csv_agent
    if _csv_agent is None:
        _csv_agent = _build_csv_agent()
    return _csv_agent


def run_structured_query(question: str) -> dict:
    """
    Run a natural language query against the XLSX data.

    Returns:
        {
            "answer": str,          # natural language result
            "code_used": str,       # pandas code executed (for citation)
            "success": bool,
            "error": str | None,
        }
    """
    agent = get_csv_agent()
    t0 = time.perf_counter()
    log.info("CSV agent | running query: %r", question[:80])
    try:
        result = agent.invoke({"input": question})
        output = result.get("output", "")

        # Extract intermediate steps to surface the code used
        intermediate = result.get("intermediate_steps", [])
        code_snippets = []
        for step in intermediate:
            if isinstance(step, tuple) and len(step) >= 1:
                action = step[0]
                if hasattr(action, "tool_input"):
                    ti = action.tool_input
                    if isinstance(ti, dict):
                        code_snippets.append(ti.get("query", ""))
                    elif isinstance(ti, str):
                        code_snippets.append(ti)

        code_used = "\n".join(filter(None, code_snippets)) or "pandas query (details not available)"

        log.info("CSV agent | done in %.3fs | answer_len=%d | steps=%d",
                 time.perf_counter() - t0, len(output), len(intermediate))
        return {
            "answer": output,
            "code_used": code_used,
            "success": True,
            "error": None,
        }
    except Exception as exc:
        log.warning("CSV agent | failed in %.3fs | error=%s",
                    time.perf_counter() - t0, str(exc)[:120])
        return {
            "answer": "",
            "code_used": "",
            "success": False,
            "error": str(exc),
        }
