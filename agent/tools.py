"""
LangGraph-compatible tools:
  - query_structured_data: wraps the LangChain CSV/pandas agent for XLSX queries
"""

from __future__ import annotations
import os
import pandas as pd

import config


_csv_agent = None
_df: pd.DataFrame | None = None


def _build_csv_agent():
    from langchain_experimental.agents import create_pandas_dataframe_agent
    from langchain_ollama import ChatOllama

    global _csv_agent, _df

    llm = ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0,
    )

    _df = pd.read_excel(config.EXCEL_FILE)

    _csv_agent = create_pandas_dataframe_agent(
        llm=llm,
        df=_df,
        verbose=False,
        return_intermediate_steps=True,
        allow_dangerous_code=True,
        agent_type="openai-tools",
    )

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

        return {
            "answer": output,
            "code_used": code_used,
            "success": True,
            "error": None,
        }
    except Exception as exc:
        return {
            "answer": "",
            "code_used": "",
            "success": False,
            "error": str(exc),
        }
