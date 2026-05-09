"""
Quick CLI test — exercises the full agent pipeline without Streamlit.
Run: python test_cli.py
"""

import sys
import os
import uuid

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.graph import invoke as graph_invoke

QUESTIONS = [
    ("DOC", "What is the escalation process for a delayed shipment?"),
]

SEP = "-" * 70


def run():
    thread_id = str(uuid.uuid4())
    print(f"\nSession: {thread_id[:8]}\n{SEP}")

    for tag, question in QUESTIONS:
        print(f"\n[{tag}] Q: {question}")
        result = graph_invoke(question, thread_id=thread_id)

        answer     = result.get("answer", "")
        query_type = result.get("query_type", "?")
        score      = result.get("top_confidence_score", 0.0)
        abstained  = result.get("abstained", False)
        citations  = result.get("citations", [])

        flag = "ABSTAINED" if abstained else f"score={score:.2f}"
        print(f"     type={query_type}  {flag}")
        print(f"     A: {answer[:300]}")
        if citations:
            sources = [c.get("display_name") or c.get("source_file", "") for c in citations]
            print(f"     sources: {sources}")
        print(SEP)


if __name__ == "__main__":
    run()
