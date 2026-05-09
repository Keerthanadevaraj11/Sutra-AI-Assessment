"""
NovaTrade Logistics RAG Assistant — Streamlit UI

Run: streamlit run app.py
"""

from __future__ import annotations
import uuid
import streamlit as st

from guardrails.confidence_gate import get_confidence_label, get_confidence_color

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="NovaTrade Logistics Assistant",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load heavy resources once ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initialising vector store (first run may take a minute)...")
def _load_vector_store():
    from rag.vector_store import get_vector_store
    return get_vector_store()


@st.cache_resource(show_spinner="Loading CSV agent...")
def _load_csv_agent():
    from agent.tools import get_csv_agent
    return get_csv_agent()


@st.cache_resource(show_spinner="Compiling agent graph...")
def _load_graph():
    from agent.graph import get_graph
    return get_graph()


# Trigger all resource loads
_load_vector_store()
_load_csv_agent()
_load_graph()

# ── Session state init ────────────────────────────────────────────────────────

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []   # list of {role, content, meta}


# ── Helper: render confidence badge + citations ───────────────────────────────

def _render_meta(meta: dict):
    """Render confidence badge and citations expander."""
    score = meta.get("top_confidence_score", 0.0)
    abstained = meta.get("abstained", False)
    citations = meta.get("citations", [])
    query_type = meta.get("query_type", "document")

    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        if abstained:
            st.markdown("🚫 **Abstained**")
        else:
            label = get_confidence_label(score)
            color = get_confidence_color(score)
            st.markdown(f"Confidence: :{color}[**{label}**]")
    with col2:
        type_icon = "📊" if query_type == "structured" else ("🔀" if query_type == "both" else "📄")
        st.markdown(f"Query type: {type_icon} `{query_type}`")

    if citations and not abstained:
        with st.expander(f"📎 Sources ({len(citations)})", expanded=False):
            for i, cite in enumerate(citations, 1):
                doc_type = cite.get("doc_type", "")
                display = cite.get("display_name") or cite.get("source_file", "")
                section = cite.get("section", "")
                snippet = cite.get("snippet", "")
                code = cite.get("code", "")

                if doc_type == "spreadsheet":
                    st.markdown(f"**{i}. {display}** `spreadsheet`")
                    if code:
                        st.code(code, language="python")
                    if snippet:
                        st.markdown(f"> {snippet}")
                else:
                    label = f"**{i}. {display}**"
                    if section:
                        label += f" — *{section}*"
                    st.markdown(label)
                    if snippet:
                        st.markdown(f"> {snippet[:250]}...")
                st.divider()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📦 NovaTrade Assistant")
    st.caption("Powered by Gemini 2.0 Flash + LangGraph")
    st.divider()

    st.subheader("Knowledge Base")
    docs = [
        ("📄", "Shipment Escalation SOP", "PDF"),
        ("📄", "Procurement Approval Policy", "DOCX"),
        ("📄", "Inventory Management Process", "DOCX"),
        ("✉️", "Q1 2025 Operations Report", "EML"),
        ("📊", "Branch Inventory Data", "XLSX"),
    ]
    for icon, name, ext in docs:
        st.markdown(f"{icon} **{name}** `{ext}`")

    st.divider()
    st.subheader("Try asking...")
    example_questions = [
        "What is the escalation process for delayed shipments?",
        "Who approves a ₹3 lakh procurement request?",
        "Explain the inventory aging KPI.",
        "Which branch has the highest Q1 2025 sales?",
        "Show top 5 SKUs by aging days.",
        "What were the key issues in Q1 2025?",
    ]
    for q in example_questions:
        if st.button(q, use_container_width=True, key=f"ex_{q[:20]}"):
            st.session_state._pending_question = q

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    st.caption(f"Session: `{st.session_state.thread_id[:8]}...`")


# ── Main area ─────────────────────────────────────────────────────────────────

st.title("NovaTrade Logistics Assistant")
st.caption(
    "Ask questions about shipment procedures, procurement policies, "
    "inventory management, operational reports, and branch data."
)

# Render chat history
for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

        if turn["role"] == "assistant" and turn.get("meta"):
            meta = turn["meta"]
            _render_meta(meta)


# ── Handle example question button click ──────────────────────────────────────

pending = st.session_state.pop("_pending_question", None)

# ── Chat input ────────────────────────────────────────────────────────────────

user_input = st.chat_input("Ask about NovaTrade operations, policies, or inventory data...")

question = pending or user_input

if question:
    # Add user message to history and render it
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Invoke the graph
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating answer..."):
            from agent.graph import invoke as graph_invoke
            result = graph_invoke(question, thread_id=st.session_state.thread_id)

        answer = result.get("answer", "I encountered an error generating a response.")
        meta = {
            "top_confidence_score": result.get("top_confidence_score", 0.0),
            "abstained":            result.get("abstained", False),
            "citations":            result.get("citations", []),
            "query_type":           result.get("query_type", "document"),
        }

        st.markdown(answer)
        _render_meta(meta)

    st.session_state.chat_history.append({
        "role":    "assistant",
        "content": answer,
        "meta":    meta,
    })
