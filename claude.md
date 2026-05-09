# NovaTrade Logistics RAG Assistant — Project Context

## What this is
A lightweight RAG-based chatbot built as a technical assessment submission. Answers employee questions grounded in 5 NovaTrade Logistics company documents, with structured data analytics, ambiguity/hallucination handling, guardrails, and evaluation.

## Tech Stack
- **LLM**: `gemini-2.0-flash` via `langchain-google-genai`
- **Embeddings**: `jinaai/jina-embeddings-v3` (local, via sentence-transformers, task-specific asymmetric retrieval)
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (local)
- **Vector store**: ChromaDB with PersistentClient (local, SQLite-backed)
- **Framework**: LangChain + LangGraph (`MemorySaver` for multi-turn state)
- **Structured data**: LangChain `create_pandas_dataframe_agent` (CSV agent) on the XLSX file
- **UI**: Streamlit

## File Structure
```
RAG/
├── app.py                     # Streamlit UI entry point
├── config.py                  # All settings and thresholds
├── requirements.txt
├── .env                       # GEMINI_API_KEY (not committed)
├── documents/                 # 5 generated dummy documents
├── scripts/create_documents.py # Generates all 5 documents
├── rag/                       # Core RAG pipeline
│   ├── document_loader.py     # Type-aware loaders (PDF/DOCX/EML/XLSX schema)
│   ├── embeddings.py          # Jina v3 LangChain wrapper
│   ├── vector_store.py        # ChromaDB init + singleton
│   └── retriever.py           # Two-stage retrieval (bi-encoder → cross-encoder)
├── agent/                     # LangGraph agent
│   ├── state.py               # AgentState TypedDict
│   ├── prompts.py             # All prompt templates
│   ├── tools.py               # CSV agent wrapper
│   ├── nodes.py               # All LangGraph node functions
│   └── graph.py               # Graph assembly + invoke()
├── guardrails/
│   ├── injection_detector.py  # Prompt injection detection (heuristic + LLM)
│   └── confidence_gate.py     # Min similarity threshold + abstention logic
└── evaluation/
    ├── test_cases.py          # 17 ground-truth test cases
    └── evaluator.py           # 5-metric evaluation runner
```

## LangGraph Flow
input_guard → check_ambiguity → classify_query → [retrieve_documents | query_structured | both] → generate_answer

Key routing:
- Injection detected → refuse_injection → END
- Ambiguous question → ask_clarification → END (waits for user, max 2 rounds)
- query_type="structured" → skip retrieval, go to CSV agent
- query_type="both" → retrieve + rerank + CSV agent → merge in generate_answer
- Confidence score < 0.35 → abstain (unless "both" where structured data may still answer)

## Running the project
1. `pip install -r requirements.txt`
2. Set `GEMINI_API_KEY` in `.env`
3. `python scripts/create_documents.py`
4. `streamlit run app.py`
5. Evaluation: `python -m evaluation.evaluator`

## Key constants (config.py)
- CONFIDENCE_THRESHOLD = 0.35
- RETRIEVAL_TOP_K = 10 (bi-encoder candidates)
- RERANK_TOP_K = 3 (after cross-encoder)
- CHUNK_SIZE = 1000 tokens, CHUNK_OVERLAP = 150
- MAX_CLARIFICATION_ROUNDS = 2
