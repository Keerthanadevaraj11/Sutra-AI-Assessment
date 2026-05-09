import os
from dotenv import load_dotenv

load_dotenv()

# LLM
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"

# Ollama (local)
OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_BASE_URL = "http://localhost:11434"

# Embeddings
EMBEDDING_MODEL = "jinaai/jina-embeddings-v3"

# Cross-encoder reranker
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
EXCEL_FILE = os.path.join(DOCUMENTS_DIR, "branch_inventory_data.xlsx")

# Chunking
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MIN_CHUNK_TOKENS = 30

# Retrieval
RETRIEVAL_TOP_K = 10        # Stage 1: bi-encoder candidates
RERANK_TOP_K = 3            # Stage 2: cross-encoder final chunks
CONFIDENCE_THRESHOLD = 0.35  # Minimum similarity score to generate an answer

# Agent
MAX_CLARIFICATION_ROUNDS = 2

# Collection name
CHROMA_COLLECTION = "novatrade_knowledge_base"
