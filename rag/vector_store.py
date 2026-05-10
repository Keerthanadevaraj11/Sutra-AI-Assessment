"""
ChromaDB vector store — persistent, initialised once at startup.

On first run (data/chroma_db absent or empty): loads all documents,
embeds with Jina v3, persists to disk under data/chroma_db/.
On subsequent runs: detects the existing DB folder and loads from disk —
no re-embedding needed.
"""

from __future__ import annotations
import os
import time

from langchain_chroma import Chroma

import config
from rag.embeddings import JinaEmbeddings
from rag.document_loader import load_all_documents
from logger import get_logger

log = get_logger(__name__)


_vector_store: Chroma | None = None


def _db_exists() -> bool:
    """Return True if the persisted ChromaDB folder already contains data."""
    db_file = os.path.join(config.CHROMA_PERSIST_DIR, "chroma.sqlite3")
    return os.path.isfile(db_file)


def get_vector_store() -> Chroma:
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    already_built = _db_exists()

    log.info("Loading embedding model '%s'...", config.EMBEDDING_MODEL)
    t_emb = time.perf_counter()
    embeddings = JinaEmbeddings(config.EMBEDDING_MODEL)
    log.info("Embedding model loaded in %.3fs", time.perf_counter() - t_emb)

    store = Chroma(
        collection_name=config.CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )

    if already_built and store._collection.count() > 0:
        log.info("Vector store found at '%s' (%d chunks) — skipping ingestion.",
                 config.CHROMA_PERSIST_DIR, store._collection.count())
    else:
        log.info("Vector store not found — ingesting documents into '%s'...",
                 config.CHROMA_PERSIST_DIR)
        t_ingest = time.perf_counter()
        documents = load_all_documents()
        batch_size = 50
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            store.add_documents(batch)
            log.info("  Indexed %d/%d chunks...", min(i + batch_size, len(documents)), len(documents))
        log.info("Ingestion complete in %.3fs — %d chunks stored.",
                 time.perf_counter() - t_ingest, store._collection.count())

    _vector_store = store
    return store


def get_chunk_count() -> int:
    store = get_vector_store()
    return store._collection.count()
