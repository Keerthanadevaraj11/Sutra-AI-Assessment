"""
Jina v3 embedding wrapper compatible with LangChain's Embeddings interface.
Uses task-specific encoding for asymmetric retrieval:
  - "retrieval.passage" for indexing document chunks
  - "retrieval.query"   for encoding user queries
"""

from __future__ import annotations
from typing import List
from langchain_core.embeddings import Embeddings


class JinaEmbeddings(Embeddings):
    def __init__(self, model_name: str = "jinaai/jina-embeddings-v3"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, trust_remote_code=True)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(
            texts,
            task="retrieval.passage",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode(
            text,
            task="retrieval.query",
            normalize_embeddings=True,
        )
        return embedding.tolist()
