"""Semantic retrieval with top-k ranking and similarity threshold filtering."""

from __future__ import annotations

from dataclasses import dataclass

from src.embeddings import EmbeddingModel
from src.preprocessing import Document
from src.vector_store import VectorStore

DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.35


@dataclass
class RetrievedChunk:
    """A retrieved document chunk paired with its cosine similarity score and rank."""

    document: Document
    score: float
    rank: int


class Retriever:
    """Retrieves top-k relevant dataset documents and filters weak matches."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Return (accepted_chunks, all_top_k_candidates) for a user query."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return [], []

        effective_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            threshold if threshold is not None else self.similarity_threshold
        )

        query_vec = self.embedding_model.encode_query(cleaned_query)
        raw_results = self.vector_store.search(query_vec, top_k=effective_k)

        all_candidates = [
            RetrievedChunk(document=doc, score=score, rank=rank)
            for rank, (doc, score) in enumerate(raw_results, start=1)
        ]
        accepted = [
            chunk for chunk in all_candidates if chunk.score >= effective_threshold
        ]
        return accepted, all_candidates

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return only chunks meeting the similarity threshold."""
        accepted, _ = self.retrieve_with_diagnostics(
            query, top_k=top_k, threshold=threshold
        )
        return accepted
