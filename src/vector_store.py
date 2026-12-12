"""FAISS vector database wrapper for storing and querying document embeddings."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from src.preprocessing import Document


class VectorStore:
    """FAISS IndexFlatIP store using normalized vectors (cosine similarity)."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be a positive integer.")
        self.dimension = dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self.documents: list[Document] = []

    def build(self, embeddings: np.ndarray, documents: list[Document]) -> None:
        """Populate a fresh FAISS index with embeddings and matching Document objects."""
        if len(embeddings) != len(documents):
            raise ValueError(
                f"Embedding count ({len(embeddings)}) does not match document count ({len(documents)})."
            )

        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = list(documents)

        if len(documents) == 0:
            return

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings shape (N, {self.dimension}), got {vectors.shape}."
            )

        # Ensure contiguous C-order array and L2 normalization for exact cosine similarity
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[tuple[Document, float]]:
        """Search the index for the top-k most similar documents."""
        if self.index.ntotal == 0 or top_k <= 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        if query_vec.shape[1] != self.dimension:
            raise ValueError(
                f"Query dimension ({query_vec.shape[1]}) does not match index ({self.dimension})."
            )

        query_vec = np.ascontiguousarray(query_vec, dtype=np.float32)
        faiss.normalize_L2(query_vec)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, k)

        results: list[tuple[Document, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            results.append((self.documents[idx], float(score)))
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and document metadata to disk."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "index.faiss"))
        serialized = [asdict(doc) for doc in self.documents]
        (target / "documents.json").write_text(
            json.dumps(serialized, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        """Load a persisted FAISS index and document metadata from disk."""
        source = Path(directory)
        index = faiss.read_index(str(source / "index.faiss"))
        raw_docs = json.loads((source / "documents.json").read_text(encoding="utf-8"))
        documents = [Document(**item) for item in raw_docs]

        store = cls(dimension=index.d)
        store.index = index
        store.documents = documents
        return store
