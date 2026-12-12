"""Embedding generation using Sentence Transformers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

# Avoid flaky Xet CAS reconstruction errors on some Windows networks when downloading HF models
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingModel:
    """Wrapper around a SentenceTransformer model for normalized vector embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            getattr(self._model, "get_sentence_embedding_dimension", None),
        )
        self.dimension: int = int(get_dim())

    def encode_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode dataset document texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single user query into a 2D L2-normalized float32 vector (1, dim)."""
        cleaned = query.strip()
        if not cleaned:
            return np.zeros((1, self.dimension), dtype=np.float32)

        embedding = self._model.encode(
            [cleaned],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embedding, dtype=np.float32)

    @staticmethod
    def save_embeddings(embeddings: np.ndarray, file_path: str | Path) -> None:
        """Persist precomputed embeddings to disk as a .npy file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)

    @staticmethod
    def load_embeddings(file_path: str | Path) -> np.ndarray:
        """Load precomputed embeddings from a .npy file."""
        return np.asarray(np.load(file_path), dtype=np.float32)
