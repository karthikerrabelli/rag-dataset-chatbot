"""End-to-end RAG chatbot orchestration."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data_loader import DatasetStats, PathOrBuffer, clean_dataset, load_dataset
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.llm import FALLBACK_RESPONSE, LLMClient
from src.preprocessing import Document, prepare_documents
from src.retriever import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    RetrievedChunk,
    Retriever,
)
from src.vector_store import VectorStore


@dataclass
class ChatResponse:
    """Complete result of a chatbot query including answer and retrieval diagnostics."""

    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    all_candidates: list[RetrievedChunk]
    is_fallback: bool
    best_score: float
    provider: str
    model: str
    error: str | None = None


class RAGChatbot:
    """Coordinates dataset loading, embedding indexing, retrieval, and grounded generation."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        stats: DatasetStats,
        documents: list[Document],
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.dataframe = dataframe
        self.stats = stats
        self.documents = documents
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    @classmethod
    def from_source(
        cls,
        source: PathOrBuffer,
        file_name: str | None = None,
        embedding_model: EmbeddingModel | None = None,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> RAGChatbot:
        """Build a ready-to-query RAGChatbot from a CSV or JSON file/buffer."""
        raw_df = load_dataset(source, file_name=file_name)
        cleaned_df, stats = clean_dataset(raw_df)
        documents = prepare_documents(
            cleaned_df,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        model = embedding_model or EmbeddingModel(model_name=embedding_model_name)
        embeddings = model.encode_documents([doc.text for doc in documents])

        store = VectorStore(dimension=model.dimension)
        store.build(embeddings, documents)

        return cls(
            dataframe=cleaned_df,
            stats=stats,
            documents=documents,
            embedding_model=model,
            vector_store=store,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    def ask(
        self,
        question: str,
        llm_client: LLMClient | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> ChatResponse:
        """Answer a user question strictly using retrieved dataset records."""
        client = llm_client or LLMClient()
        cleaned_question = question.strip()

        if not cleaned_question:
            return ChatResponse(
                question=question,
                answer="Please enter a question.",
                retrieved_chunks=[],
                all_candidates=[],
                is_fallback=True,
                best_score=0.0,
                provider=client.provider,
                model=client.model,
            )

        accepted, candidates = self.retriever.retrieve_with_diagnostics(
            cleaned_question,
            top_k=top_k,
            threshold=similarity_threshold,
        )
        best_score = candidates[0].score if candidates else 0.0

        # Layer 1 hallucination prevention: refuse early if no chunk passes similarity threshold
        if not accepted:
            return ChatResponse(
                question=question,
                answer=FALLBACK_RESPONSE,
                retrieved_chunks=[],
                all_candidates=candidates,
                is_fallback=True,
                best_score=best_score,
                provider=client.provider,
                model=client.model,
            )

        # Layer 2 hallucination prevention: strict grounded prompt to the LLM
        llm_result = client.generate(cleaned_question, accepted)
        if llm_result.error:
            return ChatResponse(
                question=question,
                answer="",
                retrieved_chunks=accepted,
                all_candidates=candidates,
                is_fallback=False,
                best_score=best_score,
                provider=llm_result.provider,
                model=llm_result.model,
                error=llm_result.error,
            )

        answer_text = llm_result.text.strip()
        is_fallback = FALLBACK_RESPONSE.lower() in answer_text.lower()

        return ChatResponse(
            question=question,
            answer=answer_text,
            retrieved_chunks=accepted,
            all_candidates=candidates,
            is_fallback=is_fallback,
            best_score=best_score,
            provider=llm_result.provider,
            model=llm_result.model,
        )
