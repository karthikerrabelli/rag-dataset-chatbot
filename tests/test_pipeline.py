"""Unit and integration tests for the RAG-Based Dataset Chatbot pipeline."""

from __future__ import annotations

import json
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.chatbot import RAGChatbot
from src.data_loader import clean_dataset, load_dataset
from src.embeddings import EmbeddingModel
from src.llm import FALLBACK_RESPONSE, LLMClient, LLMResult, build_messages
from src.preprocessing import Document, chunk_text, prepare_documents, row_to_text
from src.retriever import RetrievedChunk, Retriever
from src.vector_store import VectorStore


def test_clean_dataset_removes_missing_and_duplicates() -> None:
    raw = pd.DataFrame(
        [
            {"Question": "What courses are available?", "Answer": "B.Tech, MBA, MCA"},
            {"Question": "  what courses are available? ", "Answer": "B.Tech, MBA, MCA"},
            {"Question": "What is the fee?", "Answer": "   "},
            {"Question": None, "Answer": "Orphan answer"},
            {"Question": "Is hostel available?", "Answer": "Yes, on-campus hostels exist."},
        ]
    )
    cleaned, stats = clean_dataset(raw)
    assert stats.raw_rows == 5
    assert stats.dropped_missing == 2
    assert stats.dropped_duplicates == 1
    assert stats.clean_rows == 2
    assert list(cleaned["Question"]) == [
        "What courses are available?",
        "Is hostel available?",
    ]


def test_load_dataset_supports_csv_and_json_formats() -> None:
    csv_buf = StringIO("Question,Answer\nQ1,A1\n")
    df_csv = load_dataset(csv_buf, file_name="sample.csv")
    assert len(df_csv) == 1

    json_payload = json.dumps({"faqs": [{"Question": "Q1", "Answer": "A1"}]})
    df_json = load_dataset(BytesIO(json_payload.encode("utf-8")), file_name="sample.json")
    assert len(df_json) == 1
    assert df_json.iloc[0]["Answer"] == "A1"


def test_preprocessing_chunking_and_metadata_preservation() -> None:
    long_answer = " ".join(["word"] * 150)
    df = pd.DataFrame(
        [
            {"Category": "Courses", "Question": "Short Q?", "Answer": "Short A."},
            {"Category": "Policy", "Question": "Long Q?", "Answer": long_answer},
        ]
    )
    docs = prepare_documents(df, chunk_size=200, chunk_overlap=30)
    assert docs[0].row_index == 0
    assert docs[0].chunk_index == 0
    assert docs[0].metadata["Category"] == "Courses"
    assert row_to_text(df.iloc[0]) == "Category: Courses | Question: Short Q? | Answer: Short A."

    long_chunks = [d for d in docs if d.row_index == 1]
    assert len(long_chunks) > 1
    assert all(len(c.text) <= 200 for c in long_chunks)
    assert chunk_text("   ") == []


def test_vector_store_search_and_persistence(tmp_path: Path) -> None:
    docs = [
        Document(doc_id="d0", row_index=0, chunk_index=0, text="Admission process via entrance exam"),
        Document(doc_id="d1", row_index=1, chunk_index=0, text="Hostel has Wi-Fi and dining mess"),
    ]
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    store = VectorStore(dimension=3)
    store.build(vecs, docs)
    results = store.search(np.array([[0.95, 0.05, 0.0]], dtype=np.float32), top_k=1)
    assert len(results) == 1
    assert results[0][0].doc_id == "d0"
    assert results[0][1] > 0.9

    save_dir = tmp_path / "faiss_index"
    store.save(save_dir)
    loaded = VectorStore.load(save_dir)
    loaded_results = loaded.search(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), top_k=1)
    assert loaded_results[0][0].doc_id == "d1"

    with pytest.raises(ValueError):
        store.search(np.array([[1.0, 0.0]], dtype=np.float32))


def test_prompt_contains_strict_grounding_and_fallback() -> None:
    chunk = RetrievedChunk(
        document=Document(doc_id="d0", row_index=0, chunk_index=0, text="Question: Courses? Answer: B.Tech"),
        score=0.82,
        rank=1,
    )
    messages = build_messages("What courses are offered?", [chunk])
    assert len(messages) == 2
    assert FALLBACK_RESPONSE in messages[0]["content"]
    assert "ONLY the retrieved dataset context" in messages[0]["content"]
    assert "B.Tech" in messages[1]["content"]


def test_chatbot_refuses_below_threshold_without_calling_llm() -> None:
    fake_embedder = MagicMock(spec=EmbeddingModel)
    fake_embedder.dimension = 3
    fake_embedder.encode_query.return_value = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)

    docs = [Document(doc_id="d0", row_index=0, chunk_index=0, text="Courses: B.Tech, MBA")]
    store = VectorStore(dimension=3)
    store.build(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), docs)

    bot = RAGChatbot(
        dataframe=pd.DataFrame([{"Question": "Courses?", "Answer": "B.Tech, MBA"}]),
        stats=MagicMock(),
        documents=docs,
        embedding_model=fake_embedder,
        vector_store=store,
        top_k=3,
        similarity_threshold=0.40,
    )
    mock_llm = MagicMock(spec=LLMClient)
    mock_llm.provider = "Groq"
    mock_llm.model = "llama-3.1-8b-instant"

    response = bot.ask("What is the weather today?", llm_client=mock_llm)
    assert response.is_fallback is True
    assert response.answer == FALLBACK_RESPONSE
    mock_llm.generate.assert_not_called()


def test_chatbot_calls_llm_when_relevant_chunk_found() -> None:
    fake_embedder = MagicMock(spec=EmbeddingModel)
    fake_embedder.dimension = 3
    fake_embedder.encode_query.return_value = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    docs = [Document(doc_id="d0", row_index=0, chunk_index=0, text="Question: Courses? Answer: B.Tech, MBA")]
    store = VectorStore(dimension=3)
    store.build(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), docs)

    bot = RAGChatbot(
        dataframe=pd.DataFrame([{"Question": "Courses?", "Answer": "B.Tech, MBA"}]),
        stats=MagicMock(),
        documents=docs,
        embedding_model=fake_embedder,
        vector_store=store,
        top_k=3,
        similarity_threshold=0.40,
    )
    mock_llm = MagicMock(spec=LLMClient)
    mock_llm.provider = "Groq"
    mock_llm.model = "llama-3.1-8b-instant"
    mock_llm.generate.return_value = LLMResult(
        text="The college offers B.Tech and MBA.",
        provider="Groq",
        model="llama-3.1-8b-instant",
    )

    response = bot.ask("What courses are offered?", llm_client=mock_llm)
    assert response.is_fallback is False
    assert "B.Tech" in response.answer
    assert len(response.retrieved_chunks) == 1
    mock_llm.generate.assert_called_once()


def test_end_to_end_retrieval_on_college_faq() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "data" / "college_faq.csv"
    chatbot = RAGChatbot.from_source(dataset_path)

    # Factual query
    cs_chunks = chatbot.retriever.retrieve("What is the admission eligibility for Computer Science?")
    assert len(cs_chunks) >= 1
    assert "60%" in cs_chunks[0].document.text

    # Paraphrased query
    job_chunks = chatbot.retriever.retrieve("Does the institution help students find jobs?")
    assert len(job_chunks) >= 1
    assert job_chunks[0].document.metadata["Category"] == "Placements"

    # Completely out-of-domain query rejected by similarity threshold
    weather_chunks = chatbot.retriever.retrieve("What is the weather today?")
    assert weather_chunks == []
