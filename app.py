"""Streamlit UI for the RAG-Based Dataset Chatbot."""

from __future__ import annotations

import hashlib
import os
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.chatbot import ChatResponse, RAGChatbot
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.llm import (
    DEFAULT_HF_MODEL,
    DEFAULT_OLLAMA_MODEL,
    FALLBACK_RESPONSE,
    GROQ_MODELS,
    LLMClient,
)
from src.retriever import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K

load_dotenv()

DEFAULT_DATASET_PATH = Path("data/college_faq.csv")
PLACEHOLDER_KEYS = {"your_groq_api_key_here", "your_huggingface_token_here"}


def get_config_value(name: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(name, "").strip()
    if env_val and env_val not in PLACEHOLDER_KEYS:
        return env_val

    try:
        secret_val = str(st.secrets.get(name, "")).strip()
    except Exception:
        return default

    if secret_val and secret_val not in PLACEHOLDER_KEYS:
        return secret_val
    return default

SAMPLE_QUESTIONS = [
    "What courses are available?",
    "What is the admission eligibility for Computer Science?",
    "Which programs can students study?",
    "Does the college provide hostel facilities?",
    "What is the hostel fee for international students?",
    "What is the weather today?",
]


@st.cache_resource(show_spinner="Loading Sentence Transformer embedding model...")
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbeddingModel:
    """Cache the embedding model across Streamlit reruns."""
    return EmbeddingModel(model_name=model_name)


@st.cache_resource(show_spinner="Cleaning dataset and building FAISS vector index...")
def build_chatbot_from_bytes(
    file_bytes: bytes,
    file_name: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> RAGChatbot:
    """Cache dataset cleaning, embedding generation, and FAISS index by file content."""
    embedding_model = get_embedding_model(model_name)
    buffer = BytesIO(file_bytes)
    return RAGChatbot.from_source(
        source=buffer,
        file_name=file_name,
        embedding_model=embedding_model,
    )


def render_sources(response: ChatResponse) -> None:
    """Render retrieved source records and similarity scores in an expander."""
    if response.retrieved_chunks:
        label = f"Retrieved Sources ({len(response.retrieved_chunks)} matched, top score: {response.best_score:.3f})"
        with st.expander(label, expanded=False):
            for chunk in response.retrieved_chunks:
                st.markdown(
                    f"**Rank #{chunk.rank} — Row {chunk.document.row_index + 1}** "
                    f"| Similarity: `{chunk.score:.3f}`"
                )
                st.caption(chunk.document.text)
    elif response.all_candidates:
        label = f"Retrieval Details (no records passed threshold; best score: {response.best_score:.3f})"
        with st.expander(label, expanded=False):
            st.info(
                "No dataset records met the similarity threshold, so the LLM was not asked to guess."
            )
            for chunk in response.all_candidates:
                st.markdown(
                    f"**Candidate #{chunk.rank} — Row {chunk.document.row_index + 1}** "
                    f"| Similarity: `{chunk.score:.3f}`"
                )
                st.caption(chunk.document.text)


def handle_user_question(
    prompt: str,
    chatbot: RAGChatbot,
    llm_client: LLMClient,
    top_k: int,
    threshold: float,
) -> None:
    """Process a user question, run RAG pipeline, and store result in session history."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching dataset and generating grounded response..."):
            response = chatbot.ask(
                question=prompt,
                llm_client=llm_client,
                top_k=top_k,
                similarity_threshold=threshold,
            )

        if response.error:
            st.error(response.error)
            display_text = f"Error: {response.error}"
        elif response.is_fallback:
            st.warning(response.answer)
            display_text = response.answer
        else:
            st.markdown(response.answer)
            display_text = response.answer

        render_sources(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": display_text,
            "response": response,
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="RAG Dataset Chatbot",
        page_icon="🎓",
        layout="wide",
    )

    st.title("RAG-Based Dataset Chatbot")
    st.caption(
        "Answers questions strictly from your CSV or JSON dataset using Sentence Transformers, "
        "FAISS vector search, and grounded LLM generation."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.header("1. Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload CSV or JSON dataset (optional)",
            type=["csv", "json"],
            help="Leave empty to use the built-in College FAQ dataset.",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_name = uploaded_file.name
            dataset_label = f"Uploaded: `{file_name}`"
        else:
            if not DEFAULT_DATASET_PATH.exists():
                st.error(f"Default dataset not found at {DEFAULT_DATASET_PATH}.")
                st.stop()
            file_bytes = DEFAULT_DATASET_PATH.read_bytes()
            file_name = DEFAULT_DATASET_PATH.name
            dataset_label = f"Default: `{DEFAULT_DATASET_PATH}`"

        file_hash = hashlib.md5(file_bytes).hexdigest()[:8]
        st.caption(f"{dataset_label} (`{file_hash}`)")

        try:
            chatbot = build_chatbot_from_bytes(file_bytes, file_name)
        except Exception as exc:
            st.error(f"Failed to load dataset: {exc}")
            st.stop()

        if len(chatbot.documents) == 0:
            st.error("The dataset has no usable text rows after cleaning.")
            st.stop()

        col1, col2 = st.columns(2)
        col1.metric("Clean Rows", chatbot.stats.clean_rows)
        col2.metric("Indexed Chunks", len(chatbot.documents))
        if chatbot.stats.dropped_missing or chatbot.stats.dropped_duplicates:
            st.caption(
                f"Cleaned: {chatbot.stats.dropped_missing} missing, "
                f"{chatbot.stats.dropped_duplicates} duplicate row(s) removed."
            )

        st.divider()
        st.header("2. Retrieval Settings")
        top_k = st.slider("Top-K Records", min_value=1, max_value=8, value=DEFAULT_TOP_K)
        threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=0.90,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.05,
            help="Queries whose top retrieved record falls below this cosine similarity return the fallback refusal immediately.",
        )

        st.divider()
        st.header("3. LLM Settings")
        provider = st.selectbox("LLM Provider", ["Groq", "Ollama", "Hugging Face"])

        api_key_input = ""
        resolved_secret_key = ""
        if provider == "Groq":
            configured_model = get_config_value("GROQ_MODEL")
            default_idx = GROQ_MODELS.index(configured_model) if configured_model in GROQ_MODELS else 0
            model_name = st.selectbox("Groq Model", GROQ_MODELS, index=default_idx)
            resolved_secret_key = get_config_value("GROQ_API_KEY")
            if resolved_secret_key:
                st.success("GROQ_API_KEY loaded from server configuration.")
            else:
                api_key_input = st.text_input(
                    "Groq API Key",
                    type="password",
                    placeholder="gsk_...",
                    help="Stored only in this browser session. Or set GROQ_API_KEY in .env / Streamlit Secrets.",
                )
        elif provider == "Ollama":
            model_name = st.text_input("Ollama Model", value=DEFAULT_OLLAMA_MODEL)
            ollama_url = get_config_value("OLLAMA_BASE_URL", "http://localhost:11434")
            st.caption(f"Server: `{ollama_url}`")
        else:
            model_name = st.text_input("Hugging Face Model", value=DEFAULT_HF_MODEL)
            resolved_secret_key = get_config_value("HF_TOKEN") or get_config_value("HUGGINGFACEHUB_API_TOKEN")
            if resolved_secret_key:
                st.success("HF_TOKEN loaded from server configuration.")
            else:
                api_key_input = st.text_input(
                    "Hugging Face Token",
                    type="password",
                    placeholder="hf_...",
                )

        st.divider()
        if st.button("Clear Chat History", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    llm_client = LLMClient(
        provider=provider,
        model=model_name,
        api_key=(api_key_input.strip() or resolved_secret_key or None),
    )

    chat_tab, eval_tab = st.tabs(["Chat", "Dataset & Retrieval Inspector"])

    with chat_tab:
        st.markdown("**Try sample questions:**")
        btn_cols = st.columns(3)
        for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
            if btn_cols[idx % 3].button(sample_q, key=f"sample_{idx}", width="stretch"):
                st.session_state.pending_question = sample_q

        # Render conversation history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("response"):
                    resp: ChatResponse = msg["response"]
                    if resp.error:
                        st.error(resp.error)
                    elif resp.is_fallback:
                        st.warning(msg["content"])
                    else:
                        st.markdown(msg["content"])
                    render_sources(resp)
                else:
                    st.markdown(msg["content"])

        user_input = st.chat_input("Ask a question about the dataset...")
        active_question = user_input or st.session_state.pending_question
        if active_question:
            st.session_state.pending_question = None
            handle_user_question(
                prompt=active_question,
                chatbot=chatbot,
                llm_client=llm_client,
                top_k=top_k,
                threshold=threshold,
            )

    with eval_tab:
        st.subheader("Cleaned Dataset Preview")
        st.dataframe(chatbot.dataframe, width="stretch", height=300)

        st.subheader("Retrieval & Threshold Inspector")
        st.caption(
            "Test semantic search directly without calling the LLM to verify top-k retrieval and threshold gating."
        )
        probe_query = st.text_input(
            "Test query",
            placeholder="e.g., Does the institution help students find jobs?",
        )
        if probe_query.strip():
            accepted, candidates = chatbot.retriever.retrieve_with_diagnostics(
                probe_query,
                top_k=top_k,
                threshold=threshold,
            )
            if not accepted:
                st.warning(f"Threshold Gate Triggered -> Fallback: `{FALLBACK_RESPONSE}`")
            else:
                st.success(f"{len(accepted)} chunk(s) passed threshold ({threshold:.2f}).")

            rows = [
                {
                    "Rank": c.rank,
                    "Row #": c.document.row_index + 1,
                    "Cosine Similarity": round(c.score, 4),
                    "Passes Threshold": c.score >= threshold,
                    "Document Text": c.document.text,
                }
                for c in candidates
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch")


if __name__ == "__main__":
    main()
