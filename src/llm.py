"""LLM integration with strict dataset-grounding and hallucination prevention."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import requests
from dotenv import load_dotenv
from groq import Groq

from src.retriever import RetrievedChunk

load_dotenv()

FALLBACK_RESPONSE = "I could not find this information in the provided dataset."

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
]

SYSTEM_PROMPT = f"""You are a strict dataset question-answering assistant.
Follow these rules without exception:
1. Answer using ONLY the retrieved dataset context provided below.
2. Do NOT use your general knowledge, external facts, or assumptions.
3. Do NOT extrapolate, guess, or invent missing details (such as fees, dates, eligibility, or policies) that are not explicitly stated in the context.
4. If the retrieved context does not contain enough information to answer the user's question directly, respond with this exact sentence and nothing else:
{FALLBACK_RESPONSE}
5. Keep your answer clear, accurate, and concise."""


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with source indices and similarity scores."""
    blocks: list[str] = []
    for chunk in chunks:
        blocks.append(
            f"[Record #{chunk.document.row_index + 1} | Similarity: {chunk.score:.3f}]\n"
            f"{chunk.document.text}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
    """Construct chat messages containing strict instructions, context, and question."""
    context_text = format_context(chunks)
    user_prompt = (
        f"Retrieved Dataset Context:\n{context_text}\n\n"
        f"User Question: {question}\n\n"
        "Provide a grounded answer based strictly on the retrieved dataset context above:"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


@dataclass
class LLMResult:
    """Response container returned by LLMClient."""

    text: str
    provider: str
    model: str
    error: str | None = None


class LLMClient:
    """Client supporting Groq (primary), plus optional Ollama and Hugging Face providers."""

    def __init__(
        self,
        provider: str = "Groq",
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 400,
    ) -> None:
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key

        if model:
            self.model = model
        elif provider == "Groq":
            self.model = DEFAULT_GROQ_MODEL
        elif provider == "Ollama":
            self.model = DEFAULT_OLLAMA_MODEL
        elif provider == "Hugging Face":
            self.model = DEFAULT_HF_MODEL
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> LLMResult:
        """Generate a grounded answer from the retrieved dataset chunks."""
        if not chunks:
            return LLMResult(
                text=FALLBACK_RESPONSE,
                provider=self.provider,
                model=self.model,
            )

        messages = build_messages(question, chunks)

        if self.provider == "Groq":
            return self._call_groq(messages)
        if self.provider == "Ollama":
            return self._call_ollama(messages)
        if self.provider == "Hugging Face":
            return self._call_huggingface(messages)

        return LLMResult(
            text="",
            provider=self.provider,
            model=self.model,
            error=f"Unsupported provider '{self.provider}'.",
        )

    def _call_groq(self, messages: list[dict[str, str]]) -> LLMResult:
        key = (self.api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not key or key == "your_groq_api_key_here":
            return LLMResult(
                text="",
                provider="Groq",
                model=self.model,
                error=(
                    "GROQ_API_KEY is not configured. Set it in your .env file "
                    "or enter it in the sidebar to generate LLM responses."
                ),
            )

        try:
            client = Groq(api_key=key)
            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = (completion.choices[0].message.content or "").strip()
            return LLMResult(
                text=content or FALLBACK_RESPONSE,
                provider="Groq",
                model=self.model,
            )
        except Exception as exc:
            return LLMResult(
                text="",
                provider="Groq",
                model=self.model,
                error=f"Groq API error: {exc}",
            )

    def _call_ollama(self, messages: list[dict[str, str]]) -> LLMResult:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        try:
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            content = payload.get("message", {}).get("content", "").strip()
            return LLMResult(
                text=content or FALLBACK_RESPONSE,
                provider="Ollama",
                model=self.model,
            )
        except Exception as exc:
            return LLMResult(
                text="",
                provider="Ollama",
                model=self.model,
                error=f"Ollama connection error ({base_url}): {exc}",
            )

    def _call_huggingface(self, messages: list[dict[str, str]]) -> LLMResult:
        token = (self.api_key or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")).strip()
        if not token:
            return LLMResult(
                text="",
                provider="Hugging Face",
                model=self.model,
                error="HF_TOKEN is not configured. Set HF_TOKEN in .env or enter it in the sidebar.",
            )

        try:
            response = requests.post(
                "https://router.huggingface.co/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                },
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            content = (
                payload.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            return LLMResult(
                text=content or FALLBACK_RESPONSE,
                provider="Hugging Face",
                model=self.model,
            )
        except Exception as exc:
            return LLMResult(
                text="",
                provider="Hugging Face",
                model=self.model,
                error=f"Hugging Face API error: {exc}",
            )
