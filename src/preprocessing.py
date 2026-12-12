"""Document preparation and text chunking utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Document:
    """A single searchable text unit linked back to its source dataset row."""

    doc_id: str
    row_index: int
    chunk_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def row_to_text(row: pd.Series, columns: list[str] | None = None) -> str:
    """Convert a DataFrame row into a clean, readable text representation.

    Preserves column labels so semantic search understands both field names and values.
    """
    selected_cols = columns if columns is not None else list(row.index)
    parts: list[str] = []
    for col in selected_cols:
        if col not in row.index:
            continue
        val = row[col]
        if pd.isna(val):
            continue
        val_str = str(val).strip()
        if not val_str:
            continue
        parts.append(f"{col}: {val_str}")
    return " | ".join(parts)


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split long text into overlapping word-boundary chunks.

    Short texts (<= chunk_size characters) are returned intact as a single chunk.
    """
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= 0 or len(cleaned) <= chunk_size:
        return [cleaned]

    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 5)

    words = cleaned.split(" ")
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        addition = len(word) + (1 if current_words else 0)
        if current_words and current_len + addition > chunk_size:
            chunk_str = " ".join(current_words)
            chunks.append(chunk_str)

            # Retain trailing words whose total length stays within chunk_overlap
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                next_len = overlap_len + len(prev_word) + (1 if overlap_words else 0)
                if next_len > chunk_overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len = next_len

            current_words = overlap_words + [word]
            current_len = len(" ".join(current_words))
        else:
            current_words.append(word)
            current_len += addition

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def prepare_documents(
    df: pd.DataFrame,
    text_columns: list[str] | None = None,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """Convert all rows of a cleaned DataFrame into searchable Document chunks.

    Args:
        df: Cleaned DataFrame.
        text_columns: Optional subset of columns to include in searchable text.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Character overlap between consecutive chunks of long rows.

    Returns:
        List of Document objects preserving source row indices and metadata.
    """
    if df.empty:
        return []

    documents: list[Document] = []
    for row_idx, row in df.iterrows():
        combined_text = row_to_text(row, columns=text_columns)
        if not combined_text:
            continue

        row_metadata = {
            str(col): (None if pd.isna(row[col]) else row[col])
            for col in df.columns
        }
        chunks = chunk_text(
            combined_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_idx, chunk in enumerate(chunks):
            doc_id = f"row_{row_idx}_chunk_{chunk_idx}"
            documents.append(
                Document(
                    doc_id=doc_id,
                    row_index=int(row_idx),
                    chunk_index=chunk_idx,
                    text=chunk,
                    metadata=row_metadata,
                )
            )

    return documents
