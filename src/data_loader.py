"""Dataset loading and cleaning utilities for CSV and JSON files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, BinaryIO, TextIO, Union

import pandas as pd

PathOrBuffer = Union[str, Path, BinaryIO, TextIO, BytesIO, StringIO]

_EMPTY_MARKERS = {"", "nan", "none", "null", "n/a", "na"}


@dataclass
class DatasetStats:
    """Summary statistics produced while cleaning a loaded dataset."""

    raw_rows: int
    dropped_missing: int
    dropped_duplicates: int
    clean_rows: int
    columns: list[str]


def _detect_extension(source: PathOrBuffer, file_name: str | None = None) -> str:
    """Infer lowercase file extension ('.csv' or '.json') from path or file_name."""
    if file_name:
        return Path(file_name).suffix.lower()
    if isinstance(source, (str, Path)):
        return Path(source).suffix.lower()
    name = getattr(source, "name", None)
    if name:
        return Path(str(name)).suffix.lower()
    raise ValueError("Unable to determine file format; provide a .csv or .json file_name.")


def _load_json_payload(source: PathOrBuffer) -> pd.DataFrame:
    """Parse common JSON structures (list of records, wrapped list, or JSONL) into a DataFrame."""
    if isinstance(source, (str, Path)):
        raw_text = Path(source).read_text(encoding="utf-8")
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_content = source.read()
        raw_text = (
            raw_content.decode("utf-8")
            if isinstance(raw_content, (bytes, bytearray))
            else str(raw_content)
        )

    stripped = raw_text.strip()
    if not stripped:
        return pd.DataFrame()

    try:
        parsed: Any = json.loads(stripped)
    except json.JSONDecodeError:
        # Fallback for newline-delimited JSON (JSONL)
        return pd.read_json(StringIO(stripped), lines=True)

    if isinstance(parsed, list):
        return pd.DataFrame(parsed)

    if isinstance(parsed, dict):
        for key in ("data", "records", "faqs", "items", "rows"):
            if key in parsed and isinstance(parsed[key], list):
                return pd.DataFrame(parsed[key])
        return pd.DataFrame([parsed])

    raise ValueError("Unsupported JSON structure. Expected a list of objects or wrapped records.")


def load_dataset(source: PathOrBuffer, file_name: str | None = None) -> pd.DataFrame:
    """Load a CSV or JSON dataset into a pandas DataFrame.

    Args:
        source: File path or file-like object containing CSV or JSON data.
        file_name: Optional filename hint when passing an in-memory buffer.

    Returns:
        Raw pandas DataFrame loaded from the source.
    """
    ext = _detect_extension(source, file_name=file_name)

    if ext == ".csv":
        if isinstance(source, (str, Path)):
            return pd.read_csv(source)
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source)

    if ext == ".json":
        return _load_json_payload(source)

    raise ValueError(f"Unsupported file format '{ext}'. Please provide a .csv or .json dataset.")


def _normalize_cell(value: Any) -> Any:
    """Normalize string cells by stripping whitespace and turning empty markers into pd.NA."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, str):
        cleaned = " ".join(value.split())
        if cleaned.lower() in _EMPTY_MARKERS:
            return pd.NA
        return cleaned
    return value


def clean_dataset(
    df: pd.DataFrame,
    required_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, DatasetStats]:
    """Clean missing values, whitespace, and duplicate rows from a dataset.

    Args:
        df: Raw DataFrame to clean.
        required_columns: Optional columns that must all be non-null per row.
            If omitted and both 'Question' and 'Answer' exist, those two are required.

    Returns:
        Tuple of (cleaned_df, DatasetStats).
    """
    if df.empty:
        return df.copy(), DatasetStats(
            raw_rows=0,
            dropped_missing=0,
            dropped_duplicates=0,
            clean_rows=0,
            columns=list(df.columns),
        )

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    raw_rows = len(cleaned)

    for col in cleaned.columns:
        cleaned[col] = cleaned[col].map(_normalize_cell)

    # Drop completely empty columns and completely empty rows
    cleaned = cleaned.dropna(axis=1, how="all")
    cleaned = cleaned.dropna(axis=0, how="all")

    # Determine required columns if not explicitly provided
    cols_to_require = required_columns
    if cols_to_require is None:
        col_map = {c.lower(): c for c in cleaned.columns}
        if "question" in col_map and "answer" in col_map:
            cols_to_require = [col_map["question"], col_map["answer"]]

    if cols_to_require:
        valid_req = [c for c in cols_to_require if c in cleaned.columns]
        if valid_req:
            cleaned = cleaned.dropna(subset=valid_req)

    after_missing_rows = len(cleaned)
    dropped_missing = raw_rows - after_missing_rows

    # Remove exact duplicate rows (and case-insensitive duplicate questions for FAQ datasets)
    cleaned = cleaned.drop_duplicates()
    col_map = {c.lower(): c for c in cleaned.columns}
    if "question" in col_map:
        q_col = col_map["question"]
        norm_q = cleaned[q_col].astype(str).str.lower().str.strip()
        cleaned = cleaned.loc[~norm_q.duplicated(keep="first")].copy()

    cleaned = cleaned.reset_index(drop=True)
    dropped_duplicates = after_missing_rows - len(cleaned)

    stats = DatasetStats(
        raw_rows=raw_rows,
        dropped_missing=dropped_missing,
        dropped_duplicates=dropped_duplicates,
        clean_rows=len(cleaned),
        columns=list(cleaned.columns),
    )
    return cleaned, stats
