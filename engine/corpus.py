"""Load the paper table and the compressed vectors the data part produced."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from .config import ARTIFACTS_DIR, DOCUMENTS_PATH, INDEX_DIR, METHODS, VECTOR_FILES


def connect_documents() -> sqlite3.Connection:
    if not DOCUMENTS_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {DOCUMENTS_PATH}. Put the data artifacts in data/artifacts/. "
            "data/README.md lists the files."
        )
    return sqlite3.connect(f"file:{DOCUMENTS_PATH}?mode=ro", uri=True, check_same_thread=False)


def load_paper_ids(connection: sqlite3.Connection) -> list[str]:
    """Return arXiv IDs in the same order as the rows of the vector files."""
    rows = connection.execute(
        "SELECT arxiv_id, row_index FROM documents ORDER BY row_index"
    ).fetchall()
    ids: list[str] = []
    for position, (arxiv_id, row_index) in enumerate(rows):
        if row_index != position:
            raise ValueError(
                f"documents.row_index is not contiguous: position {position} has row_index {row_index}"
            )
        ids.append(str(arxiv_id))
    if not ids:
        raise ValueError("The paper table is empty")
    return ids


def vector_path(method: str) -> Path:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    path = ARTIFACTS_DIR / VECTOR_FILES[method]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Put the data artifacts in data/artifacts/.")
    return path


def load_vectors(method: str) -> np.ndarray:
    """Memory-map one compressed vector matrix. Row i belongs to paper i."""
    vectors = np.load(vector_path(method), mmap_mode="r")
    if vectors.ndim != 2 or vectors.shape[1] != 64 or vectors.dtype != np.float32:
        raise ValueError(f"{vector_path(method)} must be float32 with shape (papers, 64), not {vectors.shape} {vectors.dtype}")
    return vectors


def tenth_distance_path(method: str) -> Path:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    return INDEX_DIR / f"{method}_tenth.npy"


def load_tenth_distances(method: str, paper_count: int) -> np.ndarray:
    path = tenth_distance_path(method)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Build the indexes first with: python -m engine.build_index"
        )
    distances = np.load(path)
    if distances.shape != (paper_count,) or distances.dtype != np.float32:
        raise ValueError(
            f"{path} has shape {distances.shape} and dtype {distances.dtype}; "
            f"expected ({paper_count},) float32. Rebuild the indexes."
        )
    return distances


def clean_text(text: str) -> str:
    return " ".join(text.split())
