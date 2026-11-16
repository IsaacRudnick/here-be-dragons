"""Corpus-wide TF-IDF fitting, persistence, and precomputed lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from .storage import EmbeddingStore, get_default_store


def make_tf_idf(
    documents: Sequence[str],
    output_dir: str | Path | None = None,
) -> tuple[csr_matrix, dict[str, int], np.ndarray]:
    """Fit one full-corpus vectorizer and optionally save its reusable artifacts."""
    vectorizer = TfidfVectorizer(dtype=np.float32)
    vectors = vectorizer.fit_transform(documents).tocsr()
    vocabulary = dict(vectorizer.vocabulary_)
    idf_weights = vectorizer.idf_.astype(np.float32, copy=False)

    if output_dir is not None:
        import json
        import joblib

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_npz(output_dir / "tfidf_matrix.npz", vectors, compressed=True)
        np.save(output_dir / "idf_weights.npy", idf_weights)
        (output_dir / "vocabulary.json").write_text(
            json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8"
        )
        joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
    return vectors, vocabulary, idf_weights


def get_paper_tf_idf(
    arxiv_id: str,
    store: EmbeddingStore | None = None,
) -> csr_matrix:
    """Retrieve a stored sparse row without refitting or transforming the corpus."""
    return (store or get_default_store()).get_paper_tf_idf(arxiv_id)


def transform_new_document(
    title: str,
    abstract: str,
    store: EmbeddingStore | None = None,
) -> csr_matrix:
    """Transform a new paper in the fitted corpus vocabulary."""
    return (store or get_default_store()).transform_new_document(title, abstract)


def get_tfidf_truncated(
    arxiv_id: str,
    store: EmbeddingStore | None = None,
) -> np.ndarray:
    """Retrieve a precomputed 64-dimensional TruncatedSVD TF-IDF vector."""
    return (store or get_default_store()).get_tfidf_truncated(arxiv_id)


def get_tfidf_umap(
    arxiv_id: str,
    store: EmbeddingStore | None = None,
) -> np.ndarray:
    """Retrieve saved [x, y, red, green, blue] TF-IDF plot data."""
    return (store or get_default_store()).get_tfidf_umap(arxiv_id)