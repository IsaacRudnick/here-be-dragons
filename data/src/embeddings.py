"""End-to-end corpus preprocessing and precomputed artifact generation."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterator

from config import ARTIFACTS_DIR, CATEGORIES, DATASET_PATH, DATE_CUTOFF, SPECTER2_MAX_LENGTH
from .preprocessing import Paper, iter_arxiv_papers, make_tfidf_text
from .specter2 import encode_papers_to_npy
from .tfidf import make_tf_idf


@dataclass(frozen=True)
class ArtifactPaths:
    directory: Path
    document_count: int
    embedding_dimension: int


def _papers_from_database(connection: sqlite3.Connection) -> Iterator[Paper]:
    cursor = connection.execute(
        "SELECT arxiv_id, title, abstract, first_submitted, categories "
        "FROM documents ORDER BY row_index"
    )
    for arxiv_id, title, abstract, submitted, categories in cursor:
        yield Paper(arxiv_id, title, abstract, date.fromisoformat(submitted), categories)


def make_embeddings(
    dataset_path: str | Path = DATASET_PATH,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    batch_size: int = 32,
    device: str | None = None,
    max_length: int = SPECTER2_MAX_LENGTH,
    categories: list[str] | None = CATEGORIES,
) -> ArtifactPaths:
    """Build aligned SPECTER2 and TF-IDF artifacts for the filtered corpus."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cutoff = date.fromisoformat(DATE_CUTOFF)

    with tempfile.TemporaryDirectory(prefix=".building-", dir=artifacts_dir) as temporary_dir:
        stage = Path(temporary_dir)
        database_path = stage / "documents.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute(
                """CREATE TABLE candidates (
                    arxiv_id TEXT PRIMARY KEY,
                    source_order INTEGER NOT NULL,
                    selected_line INTEGER NOT NULL,
                    version_number INTEGER NOT NULL,
                    latest_version_timestamp REAL NOT NULL,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    first_submitted TEXT NOT NULL,
                    categories TEXT NOT NULL
                )"""
            )
            for paper in iter_arxiv_papers(dataset_path, cutoff, categories):
                connection.execute(
                    """INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(arxiv_id) DO UPDATE SET
                        selected_line = excluded.selected_line,
                        version_number = excluded.version_number,
                        latest_version_timestamp = excluded.latest_version_timestamp,
                        title = excluded.title,
                        abstract = excluded.abstract,
                        first_submitted = excluded.first_submitted,
                        categories = excluded.categories
                    WHERE excluded.version_number > candidates.version_number
                       OR (excluded.version_number = candidates.version_number
                           AND excluded.latest_version_timestamp > candidates.latest_version_timestamp)
                       OR (excluded.version_number = candidates.version_number
                           AND excluded.latest_version_timestamp = candidates.latest_version_timestamp
                           AND excluded.selected_line > candidates.selected_line)""",
                    (
                        paper.arxiv_id,
                        paper.source_line,
                        paper.source_line,
                        paper.version_number,
                        paper.latest_version_timestamp,
                        paper.title,
                        paper.abstract,
                        paper.first_submitted.isoformat(),
                        paper.categories,
                    ),
                )

            count = int(connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0])
            connection.commit()
            if count == 0:
                raise ValueError("No valid papers were found on or before the cutoff date")

            connection.execute(
                """CREATE TABLE documents (
                    arxiv_id TEXT PRIMARY KEY,
                    row_index INTEGER NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    first_submitted TEXT NOT NULL,
                    categories TEXT NOT NULL
                )"""
            )
            selected_records = connection.execute(
                """SELECT arxiv_id, title, abstract, first_submitted, categories
                FROM candidates ORDER BY source_order"""
            )
            for row_index, record in enumerate(selected_records):
                connection.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                    (record[0], row_index, *record[1:]),
                )
            connection.execute("DROP TABLE candidates")
            connection.commit()

            # sklearn's full-corpus fit needs all document strings at once.
            # TF-IDF runs before SPECTER2, so a TF-IDF failure cannot discard finished GPU work.
            documents = [
                make_tfidf_text(title, abstract)
                for title, abstract in connection.execute(
                    "SELECT title, abstract FROM documents ORDER BY row_index"
                )
            ]
            tfidf_matrix, vocabulary, idf_weights = make_tf_idf(documents, output_dir=stage)
            if tfidf_matrix.shape[0] != count or len(vocabulary) != len(idf_weights):
                raise ValueError("Generated TF-IDF artifacts failed row or vocabulary validation")
            dimension = encode_papers_to_npy(
                _papers_from_database(connection),
                count=count,
                output_path=stage / "specter2_embeddings.npy",
                batch_size=batch_size,
                max_length=max_length,
                device=device,
            )
        finally:
            connection.close()

        manifest = {
            "schema_version": 1,
            "document_count": count,
            "embedding_dimension": dimension,
            "primary_key": "canonical versionless arxiv_id",
            "duplicate_policy": "highest version number, latest version timestamp, then later source line",
            "tfidf_document_text": "title + ' ' + abstract",
            "date_cutoff_inclusive": cutoff.isoformat(),
            "submission_date_field": "versions[0].created",
            "row_order": "first source occurrence of each canonical ArXiv ID",
            "specter2_base_model": "allenai/specter2_base",
            "specter2_adapter": "allenai/specter2",
            "specter2_pooling": "last_hidden_state[:, 0, :] (CLS)",
            "specter2_max_length": max_length,
            "specter2_l2_normalized": False,
            "tfidf_dtype": "float32",
            "tfidf_l2_normalized": True,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        artifact_names = (
            "documents.sqlite3", "specter2_embeddings.npy", "tfidf_matrix.npz",
            "vectorizer.joblib", "vocabulary.json", "idf_weights.npy", "manifest.json",
        )
        for name in artifact_names:
            os.replace(stage / name, artifacts_dir / name)

    return ArtifactPaths(artifacts_dir, count, dimension)