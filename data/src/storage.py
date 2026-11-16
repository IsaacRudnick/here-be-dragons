"""Artifact loading and document-string keyed vector lookup."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from config import ARTIFACTS_DIR
from .preprocessing import canonicalize_arxiv_id, make_tfidf_text


@dataclass(frozen=True)
class PaperArtifactRecord:
    arxiv_id: str
    title: str
    abstract: str
    category: str
    row_index: int
    specter2_embedding: np.ndarray
    tfidf_vector: csr_matrix
    category_rgb: np.ndarray
    specter2_incremental_pca: np.ndarray
    tfidf_truncated_svd: np.ndarray
    specter2_umap: np.ndarray
    tfidf_umap: np.ndarray


@dataclass
class EmbeddingStore:
    """Loaded vector artifacts with a SQLite-backed document-to-row index."""

    directory: Path
    embeddings: np.ndarray
    tfidf_matrix: csr_matrix
    vectorizer: TfidfVectorizer
    _connection: sqlite3.Connection
    specter2_64: np.ndarray | None = None
    tfidf_64: np.ndarray | None = None
    specter2_umap: np.ndarray | None = None
    tfidf_umap: np.ndarray | None = None
    category_rgb: np.ndarray | None = None
    _closed: bool = field(default=False, init=False, repr=False)

    def row_for_arxiv_id(self, arxiv_id: str) -> int:
        canonical_id = canonicalize_arxiv_id(arxiv_id)
        row = self._connection.execute(
            "SELECT row_index FROM documents WHERE arxiv_id = ?", (canonical_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"ArXiv ID not found in precomputed artifacts: {canonical_id!r}")
        return int(row[0])

    def get_paper_specter2(self, arxiv_id: str) -> np.ndarray:
        return np.asarray(self.embeddings[self.row_for_arxiv_id(arxiv_id)])

    def get_paper_tf_idf(self, arxiv_id: str) -> csr_matrix:
        return self.tfidf_matrix.getrow(self.row_for_arxiv_id(arxiv_id))

    def transform_new_document(self, title: str, abstract: str) -> csr_matrix:
        return self.vectorizer.transform([make_tfidf_text(title, abstract)]).tocsr()

    def _get_projection_row(self, array: np.ndarray | None, name: str, arxiv_id: str) -> np.ndarray:
        if array is None:
            raise FileNotFoundError(
                f"The {name} artifact is not available; run `python -m src projections` first."
            )
        return np.asarray(array[self.row_for_arxiv_id(arxiv_id)])

    def get_specter2_64(self, arxiv_id: str) -> np.ndarray:
        return self._get_projection_row(self.specter2_64, "specter2_64", arxiv_id)

    def get_tfidf_truncated(self, arxiv_id: str) -> np.ndarray:
        return self._get_projection_row(self.tfidf_64, "tfidf_64", arxiv_id)

    def get_specter2_umap(self, arxiv_id: str) -> np.ndarray:
        return self._get_projection_row(self.specter2_umap, "specter2_umap", arxiv_id)

    def get_tfidf_umap(self, arxiv_id: str) -> np.ndarray:
        return self._get_projection_row(self.tfidf_umap, "tfidf_umap", arxiv_id)

    def get_paper_record(self, arxiv_id: str) -> PaperArtifactRecord:
        canonical_id = canonicalize_arxiv_id(arxiv_id)
        row = self._connection.execute(
            "SELECT arxiv_id, row_index, title, abstract, categories "
            "FROM documents WHERE arxiv_id = ?",
            (canonical_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"ArXiv ID not found in precomputed artifacts: {canonical_id!r}")
        if any(
            projection is None
            for projection in (
                self.specter2_64,
                self.tfidf_64,
                self.specter2_umap,
                self.tfidf_umap,
                self.category_rgb,
            )
        ):
            raise FileNotFoundError(
                "Complete paper records require generated 64D and UMAP artifacts; "
                "run `python -m src projections` first."
            )

        stored_id, row_index, title, abstract, category = row
        row_index = int(row_index)
        return PaperArtifactRecord(
            arxiv_id=stored_id,
            title=title,
            abstract=abstract,
            category=category,
            row_index=row_index,
            specter2_embedding=np.asarray(self.embeddings[row_index]),
            tfidf_vector=self.tfidf_matrix.getrow(row_index),
            category_rgb=np.asarray(self.category_rgb[row_index]),
            specter2_incremental_pca=np.asarray(self.specter2_64[row_index]),
            tfidf_truncated_svd=np.asarray(self.tfidf_64[row_index]),
            specter2_umap=np.asarray(self.specter2_umap[row_index]),
            tfidf_umap=np.asarray(self.tfidf_umap[row_index]),
        )

    def close(self) -> None:
        global _DEFAULT_STORE
        if self._closed:
            return
        self._connection.close()
        mapped_file = getattr(self.embeddings, "_mmap", None)
        if mapped_file is not None:
            mapped_file.close()
        for projection in (
            self.specter2_64,
            self.tfidf_64,
            self.specter2_umap,
            self.tfidf_umap,
            self.category_rgb,
        ):
            mapped_file = getattr(projection, "_mmap", None)
            if mapped_file is not None:
                mapped_file.close()
        self._closed = True
        if _DEFAULT_STORE is self:
            _DEFAULT_STORE = None


_DEFAULT_STORE: EmbeddingStore | None = None


def load_embeddings(artifacts_dir: str | Path = ARTIFACTS_DIR) -> EmbeddingStore:
    """Load vectors and the fitted vectorizer without preprocessing or inference."""
    global _DEFAULT_STORE
    directory = Path(artifacts_dir)
    required = (
        "manifest.json", "documents.sqlite3", "specter2_embeddings.npy",
        "tfidf_matrix.npz", "vectorizer.joblib", "vocabulary.json", "idf_weights.npy",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing artifacts in {directory}: {', '.join(missing)}")

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported artifact schema version: {manifest.get('schema_version')!r}")
    embeddings = np.load(directory / "specter2_embeddings.npy", mmap_mode="r")
    tfidf_matrix = load_npz(directory / "tfidf_matrix.npz").tocsr()
    vectorizer = joblib.load(directory / "vectorizer.joblib")
    with (directory / "vocabulary.json").open("r", encoding="utf-8") as source:
        vocabulary = json.load(source)
    idf_weights = np.load(directory / "idf_weights.npy", mmap_mode="r")
    if not isinstance(vectorizer, TfidfVectorizer):
        raise ValueError("Saved vectorizer is not a scikit-learn TfidfVectorizer")
    if vectorizer.norm != "l2" or vectorizer.dtype != np.float32:
        raise ValueError("Saved TF-IDF vectorizer configuration is incompatible with this project")

    # A web server may call lookups from worker threads. The store only reads, so sharing is safe.
    connection = sqlite3.connect(directory / "documents.sqlite3", check_same_thread=False)
    document_info = list(connection.execute("PRAGMA table_info(documents)"))
    document_columns = {row[1] for row in document_info}
    required_document_columns = {
        "row_index", "arxiv_id", "title", "abstract",
        "first_submitted", "categories",
    }
    if not required_document_columns.issubset(document_columns):
        connection.close()
        mapped_file = getattr(embeddings, "_mmap", None)
        if mapped_file is not None:
            mapped_file.close()
        raise ValueError(
            "Document index does not match the current schema; rebuild base artifacts "
            "with `python -m src build`."
        )
    primary_key = [row[1] for row in document_info if row[5] > 0]
    if primary_key != ["arxiv_id"]:
        connection.close()
        raise ValueError("The documents table must use arxiv_id as its primary key")
    document_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    expected_count = int(manifest["document_count"])
    if document_count != expected_count:
        connection.close()
        raise ValueError(f"Index has {document_count} documents; manifest expects {expected_count}")
    if embeddings.ndim != 2 or embeddings.shape[0] != expected_count:
        connection.close()
        raise ValueError("SPECTER2 array row count or dimensions do not match the manifest")
    if embeddings.shape[1] != int(manifest["embedding_dimension"]):
        connection.close()
        raise ValueError("SPECTER2 embedding dimension does not match the manifest")
    if tfidf_matrix.shape[0] != expected_count:
        connection.close()
        raise ValueError("TF-IDF matrix row count does not match the manifest")
    if tfidf_matrix.shape[1] != len(vocabulary) or len(idf_weights) != len(vocabulary):
        connection.close()
        raise ValueError("TF-IDF vocabulary, IDF weights, and matrix dimensions disagree")
    if vectorizer.vocabulary_ != vocabulary:
        connection.close()
        raise ValueError("Saved vectorizer vocabulary does not match vocabulary.json")
    if not np.array_equal(vectorizer.idf_, idf_weights):
        connection.close()
        raise ValueError("Saved vectorizer IDF values do not match idf_weights.npy")

    projection_files = {
        "specter2_64": ("specter2_64.npy", (expected_count, 64)),
        "tfidf_64": ("tfidf_64.npy", (expected_count, 64)),
        "specter2_umap": ("specter2_umap.npy", (expected_count, 5)),
        "tfidf_umap": ("tfidf_umap.npy", (expected_count, 5)),
        "category_rgb": ("category_rgb.npy", (expected_count, 3)),
    }
    projection_arrays: dict[str, np.ndarray | None] = {}
    present_projection_files = [(directory / name).is_file() for name, _ in projection_files.values()]
    if any(present_projection_files) and not all(present_projection_files):
        connection.close()
        raise ValueError("Projection artifacts are incomplete; rerun `python -m src projections`")
    if all(present_projection_files):
        if "projections" not in manifest:
            connection.close()
            raise ValueError("Projection files exist but the manifest has no projection metadata")
        for name, (filename, expected_shape) in projection_files.items():
            array = np.load(directory / filename, mmap_mode="r")
            if array.shape != expected_shape:
                connection.close()
                raise ValueError(f"{filename} has shape {array.shape}; expected {expected_shape}")
            projection_arrays[name] = array
    else:
        projection_arrays = {name: None for name in projection_files}
    row_bounds = connection.execute(
        "SELECT MIN(row_index), MAX(row_index) FROM documents"
    ).fetchone()
    if row_bounds != (0, expected_count - 1):
        connection.close()
        raise ValueError("Document row indexes are not contiguous from zero")

    store = EmbeddingStore(
        directory,
        embeddings,
        tfidf_matrix,
        vectorizer,
        connection,
        specter2_64=projection_arrays["specter2_64"],
        tfidf_64=projection_arrays["tfidf_64"],
        specter2_umap=projection_arrays["specter2_umap"],
        tfidf_umap=projection_arrays["tfidf_umap"],
        category_rgb=projection_arrays["category_rgb"],
    )
    _DEFAULT_STORE = store
    return store


def get_default_store() -> EmbeddingStore:
    if _DEFAULT_STORE is None:
        return load_embeddings()
    return _DEFAULT_STORE