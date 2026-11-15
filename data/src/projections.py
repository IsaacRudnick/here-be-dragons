"""Offline dimensionality reduction and UMAP artifact generation."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import IncrementalPCA, TruncatedSVD
from tqdm import tqdm

from config import ARTIFACTS_DIR
from .preprocessing import get_category_rgb
from .storage import load_embeddings

_COMPONENTS = 64


def _batch_slices(count: int, batch_size: int, minimum: int = _COMPONENTS):
    if batch_size < minimum:
        raise ValueError(f"batch_size must be at least {minimum}")
    start = 0
    while start < count:
        end = min(start + batch_size, count)
        if count - end and count - end < minimum:
            end = count
        yield slice(start, end)
        start = end


def _fit_specter2_pca(embeddings: np.ndarray, output_dir: Path, batch_size: int):
    if embeddings.shape[0] < _COMPONENTS or embeddings.shape[1] < _COMPONENTS:
        raise ValueError("At least 64 documents and 64 SPECTER2 features are required")
    reducer = IncrementalPCA(n_components=_COMPONENTS, batch_size=batch_size)
    slices = list(_batch_slices(embeddings.shape[0], batch_size))
    for rows in tqdm(slices, desc="Fitting SPECTER2 PCA", unit="batches"):
        reducer.partial_fit(embeddings[rows])

    output = np.lib.format.open_memmap(
        output_dir / "specter2_64.npy",
        mode="w+",
        dtype=np.float32,
        shape=(embeddings.shape[0], _COMPONENTS),
    )
    for rows in tqdm(slices, desc="Transforming SPECTER2 PCA", unit="batches"):
        output[rows] = reducer.transform(embeddings[rows]).astype(np.float32, copy=False)
    output.flush()
    del output
    joblib.dump(reducer, output_dir / "specter2_incremental_pca.joblib")


def _fit_tfidf_svd(matrix, output_dir: Path, batch_size: int, random_state: int):
    if min(matrix.shape) < _COMPONENTS:
        raise ValueError("TF-IDF needs at least 64 documents and 64 vocabulary features")
    reducer = TruncatedSVD(n_components=_COMPONENTS, n_iter=7, random_state=random_state)
    reducer.fit(matrix)
    output = np.lib.format.open_memmap(
        output_dir / "tfidf_64.npy",
        mode="w+",
        dtype=np.float32,
        shape=(matrix.shape[0], _COMPONENTS),
    )
    slices = list(_batch_slices(matrix.shape[0], batch_size, minimum=1))
    for rows in tqdm(slices, desc="Transforming TF-IDF SVD", unit="batches"):
        output[rows] = reducer.transform(matrix[rows]).astype(np.float32, copy=False)
    output.flush()
    del output
    joblib.dump(reducer, output_dir / "tfidf_truncated_svd.joblib")


def _fit_umap(
    vectors: np.ndarray,
    colors: np.ndarray,
    output_path: Path,
    model_path: Path,
    fit_sample_size: int,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
    batch_size: int,
) -> None:
    import umap

    count = vectors.shape[0]
    sample_count = min(count, fit_sample_size)
    if sample_count < 3:
        raise ValueError("At least 3 documents are required to fit UMAP")
    if fit_sample_size < 3:
        raise ValueError("umap_fit_sample_size must be at least 3")
    if n_neighbors < 2:
        raise ValueError("umap_n_neighbors must be at least 2")
    if not 0 <= min_dist <= 1:
        raise ValueError("umap_min_dist must be between 0 and 1")

    if sample_count == count:
        sample_rows = np.arange(count)
    else:
        sample_rows = np.sort(
            np.random.default_rng(random_state).choice(count, sample_count, replace=False)
        )
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, sample_count - 1),
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
        transform_seed=random_state,
        n_jobs=1,
        compatibility_layout=True,
    )
    reducer.fit(vectors[sample_rows])

    output = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=(count, 5)
    )
    slices = list(_batch_slices(count, batch_size, minimum=1))
    for rows in tqdm(slices, desc=f"Transforming {output_path.stem}", unit="batches"):
        positions = reducer.transform(vectors[rows]).astype(np.float32, copy=False)
        output[rows, :2] = positions
        output[rows, 2:] = colors[rows]
    output.flush()
    del output
    joblib.dump(reducer, model_path)


def make_projections(
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    projection_batch_size: int = 4096,
    umap_fit_sample_size: int = 100_000,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 0.1,
    random_state: int = 42,
) -> Path:
    """Build and save 64D vectors and category-colored 2D UMAP artifacts."""
    artifacts_dir = Path(artifacts_dir)
    if projection_batch_size < _COMPONENTS:
        raise ValueError(f"projection_batch_size must be at least {_COMPONENTS}")

    store = load_embeddings(artifacts_dir)
    try:
        count = store.embeddings.shape[0]
        with tempfile.TemporaryDirectory(prefix=".projections-", dir=artifacts_dir) as temporary_dir:
            stage = Path(temporary_dir)
            connection = sqlite3.connect(artifacts_dir / "documents.sqlite3")
            try:
                categories = [
                    row[0] for row in connection.execute(
                        "SELECT categories FROM documents ORDER BY row_index"
                    )
                ]
            finally:
                connection.close()
            if len(categories) != count:
                raise ValueError("Category metadata row count does not match vector artifacts")
            colors = np.asarray([get_category_rgb(value) for value in categories], dtype=np.float32)
            np.save(stage / "category_rgb.npy", colors)

            _fit_specter2_pca(store.embeddings, stage, projection_batch_size)
            _fit_tfidf_svd(store.tfidf_matrix, stage, projection_batch_size, random_state)
            specter2_64 = np.load(stage / "specter2_64.npy", mmap_mode="r")
            tfidf_64 = np.load(stage / "tfidf_64.npy", mmap_mode="r")
            colors = np.load(stage / "category_rgb.npy", mmap_mode="r")
            _fit_umap(
                specter2_64, colors, stage / "specter2_umap.npy",
                stage / "specter2_umap_model.joblib", umap_fit_sample_size,
                umap_n_neighbors, umap_min_dist, random_state, projection_batch_size,
            )
            _fit_umap(
                tfidf_64, colors, stage / "tfidf_umap.npy",
                stage / "tfidf_umap_model.joblib", umap_fit_sample_size,
                umap_n_neighbors, umap_min_dist, random_state, projection_batch_size,
            )
            del specter2_64, tfidf_64, colors

            manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["projections"] = {
                "schema_version": 1,
                "components": 64,
                "specter2_reducer": "IncrementalPCA",
                "tfidf_reducer": "TruncatedSVD",
                "umap_dimensions": 2,
                "umap_fit_sample_size": min(count, umap_fit_sample_size),
                "umap_n_neighbors": min(umap_n_neighbors, min(count, umap_fit_sample_size) - 1),
                "umap_min_dist": umap_min_dist,
                "random_state": random_state,
                "category_color_source": "primary listed ArXiv category family",
                "category_rgb_range": [0.0, 1.0],
            }
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            store.close()
            artifact_names = (
                "specter2_64.npy", "tfidf_64.npy", "category_rgb.npy",
                "specter2_umap.npy", "tfidf_umap.npy", "specter2_incremental_pca.joblib",
                "tfidf_truncated_svd.joblib", "specter2_umap_model.joblib",
                "tfidf_umap_model.joblib", "manifest.json",
            )
            for name in artifact_names:
                os.replace(stage / name, artifacts_dir / name)
    finally:
        store.close()
    return artifacts_dir