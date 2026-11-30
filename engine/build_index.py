"""Build the density index for SPECTER2 and for TF-IDF.

Search uses an exact flat index, built in memory when the server starts.
This command only stores, for each paper, the distance to its 10th nearest
other paper. That distance is how crowded the area around the paper is.
Estimating it for every paper uses an approximate FAISS index.

Run from the repository root:

    python -m engine.build_index
"""

from __future__ import annotations

import gc
import logging
import os

import faiss
import numpy as np

from .config import (
    DENSITY_NEIGHBOR,
    DENSITY_SEARCH_EXTRA,
    INDEX_BATCH,
    INDEX_DIR,
    IVF_NLIST,
    IVF_NPROBE,
    IVF_TRAIN_SIZE,
    METHODS,
    SEED,
)
from .corpus import connect_documents, load_vectors, tenth_distance_path

logger = logging.getLogger("engine")


def tenth_neighbor_distances(vectors: np.ndarray) -> np.ndarray:
    """Approximate L2 distance from each row to its 10th nearest other row."""
    paper_count, dimension = vectors.shape
    nlist = min(IVF_NLIST, max(1, paper_count // 40))
    train_size = min(paper_count, max(nlist * 40, min(IVF_TRAIN_SIZE, paper_count)))
    logger.info(
        "Training an IVF index: %s papers, %s lists, %s training rows",
        paper_count,
        nlist,
        train_size,
    )

    sample_rows = np.random.default_rng(SEED).choice(paper_count, size=train_size, replace=False)
    sample = np.array(vectors[np.sort(sample_rows)], dtype=np.float32)
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
    index.train(sample)
    del sample

    logger.info("Adding papers to the IVF index")
    for start in range(0, paper_count, INDEX_BATCH):
        index.add(np.array(vectors[start : start + INDEX_BATCH], dtype=np.float32))
    index.nprobe = min(IVF_NPROBE, nlist)

    neighbor_slots = DENSITY_NEIGHBOR + DENSITY_SEARCH_EXTRA
    distances = np.empty(paper_count, dtype=np.float32)
    logger.info("Measuring the distance to neighbor %s", DENSITY_NEIGHBOR)
    for start in range(0, paper_count, INDEX_BATCH):
        end = min(start + INDEX_BATCH, paper_count)
        found_distances, found_rows = index.search(
            np.array(vectors[start:end], dtype=np.float32),
            neighbor_slots,
        )
        found_distances = found_distances.astype(np.float64, copy=True)
        row_ids = np.arange(start, end, dtype=np.int64)[:, None]
        found_distances[found_rows == row_ids] = np.inf
        found_distances[found_rows < 0] = np.inf
        squared = np.partition(found_distances, DENSITY_NEIGHBOR - 1, axis=1)[:, DENSITY_NEIGHBOR - 1]
        squared = np.where(np.isfinite(squared), squared, 0.0)
        distances[start:end] = np.sqrt(np.maximum(squared, 0.0)).astype(np.float32)
        logger.info("Measured %s / %s papers", end, paper_count)

    del index
    gc.collect()
    return distances


def build() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(os.cpu_count() or 4)
    connection = connect_documents()
    try:
        paper_count = int(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        bounds = connection.execute("SELECT MIN(row_index), MAX(row_index) FROM documents").fetchone()
    finally:
        connection.close()
    if paper_count == 0 or bounds != (0, paper_count - 1):
        raise ValueError(f"The paper table row indexes are not 0..{paper_count - 1} (bounds are {bounds})")

    for method in METHODS:
        vectors = load_vectors(method)
        if vectors.shape[0] != paper_count:
            raise ValueError(
                f"{method} has {vectors.shape[0]} rows; the paper table has {paper_count}"
            )
        logger.info("Building the %s density index", method)
        distances = tenth_neighbor_distances(vectors)
        path = tenth_distance_path(method)
        np.save(path, distances)
        logger.info(
            "Wrote %s (median distance %.4f)",
            path,
            float(np.median(distances)),
        )
        del vectors
        del distances
        gc.collect()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build()


if __name__ == "__main__":
    main()
