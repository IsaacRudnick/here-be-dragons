
import json
import os
from pathlib import Path

from config import CATEGORIES
from src.preprocessing import get_primary_category
from src.storage import load_embeddings
from src.specter2 import get_paper_specter2
from src.tfidf import get_paper_tf_idf, transform_new_document

# Find the sample paper and saved artifacts
sample_path = Path(os.environ["TEMP"]) / "arxiv-smoke.jsonl"
artifact_path = Path(os.environ["TEMP"]) / "arxiv-artifacts-smoke"

# Use the first sample paper in the chosen categories; the build skips the others.
paper = next(
    record
    for record in map(json.loads, sample_path.read_text(encoding="utf-8").splitlines())
    if get_primary_category(record.get("categories")) in CATEGORIES
)

# Load saved embeddings
store = load_embeddings(artifact_path)

try:
    # Retrieve SPECTER2 embedding
    dense = get_paper_specter2(
        paper["id"],
        store
    )

    # Retrieve TF-IDF embedding
    sparse = get_paper_tf_idf(
        paper["id"],
        store
    )

    # Transform a new document
    new_sparse = transform_new_document(
        "A new title",
        "A new abstract",
        store
    )

    # Verify the results
    assert dense.shape == (store.embeddings.shape[1],)
    assert sparse.shape == (1, store.tfidf_matrix.shape[1])
    assert sparse.nnz > 0
    assert new_sparse.shape == (1, store.tfidf_matrix.shape[1])

    print("\nLookup checks passed!")
    print("SPECTER2 dimensions:", dense.shape)
    print("TF-IDF dimensions:", sparse.shape)
    print("Nonzero TF-IDF values:", sparse.nnz)
    print("New document dimensions:", new_sparse.shape)

finally:
    store.close()
    print("Storage successfully closed.")
