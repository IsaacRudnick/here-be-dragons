
import json
import os
from pathlib import Path

import numpy as np

from config import CATEGORIES
from src.storage import load_embeddings
from src.specter2 import get_paper_specter2
from src.tfidf import get_paper_tf_idf
from src.preprocessing import canonicalize_arxiv_id, get_category_rgb, get_primary_category


# ============================================================
# CONFIGURATION
# ============================================================

sample_path = Path(os.environ["TEMP"]) / "arxiv-smoke.jsonl"
artifact_path = Path(os.environ["TEMP"]) / "arxiv-artifacts-smoke"

# Change this to inspect another paper.
DOCUMENT_INDEX = 0

TOP_TFIDF_TERMS = 15


# ============================================================
# LOAD SAMPLE PAPERS
# ============================================================

papers = [
    json.loads(line)
    for line in sample_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
# Keep only the sample papers in the chosen categories; the build skips the others.
papers = [
    paper for paper in papers
    if get_primary_category(paper.get("categories")) in CATEGORIES
]

if not 0 <= DOCUMENT_INDEX < len(papers):
    raise IndexError("DOCUMENT_INDEX is outside the sample papers.")

store = load_embeddings(artifact_path)


try:
    paper = papers[DOCUMENT_INDEX]

    title = paper["title"]
    abstract = paper.get("abstract") or ""
    categories = paper.get("categories", "")

    arxiv_id = canonicalize_arxiv_id(paper.get("id") or paper.get("arxiv_id", ""))

    print("\n" + "=" * 90)
    print("ARXIV DOCUMENT - COMPLETE ARTIFACT INSPECTION")
    print("=" * 90)

    print(f"\nPaper: {DOCUMENT_INDEX + 1} of {len(papers)}")
    print("\nTITLE:")
    print(title)

    print("\nARXIV ID:")
    print(paper.get("arxiv_id", paper.get("id", "Not available")))

    print("\nABSTRACT:")
    print(abstract)

    print("\nORIGINAL CATEGORIES:")
    print(categories)

    expected_rgb = get_category_rgb(categories)

    print("\nEXPECTED CATEGORY RGB:")
    print(expected_rgb)


    # ========================================================
    # ORIGINAL SPECTER2 EMBEDDING
    # ========================================================

    paper_record = store.get_paper_record(arxiv_id)
    dense = paper_record.specter2_embedding

    print("\n" + "=" * 90)
    print("1. ORIGINAL SPECTER2 EMBEDDING")
    print("=" * 90)

    print("Shape:", dense.shape)
    print("First 10 values:", dense[:10])
    print("Vector norm:", np.linalg.norm(dense))


    # ========================================================
    # ORIGINAL TF-IDF REPRESENTATION
    # ========================================================

    sparse = paper_record.tfidf_vector

    print("\n" + "=" * 90)
    print("2. ORIGINAL TF-IDF REPRESENTATION")
    print("=" * 90)

    print("Shape:", sparse.shape)
    print("Nonzero terms:", sparse.nnz)

    feature_names = store.vectorizer.get_feature_names_out()

    if sparse.nnz:
        row_vector = sparse.tocsr()
        indices = row_vector.indices
        scores = row_vector.data

        top_indices = np.argsort(scores)[::-1][:TOP_TFIDF_TERMS]

        print(f"\nTOP {TOP_TFIDF_TERMS} TF-IDF TERMS:")

        for j in top_indices:
            word = feature_names[indices[j]]
            score = scores[j]
            print(f"  {word:<30} {score:.5f}")


    # ========================================================
    # DOCUMENT PROJECTION LOOKUPS
    # ========================================================

    row = paper_record.row_index

    print("\n" + "=" * 90)
    print("3. DOCUMENT PROJECTION LOOKUPS")
    print("=" * 90)

    print("Document row:", row)


    # ========================================================
    # SPECTER2 64D
    # ========================================================

    s64 = paper_record.specter2_incremental_pca

    print("\n" + "=" * 90)
    print("4. SPECTER2 - INCREMENTAL PCA (64D)")
    print("=" * 90)

    print("Shape:", s64.shape)
    print("First 10 values:", s64[:10])
    print("Vector norm:", np.linalg.norm(s64))


    # ========================================================
    # TF-IDF 64D
    # ========================================================

    t64 = paper_record.tfidf_truncated_svd

    print("\n" + "=" * 90)
    print("5. TF-IDF - TRUNCATED SVD (64D)")
    print("=" * 90)

    print("Shape:", t64.shape)
    print("First 10 values:", t64[:10])
    print("Vector norm:", np.linalg.norm(t64))


    # ========================================================
    # SPECTER2 UMAP
    # ========================================================

    s_plot = paper_record.specter2_umap

    print("\n" + "=" * 90)
    print("6. SPECTER2 - UMAP (2D + RGB)")
    print("=" * 90)

    print("Shape:", s_plot.shape)
    print("X:", s_plot[0])
    print("Y:", s_plot[1])
    print("RGB:", s_plot[2:])
    print("Complete [X, Y, R, G, B]:", s_plot)


    # ========================================================
    # TF-IDF UMAP
    # ========================================================

    t_plot = paper_record.tfidf_umap

    print("\n" + "=" * 90)
    print("7. TF-IDF - UMAP (2D + RGB)")
    print("=" * 90)

    print("Shape:", t_plot.shape)
    print("X:", t_plot[0])
    print("Y:", t_plot[1])
    print("RGB:", t_plot[2:])
    print("Complete [X, Y, R, G, B]:", t_plot)


    # ========================================================
    # STORED CATEGORY COLOR
    # ========================================================

    stored_rgb = paper_record.category_rgb

    print("\n" + "=" * 90)
    print("8. CATEGORY COLOR VERIFICATION")
    print("=" * 90)

    print("Original category:", categories)
    print("Expected RGB:", expected_rgb)
    print("Stored RGB:", stored_rgb)
    print("SPECTER2 RGB:", s_plot[2:])
    print("TF-IDF RGB:", t_plot[2:])


    # ========================================================
    # VALIDATION
    # ========================================================

    print("\n" + "=" * 90)
    print("9. VALIDATION")
    print("=" * 90)

    checks = {
        "SPECTER2 original embedding exists": dense.size > 0,
        "TF-IDF original representation exists": sparse.shape[0] == 1,
        "SPECTER2 64D shape": s64.shape == (64,),
        "TF-IDF 64D shape": t64.shape == (64,),
        "SPECTER2 UMAP shape": s_plot.shape == (5,),
        "TF-IDF UMAP shape": t_plot.shape == (5,),
        "SPECTER2 UMAP finite": np.isfinite(s_plot).all(),
        "TF-IDF UMAP finite": np.isfinite(t_plot).all(),
        "SPECTER2 RGB matches category": np.allclose(
            s_plot[2:], expected_rgb
        ),
        "TF-IDF RGB matches category": np.allclose(
            t_plot[2:], expected_rgb
        ),
        "Stored RGB matches category": np.allclose(
            stored_rgb, expected_rgb
        ),
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    print("\n" + "=" * 90)

    if all(checks.values()):
        print("ALL DOCUMENT ARTIFACT CHECKS PASSED")
    else:
        print("SOME DOCUMENT ARTIFACT CHECKS FAILED")

    print("=" * 90)


finally:
    store.close()
    print("\nEmbedding storage closed.")
