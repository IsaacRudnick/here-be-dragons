"""Search-query encoding into the 64D vectors that the engine searches."""

from __future__ import annotations

import joblib
import numpy as np

from config import ARTIFACTS_DIR
from .preprocessing import make_tfidf_text
from .specter2 import make_paper_to_specter2

_PCA = None
_VECTORIZER = None
_SVD = None


def _load_reducers():
    global _PCA, _VECTORIZER, _SVD
    if _PCA is None:
        _PCA = joblib.load(ARTIFACTS_DIR / "specter2_incremental_pca.joblib")
        _VECTORIZER = joblib.load(ARTIFACTS_DIR / "vectorizer.joblib")
        _SVD = joblib.load(ARTIFACTS_DIR / "tfidf_truncated_svd.joblib")
    return _PCA, _VECTORIZER, _SVD


def encode_query(text: str, method: str) -> np.ndarray:
    """Return a query's float32 64D vector, made with the same models as the paper vectors."""
    pca, vectorizer, svd = _load_reducers()
    if method == "specter2":
        # The query takes the title position, with an empty abstract.
        # TODO: compare the allenai/specter2_adhoc_query adapter with allenai/specter2 on a few test queries.
        vector = pca.transform(make_paper_to_specter2(text, "")[np.newaxis, :])
    elif method == "tfidf":
        vector = svd.transform(vectorizer.transform([make_tfidf_text(text, "")]))
    else:
        raise ValueError(f"method must be 'specter2' or 'tfidf', not {method!r}")
    return vector[0].astype(np.float32)
