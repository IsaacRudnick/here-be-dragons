"""Run a search without the web server."""

from __future__ import annotations

import json
import logging
import sys
import threading

import faiss
import numpy as np
from dotenv import load_dotenv

from .config import (
    DATA_DIR,
    ENGINE_DIR,
    EXAMPLE_RESPONSE_PATH,
    GAP_COUNT,
    GAP_POOL,
    IN_GAP_FACTOR,
    INDEX_BATCH,
    MAX_PAPER_JACCARD,
    METHODS,
    NEIGHBOR_COUNT,
    PAPERS_PER_GAP,
    QUERY_PAPER_COUNT,
    REPO_ROOT,
    WRITEUPS_PATH,
)
from .corpus import (
    clean_text,
    connect_documents,
    load_paper_ids,
    load_tenth_distances,
    load_vectors,
)
from .gaps import pairwise_l2, pick_diverse, pick_gaps, score_midpoints, select_pairs
from .llm import (
    WriteupStore,
    abstract_is_in_gap,
    cache_key,
    deepseek_api_key,
    generate_writeup,
    placeholder_writeup,
)

logger = logging.getLogger("engine")

_ENCODE_QUERY = None
_PLACEHOLDER_WARNING_SENT = False


def load_env() -> None:
    load_dotenv(ENGINE_DIR / ".env")
    load_dotenv(REPO_ROOT / ".env")


def encode_query(text: str, method: str) -> np.ndarray:
    """Call the data part's encoder so a query uses the same vector space as the papers."""
    global _ENCODE_QUERY
    if _ENCODE_QUERY is None:
        data_dir = str(DATA_DIR)
        if data_dir not in sys.path:
            sys.path.insert(0, data_dir)
        from src.query import encode_query as data_encode_query

        _ENCODE_QUERY = data_encode_query
    vector = np.asarray(_ENCODE_QUERY(text, method), dtype=np.float32).reshape(-1)
    if vector.shape != (64,):
        raise ValueError(f"encode_query returned shape {vector.shape}, expected (64,)")
    return vector


def _flat_index(vectors: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatL2(vectors.shape[1])
    for start in range(0, vectors.shape[0], INDEX_BATCH):
        batch = np.array(vectors[start : start + INDEX_BATCH], dtype=np.float32)
        index.add(batch)
    return index


class MethodIndex:
    def __init__(self, method: str, paper_count: int):
        logger.info("Loading %s vectors", method)
        self.method = method
        self.vectors = load_vectors(method)
        if self.vectors.shape[0] != paper_count:
            raise ValueError(
                f"{method} has {self.vectors.shape[0]} rows; the paper table has {paper_count}"
            )
        self.tenth = load_tenth_distances(method, paper_count)
        self.index = _flat_index(self.vectors)


class SearchEngine:
    def __init__(self):
        load_env()
        self._documents = connect_documents()
        self.ids = load_paper_ids(self._documents)
        self._methods = {method: MethodIndex(method, len(self.ids)) for method in METHODS}
        self._writeups = WriteupStore(WRITEUPS_PATH)
        self._lock = threading.Lock()

    def paper(self, arxiv_id: str) -> dict | None:
        row = self._documents.execute(
            "SELECT arxiv_id, title, abstract FROM documents WHERE arxiv_id = ?",
            (arxiv_id,),
        ).fetchone()
        if row is None:
            return None
        paper_id, title, abstract = row
        return {"id": paper_id, "title": clean_text(title), "abstract": abstract}

    def titles_for(self, paper_ids: list[str]) -> dict[str, str]:
        if not paper_ids:
            return {}
        marks = ",".join("?" for _ in paper_ids)
        rows = self._documents.execute(
            f"SELECT arxiv_id, title FROM documents WHERE arxiv_id IN ({marks})",
            paper_ids,
        ).fetchall()
        return {paper_id: clean_text(title) for paper_id, title in rows}

    def search(self, query: str, method: str) -> dict:
        query = query.strip()
        if not query:
            raise ValueError("The query is empty")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")

        with self._lock:
            return self._search_locked(query, method)

    def _search_locked(self, query: str, method: str) -> dict:
        space = self._methods[method]
        query_vector = encode_query(query, method)
        neighbor_count = min(NEIGHBOR_COUNT, len(self.ids))
        query_matrix = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        _, neighbor_rows = space.index.search(query_matrix, neighbor_count)
        neighbor_rows = neighbor_rows[0]
        neighbor_rows = neighbor_rows[neighbor_rows >= 0]
        neighbor_vectors = np.array(space.vectors[neighbor_rows], dtype=np.float32)
        distances = np.linalg.norm(neighbor_vectors - query_vector, axis=1)
        order = np.argsort(distances, kind="mergesort")
        neighbor_rows = neighbor_rows[order]
        neighbor_vectors = neighbor_vectors[order]
        query_radius = float(distances[order][-1])
        nearest_ids = [self.ids[int(row)] for row in neighbor_rows[:QUERY_PAPER_COUNT]]

        pair_distances = pairwise_l2(neighbor_vectors)
        pairs = select_pairs(pair_distances, space.tenth[neighbor_rows])
        if len(pairs) == 0 and len(neighbor_vectors) >= 2:
            fallback_count = min(GAP_COUNT, len(neighbor_vectors) - 1)
            pairs = np.array([[0, other] for other in range(1, fallback_count + 1)], dtype=np.int64)
        scores, midpoints, local_scales = score_midpoints(
            neighbor_vectors, space.tenth[neighbor_rows], query_vector, query_radius, pairs
        )
        pool = pick_gaps(scores, midpoints, local_scales, min(GAP_POOL, len(scores)))
        candidates = []
        for pair_index in pool:
            midpoint = midpoints[pair_index].astype(np.float32)
            rows = self._rows_around(space, midpoint)
            paper_ids = [self.ids[row] for row in rows]
            candidates.append((float(scores[pair_index]), midpoint, rows, set(paper_ids)))
        diverse = pick_diverse(
            [item[3] for item in candidates],
            [item[0] for item in candidates],
            GAP_COUNT,
            MAX_PAPER_JACCARD,
        )

        gaps = []
        for index in diverse:
            _score, midpoint, rows, _ids = candidates[index]
            gaps.append(self._gap(query, method, space, midpoint, rows))

        return {
            "query": query,
            "method": method,
            "nearest_papers": nearest_ids,
            "gaps": gaps,
        }

    def _rows_around(self, space: MethodIndex, midpoint: np.ndarray) -> list[int]:
        paper_count = min(PAPERS_PER_GAP, len(self.ids))
        midpoint_matrix = np.ascontiguousarray(midpoint, dtype=np.float32).reshape(1, -1)
        _, rows = space.index.search(midpoint_matrix, paper_count)
        return [int(row) for row in rows[0] if row >= 0]

    def _gap(
        self,
        query: str,
        method: str,
        space: MethodIndex,
        midpoint: np.ndarray,
        rows: list[int],
    ) -> dict:
        paper_ids = [self.ids[row] for row in rows]
        titles = self.titles_for(paper_ids)
        abstracts = self._abstracts_for(paper_ids)
        papers = [
            {"id": paper_id, "title": titles.get(paper_id, paper_id), "abstract": abstracts.get(paper_id, "")}
            for paper_id in paper_ids
        ]
        writeup = self._writeup_for(query, method, papers, midpoint, space.vectors[rows])
        return {
            "title": writeup["title"],
            "abstract": writeup["abstract"],
            "reason": writeup["reason"],
            "builds_on": writeup["builds_on"],
            "papers": [{"id": paper["id"], "title": paper["title"]} for paper in papers],
        }

    def _abstracts_for(self, paper_ids: list[str]) -> dict[str, str]:
        if not paper_ids:
            return {}
        marks = ",".join("?" for _ in paper_ids)
        rows = self._documents.execute(
            f"SELECT arxiv_id, abstract FROM documents WHERE arxiv_id IN ({marks})",
            paper_ids,
        ).fetchall()
        return {paper_id: abstract or "" for paper_id, abstract in rows}

    def _writeup_for(
        self,
        query: str,
        method: str,
        papers: list[dict],
        midpoint: np.ndarray,
        neighbor_vectors: np.ndarray,
    ) -> dict:
        if len(papers) < 2:
            raise ValueError("A gap needs at least two surrounding papers")
        key = cache_key(method, [paper["id"] for paper in papers])
        saved = self._writeups.get(key)
        if saved is not None:
            return saved

        if not deepseek_api_key():
            global _PLACEHOLDER_WARNING_SENT
            if not _PLACEHOLDER_WARNING_SENT:
                logger.warning("DEEPSEEK_API_KEY is not set. Using placeholder write-ups.")
                _PLACEHOLDER_WARNING_SENT = True
            return placeholder_writeup(query, papers)

        writeup = self._checked_writeup(query, method, papers, midpoint, neighbor_vectors, correction=None)
        if writeup is None:
            return placeholder_writeup(query, papers)
        self._writeups.put(key, writeup)
        return writeup

    def _checked_writeup(
        self,
        query: str,
        method: str,
        papers: list[dict],
        midpoint: np.ndarray,
        neighbor_vectors: np.ndarray,
        correction: str | None,
    ) -> dict | None:
        """Ask for a write-up and keep it only when its abstract vector lands in the gap."""
        attempts: list[tuple[float, dict]] = []
        feedback = correction
        for _ in range(2):
            try:
                writeup = generate_writeup(query, papers, correction=feedback)
            except Exception:
                logger.exception("The write-up call failed")
                return None
            try:
                abstract_vector = encode_query(writeup["abstract"], method)
            except Exception:
                logger.exception("Could not encode the abstract. Keeping the write-up without the gap check.")
                return writeup
            distance = float(np.linalg.norm(abstract_vector - midpoint))
            attempts.append((distance, writeup))
            if abstract_is_in_gap(abstract_vector, midpoint, neighbor_vectors, IN_GAP_FACTOR):
                return writeup
            feedback = (
                "The last abstract landed outside the gap. Write about the empty space "
                "between these papers, not about a topic that already has a paper."
            )
        logger.warning("The abstract did not land in the gap. Keeping the closer draft.")
        attempts.sort(key=lambda item: item[0])
        return attempts[0][1]


def run_search(query: str, method: str) -> dict:
    return SearchEngine().search(query, method)


def main(argv: list[str] | None = None) -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run one search without the web server.")
    parser.add_argument("query")
    parser.add_argument("method", choices=METHODS)
    parser.add_argument(
        "--save-example",
        action="store_true",
        help=f"Write the response to {EXAMPLE_RESPONSE_PATH.name} and to website/data/.",
    )
    args = parser.parse_args(argv)
    result = run_search(args.query, args.method)
    text = json.dumps(result, indent=2)
    print(text)
    if args.save_example:
        EXAMPLE_RESPONSE_PATH.write_text(text + "\n", encoding="utf-8")
        website_copy = REPO_ROOT / "website" / "data" / "example_response.json"
        website_copy.parent.mkdir(parents=True, exist_ok=True)
        website_copy.write_text(text + "\n", encoding="utf-8")
        print(f"Saved {EXAMPLE_RESPONSE_PATH}", file=sys.stderr)
        print(f"Saved {website_copy}", file=sys.stderr)


if __name__ == "__main__":
    main()
