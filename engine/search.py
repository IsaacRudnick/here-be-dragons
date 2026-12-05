"""Run a search without the web server."""

from __future__ import annotations

import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import faiss
import numpy as np
from dotenv import load_dotenv

from .config import (
    DATA_DIR,
    ENGINE_DIR,
    EXAMPLE_RESPONSE_PATH,
    GAP_CACHE_SIZE,
    GAP_COUNT,
    INDEX_BATCH,
    MAP_POINTS_PATH,
    METHODS,
    NEAR_STAR_SHARE,
    NEIGHBOR_COUNT,
    QUERY_PAPER_COUNT,
    REPO_ROOT,
    STOPPED_REASON,
    TOPIC_PAPER_COUNT,
    WRITEUPS_PATH,
)
from .corpus import (
    clean_text,
    connect_documents,
    load_paper_ids,
    load_tenth_distances,
    load_vectors,
)
from .gaps import densest, find_gaps
from .llm import (
    WriteupStore,
    cache_key,
    generate_writeup,
    has_api_key,
    placeholder_writeup,
    writer_for,
)

logger = logging.getLogger("engine")

_ENCODE_QUERY = None
# The encoder is shared by all threads, so only one thread encodes at a time.
_ENCODE_LOCK = threading.Lock()


def load_env() -> None:
    load_dotenv(ENGINE_DIR / ".env")
    load_dotenv(REPO_ROOT / ".env")


def encode_query(text: str, method: str) -> np.ndarray:
    """Call the data part's encoder so a query uses the same vector space as the papers."""
    global _ENCODE_QUERY
    with _ENCODE_LOCK:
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
        # Requests run in several threads. The lock lets one thread use the paper database at a time.
        self._documents_lock = threading.Lock()
        self.ids = load_paper_ids(self._documents)
        self._methods = {method: MethodIndex(method, len(self.ids)) for method in METHODS}
        self._writeups = WriteupStore(WRITEUPS_PATH)
        points = json.loads(MAP_POINTS_PATH.read_text(encoding="utf-8"))
        self._map = np.column_stack([points["x"], points["y"]]).astype(np.float64)
        if len(self._map) != len(self.ids):
            raise ValueError("map_points.json and the paper table have different lengths")
        self._map_width = float(self._map[:, 0].max() - self._map[:, 0].min())
        # Load both encoders now, so the first search does not wait for them.
        for method in METHODS:
            encode_query("warm up", method)

    def encode(self, text: str, method: str) -> np.ndarray:
        return encode_query(text, method)

    def nearest(self, vector: np.ndarray, method: str, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the rows and the distances of the ``count`` papers nearest a vector, nearest first."""
        query = np.ascontiguousarray(vector, dtype=np.float32).reshape(1, -1)
        squared, rows = self._methods[method].index.search(query, min(count, len(self.ids)))
        keep = rows[0] >= 0
        return rows[0][keep], np.sqrt(np.maximum(squared[0][keep], 0.0))

    def _rows(self, sql: str, values) -> list:
        """Run one query on the paper database and return its rows."""
        with self._documents_lock:
            return self._documents.execute(sql, values).fetchall()

    def paper(self, arxiv_id: str) -> dict | None:
        rows = self._rows(
            "SELECT arxiv_id, title, abstract FROM documents WHERE arxiv_id = ?",
            (arxiv_id,),
        )
        if not rows:
            return None
        paper_id, title, abstract = rows[0]
        return {"id": paper_id, "title": clean_text(title), "abstract": abstract}

    def papers(self, rows) -> list[dict]:
        """Return the id, title, abstract, and first-submission year of each row, in the order of ``rows``."""
        ids = [self.ids[int(row)] for row in rows]
        marks = ",".join("?" for _ in ids)
        found = {
            paper_id: (title, abstract, year)
            for paper_id, title, abstract, year in self._rows(
                f"SELECT arxiv_id, title, abstract, substr(first_submitted, 1, 4) FROM documents "
                f"WHERE arxiv_id IN ({marks})",
                ids,
            )
        }
        return [
            {
                "id": paper_id,
                "title": clean_text(found[paper_id][0]),
                "abstract": clean_text(found[paper_id][1]),
                "year": int(found[paper_id][2]),
            }
            for paper_id in ids
        ]

    def topic(self, query: str, method: str) -> dict:
        """The nearest papers of a query and its place on the map. No gaps, and no LLM call."""
        return self._topic(query, method)[0]

    def _topic(self, query: str, method: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        """Return the topic response, the related rows, the query vector, and the star."""
        query = query.strip()
        if not query:
            raise ValueError("The query is empty")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")

        query_vector = encode_query(query, method)
        rows, _ = self.nearest(query_vector, method, NEIGHBOR_COUNT)
        # The star is the one of the nearest papers that has the most related papers near it on the map.
        star = densest(self._map[rows], QUERY_PAPER_COUNT, NEAR_STAR_SHARE * self._map_width)
        related = [self.ids[int(row)] for row in rows]
        response = {
            "query": query,
            "method": method,
            "nearest_papers": related[:QUERY_PAPER_COUNT],
            "nearest_info": [
                {key: paper[key] for key in ("id", "title", "year")}
                for paper in self.papers(rows[:TOPIC_PAPER_COUNT])
            ],
            "related_papers": related,
            "star": [round(float(value), 3) for value in star],
        }
        return response, rows, query_vector, star

    @lru_cache(maxsize=GAP_CACHE_SIZE)
    def _find(self, query: str, method: str) -> tuple[dict, list[dict]]:
        """Encode the query and find its gaps. Returns the topic response with its stats, and the gaps.

        Each gap has its pin (a map position), its spot (a vector), its rows, and its papers (with abstracts).
        The result is cached, so /gaps and the /writeup calls of one search share one computation.
        Gap finding has no random step, so the cache does not change any answer. Callers must not change the result.
        """
        response, rows, query_vector, star = self._topic(query, method)
        space = self._methods[method]
        found, spots = find_gaps(
            np.array(space.vectors[rows], dtype=np.float32),
            space.tenth[rows],
            self._map[rows],
            query_vector,
            star,
            self._map_width,
        )
        gaps = []
        for gap in found:
            gap_rows = rows[gap["members"]]
            gaps.append(
                {
                    "pin": [round(float(value), 3) for value in gap["pin"]],
                    "spot": gap["spot"],
                    "rows": gap_rows,
                    "papers": self.papers(gap_rows),
                }
            )
        response["stats"] = {"read": len(rows), "spots": spots, "corpus": len(self.ids)}
        return response, gaps

    def search_gaps(self, query: str, method: str) -> dict:
        """The topic response plus the gaps. A gap with a saved write-up has its text. Any other gap has none."""
        response, gaps = self._find(query, method)
        entries = []
        for gap in gaps:
            papers = gap["papers"]
            entry = {"pin": gap["pin"], "papers": [{"id": paper["id"], "title": paper["title"]} for paper in papers]}
            saved = self._writeups.get(cache_key(method, [paper["id"] for paper in papers]))
            entries.append({**entry, **(saved or {})})
        return {**response, "gaps": entries}

    def search(self, query: str, method: str) -> dict:
        """The same response as search_gaps, with every write-up filled in.

        The missing write-ups are written at the same time, one thread for each gap.
        """
        response = self.search_gaps(query, method)
        missing = [number for number, gap in enumerate(response["gaps"]) if "title" not in gap]
        with ThreadPoolExecutor(max_workers=GAP_COUNT) as pool:
            writeups = list(pool.map(lambda number: self.writeup(query, method, number), missing))
        for number, writeup in zip(missing, writeups):
            response["gaps"][number].update(writeup)
        return response

    def writeup(self, query: str, method: str, number: int) -> dict | None:
        """Write the gap at position ``number`` of the gaps list now, or return its saved write-up.

        Returns None when there is no gap at that position.
        """
        response, gaps = self._find(query, method)
        if not 0 <= number < len(gaps):
            return None
        return self._write(response["query"], method, gaps[number])

    def _write(self, query: str, method: str, gap: dict) -> dict:
        """Return the write-up of one gap. Only a write-up from the LLM is saved."""
        papers = gap["papers"]
        key = cache_key(method, [paper["id"] for paper in papers])
        saved = self._writeups.get(key)
        if saved is not None:
            return saved
        if not has_api_key():
            logger.warning("ANTHROPIC_API_KEY is not set. Using a placeholder write-up.")
            return placeholder_writeup(query, papers)
        writer = writer_for(self._writeups.spent())
        if writer is None:
            return {**placeholder_writeup(query, papers), "reason": STOPPED_REASON}
        usage = {"usd": 0.0}
        try:
            writeup = generate_writeup(self, query, method, gap, papers, writer, usage)
        except Exception:
            logger.exception("The write-up failed. Using a placeholder.")
            return placeholder_writeup(query, papers)
        finally:
            self._writeups.add_spend(usage["usd"])
        self._writeups.put(key, writeup)
        logger.info(
            "Write-up cost $%.4f with the %s writer. Spent $%.2f this month.",
            usage["usd"], writer, self._writeups.spent(),
        )
        return writeup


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
    # The related papers go on one line, so the example file stays short.
    text = json.dumps({**result, "related_papers": "@"}, indent=2).replace(
        '"@"', json.dumps(result["related_papers"])
    )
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
