"""Find empty, surrounded spots among the pool papers near a query.

A candidate spot starts at the midpoint of two pool papers. It then moves to the
mean of the papers nearest that midpoint, so it is the centre of a group of papers
with any number of sides. Its score is

    emptiness × surroundedness × closeness

Emptiness is how far the spot is from the nearest pool paper, compared with how
crowded the neighborhoods of its papers are. Surroundedness is high when the nearby
papers sit on several sides of the spot, and low when they all sit on one side.
Closeness is high when the papers around the spot are among the nearest to the query.
"""

from __future__ import annotations

import numpy as np

from .config import (
    EMPTY_CAP,
    GAP_COUNT,
    GAP_MAP_SHARE,
    GAP_POOL,
    MAX_PAIR_SEPARATION,
    MAX_PAIRS_PER_PAPER,
    MAX_PAPER_JACCARD,
    MIN_CANDIDATE_PAIRS,
    MIN_PAIR_SEPARATIONS,
    MIN_POOL,
    NEAR_STAR_SHARE,
    NMS_RADIUS_FACTOR,
    PAPERS_PER_GAP,
    SURROUND_COUNT,
)


def pairwise_l2(vectors: np.ndarray) -> np.ndarray:
    norms = np.sum(vectors * vectors, axis=1, dtype=np.float64)
    squared = norms[:, None] + norms[None, :] - 2.0 * (vectors @ vectors.T)
    np.maximum(squared, 0.0, out=squared)
    np.fill_diagonal(squared, 0.0)
    return np.sqrt(squared)


def select_pairs(
    distances: np.ndarray,
    tenth: np.ndarray,
    min_separations: tuple[float, ...] = MIN_PAIR_SEPARATIONS,
    max_separation: float = MAX_PAIR_SEPARATION,
    max_per_paper: int = MAX_PAIRS_PER_PAPER,
    min_pairs: int = MIN_CANDIDATE_PAIRS,
) -> np.ndarray:
    """Return undirected pairs whose separation falls in the configured band.

    The result has shape (pairs, 2) and is sorted, so the same vectors always
    produce the same pairs. Stricter separation floors are tried first.
    """
    scale = (tenth[:, None] + tenth[None, :]) * 0.5
    scale = np.maximum(scale, 1e-6)
    separation = distances / scale
    np.fill_diagonal(separation, 0.0)

    best = np.zeros((0, 2), dtype=np.int64)
    paper_count = distances.shape[0]
    for min_separation in min_separations:
        chosen: set[tuple[int, int]] = set()
        for paper in range(paper_count):
            sep_row = separation[paper]
            valid = np.flatnonzero((sep_row >= min_separation) & (sep_row <= max_separation))
            if valid.size == 0:
                continue
            order = np.argsort(-sep_row[valid], kind="mergesort")
            for partner in valid[order[:max_per_paper]]:
                partner = int(partner)
                pair = (paper, partner) if paper < partner else (partner, paper)
                chosen.add(pair)
        if not chosen:
            continue
        pairs = np.array(sorted(chosen), dtype=np.int64)
        best = pairs
        if len(pairs) >= min_pairs:
            return pairs
    return best


def score_spots(
    vectors: np.ndarray,
    tenth: np.ndarray,
    query: np.ndarray,
    pairs: np.ndarray,
    surround_count: int = SURROUND_COUNT,
    empty_cap: float = EMPTY_CAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score one spot for each pair. Returns scores, spots, and local scales.

    The spot starts at the pair's midpoint. It then moves to the mean of the
    ``surround_count`` papers nearest that midpoint, so it is the centre of a group
    of any number of papers. The local scale is the mean tenth distance of those papers.
    """
    if len(pairs) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, np.zeros((0, vectors.shape[1]), dtype=np.float64), empty

    count = min(surround_count, vectors.shape[0])
    midpoints = (vectors[pairs[:, 0]] + vectors[pairs[:, 1]]) / 2.0
    nearest = np.argpartition(_distances(midpoints, vectors), count - 1, axis=1)[:, :count]
    spots = vectors[nearest].mean(axis=1)
    local_scale = np.maximum(tenth[nearest].mean(axis=1), 1e-6)

    distances = _distances(spots, vectors)
    emptiness = np.minimum(distances.min(axis=1) / local_scale, empty_cap)

    nearest = np.argpartition(distances, count - 1, axis=1)[:, :count]
    offset = vectors[nearest] - spots[:, None, :]
    unit = offset / np.maximum(np.linalg.norm(offset, axis=2, keepdims=True), 1e-6)
    surrounded = np.clip(1.0 - np.linalg.norm(unit.mean(axis=1), axis=1), 0.0, 1.0)

    # Closeness is 1 when the papers around the spot are the nearest papers to the query, and 0 when they are the farthest.
    to_query = np.linalg.norm(vectors - query, axis=1)
    span = max(float(to_query.max() - to_query.min()), 1e-6)
    closeness = (to_query.max() - to_query[nearest].mean(axis=1)) / span

    scores = np.nan_to_num(emptiness * surrounded * closeness, nan=0.0, posinf=0.0, neginf=0.0)
    return scores, spots, local_scale


def _distances(points: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """The distance from each point to each vector. The result has shape (points, vectors)."""
    squared = (
        np.sum(points * points, axis=1, keepdims=True)
        + np.sum(vectors * vectors, axis=1)
        - 2.0 * (points @ vectors.T)
    )
    return np.sqrt(np.maximum(squared, 0.0))


def densest(points: np.ndarray, candidates: int, radius: float) -> np.ndarray:
    """Return the one of the first ``candidates`` points that has the most points within ``radius``."""
    distances = np.linalg.norm(points[:candidates, None, :] - points[None, :, :], axis=2)
    return points[int(np.argmax((distances <= radius).sum(axis=1)))]


def open_spot(points: np.ndarray) -> np.ndarray:
    """Return a central position that has none of the points on it.

    The candidates are the midpoints of every two points. Only the midpoints that are no farther
    from the mean than the median point count. The result is the candidate farthest from its nearest point.
    """
    centre = points.mean(axis=0)
    left, right = np.triu_indices(len(points), 1)
    midpoints = (points[left] + points[right]) / 2.0
    central = np.linalg.norm(midpoints - centre, axis=1) <= np.median(np.linalg.norm(points - centre, axis=1))
    midpoints = midpoints[central]
    if len(midpoints) == 0:
        return centre
    clearance = np.linalg.norm(midpoints[:, None, :] - points[None, :, :], axis=2).min(axis=1)
    return midpoints[int(np.argmax(clearance))]


def jaccard(left: set[str], right: set[str]) -> float:
    union = len(left | right)
    if union == 0:
        return 0.0
    return len(left & right) / union


def pick_diverse(
    paper_sets: list[set[str]],
    scores: list[float],
    gap_count: int,
    max_jaccard: float,
) -> list[int]:
    """Keep high-scoring gaps whose papers overlap no kept gap by more than ``max_jaccard``.

    The list can hold fewer than ``gap_count`` gaps. A gap that mostly repeats a better gap is dropped.
    """
    order = sorted(range(len(paper_sets)), key=lambda index: (-scores[index], index))
    picked: list[int] = []
    for index in order:
        if all(jaccard(paper_sets[index], paper_sets[other]) <= max_jaccard for other in picked):
            picked.append(index)
        if len(picked) == gap_count:
            break
    return picked


def pick_gaps(
    scores: np.ndarray,
    midpoints: np.ndarray,
    local_scales: np.ndarray,
    gap_count: int,
    nms_factor: float = NMS_RADIUS_FACTOR,
) -> list[int]:
    """Keep the highest scores, skipping midpoints that sit on a gap already chosen.

    If suppression leaves fewer than ``gap_count`` spots, the remaining
    highest scores fill the list.
    """
    if len(scores) == 0 or gap_count <= 0:
        return []
    order = [int(index) for index in np.argsort(-scores, kind="mergesort")]
    picked: list[int] = []
    for index in order:
        scale = float(local_scales[index])
        too_close = any(
            float(np.linalg.norm(midpoints[index] - midpoints[other])) <= nms_factor * scale
            for other in picked
        )
        if too_close:
            continue
        picked.append(index)
        if len(picked) == gap_count:
            return picked
    for index in order:
        if index in picked:
            continue
        picked.append(index)
        if len(picked) == gap_count:
            break
    return picked


def find_gaps(
    vectors: np.ndarray, tenth: np.ndarray, xy: np.ndarray, query: np.ndarray, star: np.ndarray, width: float
) -> tuple[list[dict], int]:
    """Find the gaps among the related papers. Returns the gaps and how many spots were scored.

    The arrays hold one row for each related paper: the 64-number vectors, the tenth distances,
    and the map positions. ``star`` is the map position of the search and ``width`` is the map width.
    The pool is the related papers within NEAR_STAR_SHARE of ``width`` from the star.
    Each gap has its ``spot`` (a vector), its ``members`` (indexes into the arrays, nearest the spot
    first), and its ``pin`` (a central map position among its papers that has no paper on it).
    A gap takes only pool papers within GAP_MAP_SHARE of ``width`` from the map position of its spot,
    so its papers sit close together on the map. A pool under MIN_POOL papers gives no gaps.
    """
    pool = np.flatnonzero(np.linalg.norm(xy - star, axis=1) <= NEAR_STAR_SHARE * width)
    if len(pool) < MIN_POOL:
        return [], 0
    vectors, tenth, xy = vectors[pool], tenth[pool], xy[pool]
    pairs = select_pairs(pairwise_l2(vectors), tenth)
    scores, spots, scales = score_spots(vectors, tenth, query, pairs)
    chosen = pick_gaps(scores, spots, scales, GAP_POOL)
    # A candidate is a pair: the spot's index in ``spots`` and the positions of its papers. A spot with too few papers on the map near it is not a gap.
    candidates = []
    for index in chosen:
        order = np.argsort(np.linalg.norm(vectors - spots[index], axis=1))
        centre = xy[order[:SURROUND_COUNT]].mean(axis=0)
        close = np.linalg.norm(xy[order] - centre, axis=1) <= GAP_MAP_SHARE * width
        found = order[close][:PAPERS_PER_GAP]
        if len(found) == PAPERS_PER_GAP:
            candidates.append((index, found))
    diverse = pick_diverse(
        [set(found.tolist()) for _, found in candidates],
        [scores[index] for index, _ in candidates],
        GAP_COUNT,
        MAX_PAPER_JACCARD,
    )
    gaps = []
    for number in diverse:
        index, found = candidates[number]
        gaps.append({"spot": spots[index], "members": pool[found], "pin": open_spot(xy[found])})
    return gaps, len(pairs)
