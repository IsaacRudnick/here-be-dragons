"""Find empty, surrounded spots among the papers nearest a query.

A candidate spot is the midpoint of two of those papers. Its score is

    emptiness × surroundedness × closeness

Emptiness is how far the midpoint is from the nearest other paper, compared
with how crowded those two papers' neighborhoods are. Surroundedness is high
when the nearby papers sit on several sides of the midpoint, and low when
they all sit on one side. Closeness is high when the midpoint is near the query.
"""

from __future__ import annotations

import numpy as np

from .config import (
    EMPTY_CAP,
    MAX_PAIR_SEPARATION,
    MAX_PAIRS_PER_PAPER,
    MIN_CANDIDATE_PAIRS,
    MIN_PAIR_SEPARATIONS,
    NMS_RADIUS_FACTOR,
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


def score_midpoints(
    vectors: np.ndarray,
    tenth: np.ndarray,
    query: np.ndarray,
    query_radius: float,
    pairs: np.ndarray,
    surround_count: int = SURROUND_COUNT,
    empty_cap: float = EMPTY_CAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score each pair's midpoint. Returns scores, midpoints, and local scales."""
    if len(pairs) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, np.zeros((0, vectors.shape[1]), dtype=np.float64), empty

    left = pairs[:, 0]
    right = pairs[:, 1]
    midpoints = (vectors[left] + vectors[right]) / 2.0
    local_scale = np.maximum((tenth[left] + tenth[right]) * 0.5, 1e-6)

    mid_norm = np.sum(midpoints * midpoints, axis=1, keepdims=True)
    vector_norm = np.sum(vectors * vectors, axis=1)
    squared = mid_norm + vector_norm - 2.0 * (midpoints @ vectors.T)
    np.maximum(squared, 0.0, out=squared)
    distances = np.sqrt(squared)
    distances[np.arange(len(pairs)), left] = np.inf
    distances[np.arange(len(pairs)), right] = np.inf

    nearest = distances.min(axis=1)
    emptiness = np.minimum(nearest / local_scale, empty_cap)

    neighbor_count = min(surround_count, max(vectors.shape[0] - 2, 0))
    if neighbor_count < 1:
        surrounded = np.ones(len(pairs), dtype=np.float64)
    else:
        nearest_cols = np.argpartition(distances, neighbor_count - 1, axis=1)[:, :neighbor_count]
        nearest_vectors = vectors[nearest_cols]
        offset = nearest_vectors - midpoints[:, None, :]
        offset_norm = np.linalg.norm(offset, axis=2, keepdims=True)
        unit = offset / np.maximum(offset_norm, 1e-6)
        surrounded = 1.0 - np.linalg.norm(unit.mean(axis=1), axis=1)
        surrounded = np.clip(surrounded, 0.0, 1.0)

    closeness_distance = np.linalg.norm(midpoints - query, axis=1)
    closeness = max(query_radius, 1e-6) / (max(query_radius, 1e-6) + closeness_distance)

    scores = emptiness * surrounded * closeness
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return scores, midpoints, local_scale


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
    """Keep high-scoring gaps whose surrounding papers are not mostly the same set.

    If there are not enough gaps under ``max_jaccard``, the next-best gaps fill
    the list.
    """
    order = sorted(range(len(paper_sets)), key=lambda index: (-scores[index], index))
    picked: list[int] = []
    deferred: list[int] = []
    for index in order:
        overlaps = any(jaccard(paper_sets[index], paper_sets[other]) > max_jaccard for other in picked)
        if overlaps:
            deferred.append(index)
            continue
        picked.append(index)
        if len(picked) == gap_count:
            return picked
    for index in deferred:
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
