"""Find regions of the map for topic labels. Run from data/ after `python -m src projections`.

Step 1: this script writes artifacts/map_regions.json. For each region it gives the level, the paper count,
the paper the label sits on, the region's top TF-IDF words, and sample titles. A namer reads these.
Step 2: the namer writes artifacts/map_region_names.json: {"<region>": "<name>", ...}.
TODO: the names are written by hand for now. The LLM API step will write them later.
Step 3: run this script again. It also writes artifacts/map_labels.json. Copy that file to website/data/.

The regions come out the same on every run for the same map, so the names stay with their regions.
"""

import json
import sqlite3

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.neighbors import kneighbors_graph

from config import ARTIFACTS_DIR

# Level 1: large regions, shown when the map is zoomed out. Level 2: small regions, shown zoomed in.
LARGE_REGIONS = 24
SMALL_REGIONS = 200
SAMPLE_TITLES = 20
# A label sits on a paper deep inside its region: most of its LABEL_NEIGHBORS nearest dots are in the region.
# The script tests about LABEL_CANDIDATES papers of each region.
LABEL_NEIGHBORS = 300
LABEL_CANDIDATES = 400


def find_regions(xy: np.ndarray, vectors: np.ndarray) -> dict[int, np.ndarray]:
    """Return each paper's region number at both levels.

    Small regions are compact areas of the map (k-means on the map positions). Large regions merge
    neighboring small regions with similar vectors, so each one is one connected area and one topic.
    """
    small = KMeans(n_clusters=SMALL_REGIONS, n_init=3, random_state=0).fit_predict(xy)
    centers = np.array([xy[small == region].mean(axis=0) for region in range(SMALL_REGIONS)])
    mean_vectors = np.array([vectors[small == region].mean(axis=0) for region in range(SMALL_REGIONS)])
    neighbors = kneighbors_graph(centers, n_neighbors=6, include_self=False)
    merged = AgglomerativeClustering(
        n_clusters=LARGE_REGIONS, linkage="ward", connectivity=neighbors
    ).fit_predict(mean_vectors)
    return {1: merged[small], 2: small}


def describe_regions(levels, xy, ids, titles, tfidf, words) -> list[dict]:
    """Describe each region. Its label sits on a paper deep inside the region, near the region's center.

    A region can have two parts with a gap between them. Its mean position can then fall in the gap, so the label
    takes the paper nearest the mean among the papers whose nearby dots are mostly in the region.
    """
    overall = np.asarray(tfidf.mean(axis=0)).ravel()
    tree = cKDTree(xy)
    rng = np.random.default_rng(0)
    regions = []
    for level, labels in levels.items():
        for region in range(labels.max() + 1):
            members = np.flatnonzero(labels == region)
            candidates = members[:: max(1, len(members) // LABEL_CANDIDATES)]
            depth = (labels[tree.query(xy[candidates], k=LABEL_NEIGHBORS)[1]] == region).mean(axis=1)
            deep = candidates[depth >= depth.max() - 0.05]
            anchor = deep[np.argmin(np.linalg.norm(xy[deep] - xy[members].mean(axis=0), axis=1))]
            nearest_first = members[np.argsort(np.linalg.norm(xy[members] - xy[anchor], axis=1))]
            # The words that this region uses much more than the whole map does.
            share = np.asarray(tfidf[members].mean(axis=0)).ravel()
            samples = list(dict.fromkeys(
                nearest_first[:SAMPLE_TITLES // 2].tolist()
                + rng.choice(members, min(SAMPLE_TITLES // 2, len(members)), replace=False).tolist()
            ))
            regions.append({
                "region": f"{level}-{region}", "level": level, "size": int(len(members)),
                "id": ids[nearest_first[0]],
                "words": words[np.argsort(overall - share)[:10]].tolist(),
                "titles": [titles[i] for i in samples],
            })
    return regions


def main():
    xy = np.load(ARTIFACTS_DIR / "specter2_tsne.npy").astype(np.float64)
    vectors = np.load(ARTIFACTS_DIR / "specter2_64.npy")
    connection = sqlite3.connect(ARTIFACTS_DIR / "documents.sqlite3")
    rows = connection.execute("SELECT arxiv_id, title FROM documents ORDER BY row_index").fetchall()
    connection.close()
    ids = [row[0] for row in rows]
    titles = [" ".join(row[1].split()) for row in rows]
    tfidf = sp.load_npz(ARTIFACTS_DIR / "tfidf_matrix.npz").tocsr()
    vocabulary = json.loads((ARTIFACTS_DIR / "vocabulary.json").read_text(encoding="utf-8"))
    words = np.empty(len(vocabulary), dtype=object)
    for word, index in vocabulary.items():
        words[index] = word

    regions = describe_regions(find_regions(xy, vectors), xy, ids, titles, tfidf, words)
    (ARTIFACTS_DIR / "map_regions.json").write_text(json.dumps(regions, indent=1), encoding="utf-8")
    print(f"Wrote {len(regions)} regions to {ARTIFACTS_DIR / 'map_regions.json'}")

    names_path = ARTIFACTS_DIR / "map_region_names.json"
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))
        labels = [{"name": names[r["region"]], "level": r["level"], "id": r["id"], "size": r["size"]}
                  for r in regions if r["region"] in names]
        (ARTIFACTS_DIR / "map_labels.json").write_text(json.dumps(labels), encoding="utf-8")
        print(f"Wrote {len(labels)} labels to {ARTIFACTS_DIR / 'map_labels.json'}. Copy it to website/data/.")


if __name__ == "__main__":
    main()
