"""Tunable settings for the search engine. Change numbers here, not in the search code."""

from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parent
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
DOCUMENTS_PATH = ARTIFACTS_DIR / "documents.sqlite3"
INDEX_DIR = ENGINE_DIR / "indexes"
WRITEUPS_PATH = ENGINE_DIR / "writeups.sqlite3"
EXAMPLE_RESPONSE_PATH = ENGINE_DIR / "example_response.json"

# Every random step uses this seed. The index build samples vectors with it.
SEED = 42

METHODS = ("specter2", "tfidf")
VECTOR_FILES = {
    "specter2": "specter2_64.npy",
    "tfidf": "tfidf_64.npy",
}

# How many papers near the query we mine for gaps, and how many of those IDs
# the website uses to place the query star.
NEIGHBOR_COUNT = 400
QUERY_PAPER_COUNT = 10

# Gaps returned per search, and the real papers listed around each gap.
GAP_COUNT = 5
PAPERS_PER_GAP = 10

# Density is the distance from a paper to this neighbor. The paper itself is neighbor 0.
DENSITY_NEIGHBOR = 10

# Approximate index used only to estimate that density. Search itself is exact.
IVF_NLIST = 4096
IVF_NPROBE = 16
IVF_TRAIN_SIZE = 200_000
DENSITY_SEARCH_EXTRA = 6
INDEX_BATCH = 65_536

# A candidate spot is the midpoint of two papers in the 400.
# Separation is the papers' distance divided by the local density.
# The build tries the stricter floors first and relaxes only if it needs more pairs.
MIN_PAIR_SEPARATIONS = (2.0, 1.5, 1.0, 0.5)
MAX_PAIR_SEPARATION = 12.0
MAX_PAIRS_PER_PAPER = 12
MIN_CANDIDATE_PAIRS = 40

# Surroundedness uses this many nearest papers around a midpoint.
SURROUND_COUNT = 8

# Cap emptiness so one tiny density value cannot dominate the ranking.
EMPTY_CAP = 10.0

# Two chosen gaps must be at least this many local-density units apart
# before the paper-overlap check. The overlap check is what the visitor sees.
NMS_RADIUS_FACTOR = 1.5
GAP_POOL = 60
MAX_PAPER_JACCARD = 0.3

# A write-up is in the gap when its vector is within this multiple of the
# surrounding papers' radius around the midpoint.
IN_GAP_FACTOR = 1.25

# Bump this when the prompt or the model changes. Saved write-ups from older versions are not reused.
WRITEUP_VERSION = 2
ABSTRACT_SNIPPET_CHARS = 500

# DeepSeek-V4.1-Flash. Thinking is turned off in the request so a write-up returns JSON directly.
LLM_MODEL = "deepseek-flash"
LLM_URL = "https://api.deepseek.com/chat/completions"
LLM_MAX_TOKENS = 1200
LLM_TIMEOUT_SECONDS = 90
