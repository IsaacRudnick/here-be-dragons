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
# The 2-D map position of every paper, in the row order of the paper table.
MAP_POINTS_PATH = ARTIFACTS_DIR / "map_points.json"

# Every random step uses this seed. The index build samples vectors with it.
SEED = 42

METHODS = ("specter2", "tfidf")
VECTOR_FILES = {
    "specter2": "specter2_64.npy",
    "tfidf": "tfidf_64.npy",
}

# The related papers are the NEIGHBOR_COUNT papers nearest the query in the 64-number vectors.
# The query star is the one of the QUERY_PAPER_COUNT nearest papers with the most related papers near it on the map.
# On 66 test searches, 700 gives a pool of 41 papers at the smallest and 335 at the median. On 16 earlier test searches, 400 left one search with 88.
NEIGHBOR_COUNT = 700
QUERY_PAPER_COUNT = 10

# GET /topic gives a title and a year for this many nearest papers.
TOPIC_PAPER_COUNT = 5

# Only related papers within this share of the map width from the star can form a gap.
# Tuned on 66 test searches (33 queries, both methods). With 0.04, the farthest gap pin is 0.032 of the map width from the star.
# With 0.05, 8 gaps lie farther than 0.03, and with 0.08, 32 do. With 0.03, 4 searches return fewer than 3 gaps.
# From 0.04 up, the gaps are as good, so 0.04 keeps them closest to the search.
NEAR_STAR_SHARE = 0.04

# A gap takes only pool papers within this share of the map width from the map position of its spot,
# so the papers of a gap sit close together on the map, and the website's lines from them to the pin stay short.
# Tuned on 66 test searches. With 0.015, the 8th nearest paper of every gap lies at most 0.019 of the map width from the pin, inside the website's largest gap radius of 0.02 (RING_MAX_RADIUS = 0.04 map units, and the map is 2 units wide).
# With 0.02, 11 gaps pass 0.02. With 0.01 or less, 1 to 3 more searches return fewer than 3 gaps, and the gaps sit farther from the query.
GAP_MAP_SHARE = 0.015

# With fewer pool papers than this, a search returns no gaps.
# Tuned on 66 test searches, run at 4 star radii. A pool under 60 gave 3 distinct gaps in 4 of 14 searches. A pool of 60 or more did so in 235 of 250.
# Pools of 41 and 43 papers did occur, and one of them gave gaps with the same papers, so 60 stays.
MIN_POOL = 60

# Gaps returned per search, and the real pool papers listed around each gap.
GAP_COUNT = 3
PAPERS_PER_GAP = 10

# Density is the distance from a paper to this neighbor. The paper itself is neighbor 0.
DENSITY_NEIGHBOR = 10

# Approximate index used only to estimate that density. Search itself is exact.
IVF_NLIST = 4096
IVF_NPROBE = 16
IVF_TRAIN_SIZE = 200_000
DENSITY_SEARCH_EXTRA = 6
INDEX_BATCH = 65_536

# A candidate spot starts as the midpoint of two pool papers, then moves to the mean of its nearest papers.
# Separation is the papers' distance divided by the local density.
# The build tries the stricter floors first and relaxes only if it needs more pairs.
MIN_PAIR_SEPARATIONS = (2.0, 1.5, 1.0, 0.5)
MAX_PAIR_SEPARATION = 12.0
MAX_PAIRS_PER_PAPER = 12
MIN_CANDIDATE_PAIRS = 40

# A spot moves to the mean of this many pool papers nearest its midpoint. Surroundedness uses as many.
SURROUND_COUNT = 8

# Cap emptiness so one tiny density value cannot dominate the ranking.
EMPTY_CAP = 10.0

# Two chosen gaps must be at least this many local-density units apart
# before the paper-overlap check. The overlap check is what the visitor sees.
NMS_RADIUS_FACTOR = 1.5
GAP_POOL = 60
MAX_PAPER_JACCARD = 0.3

# Real papers nearest a gap's spot that the writer must not repeat.
# Tested 4, 8, and 16 on the same 18 gaps of 6 test searches. The checker passed 5, 3, and 10 of the 18 first drafts.
# A repeat on 12 gaps gave 4 for 8 and 5 for 16, and 24 later gaps with 16 passed about 2. So the count shows no clear effect,
# and 16 costs $0.003 more for each draft than 8. 8 stays.
NEARBY_COUNT = 8

# The engine keeps the gaps of this many recent searches, so the write-up requests of one search do not find them again.
# An entry is needed only for the roughly 30 s between the /gaps request of a visitor and their /writeup requests.
# At 10,000 searches a month, one search arrives every 4.3 minutes on average (30 x 24 x 60 / 10,000).
# So 64 entries hold far more searches than arrive in 30 s. Each entry is small: 700 paper ids and up to 3 gaps.
GAP_CACHE_SIZE = 64

# The model and the effort that write the draft and the revision. "premium" is Sonnet. "economy" is Haiku.
# Both writers use the same prompts and the same checker, so they differ only in the draft model.
# Cost of one new search of 3 gaps, with 3 premium searches and 2 economy searches measured:
#   premium: about $0.079 ($0.061, $0.078, $0.099). Sonnet drafts, Haiku checks.
#   economy: about $0.0062 ($0.0047, $0.0076). Haiku does every call.
WRITERS = {
    "premium": ("claude-sonnet-5-5", "low"),
    "economy": ("claude-haiku-5-5", "medium"),
}

# The model that checks every draft against real papers. It runs at "low" effort.
VERIFY_MODEL = "claude-haiku-5-5"

# Characters of each paper's abstract in a prompt.
ABSTRACT_SNIPPET_CHARS = 500

# The verifier sees this many nearest real papers for each method.
VERIFY_COUNT = 6

# Bump this when a prompt or a writer changes. Saved write-ups from older versions are not reused.
WRITEUP_VERSION = 8

LLM_TIMEOUT_SECONDS = 90

# Haiku 5.5 thinks before it writes, and those thinking tokens count toward this cap. A write-up is about 300 tokens.
LLM_MAX_TOKENS = 16000

# The most the engine may spend on LLM calls in one calendar month, in US dollars.
MONTHLY_BUDGET_USD = 100

# New write-ups use the "premium" writer while the month's spend is below
# MONTHLY_BUDGET_USD x PREMIUM_SHARE x the share of the month that has passed. Otherwise they use "economy".
# Example: on day 16 of a 30-day month, the premium line is 100 x 0.8 x 15/30 = $40.
# TODO: tune after real traffic.
PREMIUM_SHARE = 0.8

# Above this share of the budget, the engine makes no new LLM calls. The gap to 1.0 covers
# the write-ups that are still running when the stop starts.
HARD_STOP_SHARE = 0.98

# US dollars per million tokens, as (input, output).
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}

# The reason text of the placeholder that the engine returns after the hard stop.
STOPPED_REASON = (
    "The monthly LLM budget is used up, so the engine did not write a new idea for this gap. "
    "New write-ups start again next month."
)
