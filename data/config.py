"""Project paths and model defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "arxiv-metadata-oai-snapshot.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DATE_CUTOFF = "2025-12-31"
# A paper is kept when its first listed category is in this list (see iter_arxiv_papers).
# All 40 computer science categories. Delete entries to make the corpus smaller.
CATEGORIES = [
    "cs.AI", "cs.AR", "cs.CC", "cs.CE", "cs.CG", "cs.CL", "cs.CR", "cs.CV",
    "cs.CY", "cs.DB", "cs.DC", "cs.DL", "cs.DM", "cs.DS", "cs.ET", "cs.FL",
    "cs.GL", "cs.GR", "cs.GT", "cs.HC", "cs.IR", "cs.IT", "cs.LG", "cs.LO",
    "cs.MA", "cs.MM", "cs.MS", "cs.NA", "cs.NE", "cs.NI", "cs.OH", "cs.OS",
    "cs.PF", "cs.PL", "cs.RO", "cs.SC", "cs.SD", "cs.SE", "cs.SI", "cs.SY",
]

SPECTER2_BASE_MODEL = "allenai/specter2_base"
SPECTER2_PROXIMITY_ADAPTER = "allenai/specter2"
SPECTER2_MAX_LENGTH = 512