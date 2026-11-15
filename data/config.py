"""Project paths and model defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "arxiv-metadata-oai-snapshot.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DATE_CUTOFF = "2025-12-31"
SPECTER2_BASE_MODEL = "allenai/specter2_base"
SPECTER2_PROXIMITY_ADAPTER = "allenai/specter2"
SPECTER2_MAX_LENGTH = 512