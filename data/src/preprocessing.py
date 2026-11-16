"""Streaming ArXiv JSONL loading and shared document construction."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterator

from tqdm import tqdm


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    title: str
    abstract: str
    first_submitted: date
    categories: str = ""
    version_number: int = 1
    latest_version_timestamp: float = 0.0
    source_line: int = 0

def canonicalize_arxiv_id(arxiv_id: str | None) -> str:
    """Normalize an ArXiv ID by trimming whitespace and removing its version suffix."""
    identifier = (arxiv_id or "").strip()
    identifier = re.sub(r"v\d+$", "", identifier)
    if not identifier:
        raise ValueError("An ArXiv ID is required")
    return identifier


def make_specter2_input(title: str, abstract: str, separator: str) -> str:
    """Use SPECTER2's documented title/separator/abstract input format."""
    return f"{title}{separator}{abstract}"


def make_tfidf_text(title: str, abstract: str) -> str:
    """Build the consistent title-plus-abstract text used to fit and transform TF-IDF."""
    return f"{title} {abstract}"


_CATEGORY_COLORS = {
    "cs": (0.000, 0.447, 0.698),
    "math": (0.902, 0.624, 0.000),
    "physics": (0.000, 0.620, 0.451),
    "q-bio": (0.800, 0.475, 0.655),
    "q-fin": (0.337, 0.706, 0.914),
    "stat": (0.835, 0.369, 0.000),
    "econ": (0.600, 0.400, 0.000),
    "eess": (0.200, 0.133, 0.533),
    "other": (0.580, 0.580, 0.580),
}
_PHYSICS_CATEGORY_ROOTS = {
    "astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph",
    "hep-th", "nlin", "nucl-ex", "nucl-th", "physics", "quant-ph",
}


def get_primary_category(categories: str | None) -> str:
    """Return the first listed ArXiv category, such as "cs.RO"."""
    listed = (categories or "").split()
    return listed[0] if listed else ""


def get_category_family(categories: str | None) -> str:
    """Classify the first listed ArXiv category into a stable broad family."""
    primary = (categories or "").split(maxsplit=1)
    root = primary[0].partition(".")[0].lower() if primary else ""
    if root in _PHYSICS_CATEGORY_ROOTS:
        return "physics"
    if root in _CATEGORY_COLORS and root != "other":
        return root
    return "other"


def get_category_rgb(categories: str | None) -> tuple[float, float, float]:
    """Return the fixed normalized RGB color for a paper's primary category family."""
    return _CATEGORY_COLORS[get_category_family(categories)]


def iter_arxiv_papers(
    dataset_path: str | Path,
    cutoff: date = date(2025, 12, 31),
    chosen_categories: list[str] | None = None,
) -> Iterator[Paper]:
    """Yield valid papers through the cutoff, parsing one JSONL record at a time.

    When chosen_categories is given, only papers whose first listed category is in it are kept.
    """
    path = Path(dataset_path)
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line_number, line in enumerate(tqdm(source, desc="Reading ArXiv JSONL", unit="lines"), 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                warnings.warn(f"Skipping malformed JSON at line {line_number}: {error}")
                continue
            if not isinstance(record, dict):
                warnings.warn(f"Skipping line {line_number}: expected a JSON object")
                continue

            versions = record.get("versions")
            first_version = versions[0] if isinstance(versions, list) and versions else None
            created = first_version.get("created") if isinstance(first_version, dict) else None
            if not isinstance(created, str):
                warnings.warn(f"Skipping line {line_number}: missing versions[0].created")
                continue
            try:
                submitted = parsedate_to_datetime(created).date()
            except (AttributeError, TypeError, ValueError, OverflowError):
                warnings.warn(f"Skipping line {line_number}: invalid first-version date {created!r}")
                continue
            if submitted > cutoff:
                continue

            arxiv_id = record.get("id")
            title = record.get("title")
            abstract = record.get("abstract")
            if not isinstance(arxiv_id, str) or not arxiv_id:
                warnings.warn(f"Skipping line {line_number}: missing ArXiv ID")
                continue
            arxiv_id = canonicalize_arxiv_id(arxiv_id)
            if not isinstance(title, str) or not isinstance(abstract, str):
                warnings.warn(f"Skipping line {line_number}: missing title or abstract")
                continue
            if not title.strip() or not abstract.strip():
                warnings.warn(f"Skipping line {line_number}: empty title or abstract")
                continue

            categories = record.get("categories")
            if not isinstance(categories, str):
                categories = ""
            # Only the first listed category counts. To also keep cross-listed papers, use
            # `not set(categories.split()) & set(chosen_categories)` as the skip test instead.
            if chosen_categories is not None and get_primary_category(categories) not in chosen_categories:
                continue

            raw_id = record["id"].strip()
            id_version = re.search(r"v(\d+)$", raw_id)
            version_number = int(id_version.group(1)) if id_version else 0
            latest_version_timestamp = 0.0
            for version in versions if isinstance(versions, list) else []:
                if not isinstance(version, dict):
                    continue
                version_match = re.fullmatch(r"v(\d+)", str(version.get("version", "")))
                if version_match:
                    version_number = max(version_number, int(version_match.group(1)))
                version_created = version.get("created")
                if isinstance(version_created, str):
                    try:
                        version_timestamp = parsedate_to_datetime(version_created).timestamp()
                    except (AttributeError, TypeError, ValueError, OverflowError):
                        continue
                    latest_version_timestamp = max(latest_version_timestamp, version_timestamp)

            yield Paper(
                arxiv_id,
                title,
                abstract,
                submitted,
                categories,
                version_number,
                latest_version_timestamp,
                line_number,
            )