"""Write-ups for gaps. Every LLM call goes through ``generate_writeup``."""

from __future__ import annotations

import json
import os
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

from .config import (
    ABSTRACT_SNIPPET_CHARS,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
    LLM_URL,
    WRITEUP_VERSION,
)
from .corpus import clean_text


class WriteupStore:
    """Saved write-ups survive a restart, so the same gap is written only once."""

    def __init__(self, path: Path):
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS writeups (
                cache_key TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                abstract TEXT NOT NULL,
                reason TEXT NOT NULL,
                builds_on TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def get(self, cache_key: str) -> dict | None:
        row = self._connection.execute(
            "SELECT title, abstract, reason, builds_on FROM writeups WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        title, abstract, reason, builds_on = row
        return {
            "title": title,
            "abstract": abstract,
            "reason": reason,
            "builds_on": json.loads(builds_on),
        }

    def put(self, cache_key: str, writeup: dict) -> None:
        self._connection.execute(
            """
            INSERT OR REPLACE INTO writeups (cache_key, title, abstract, reason, builds_on)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                writeup["title"],
                writeup["abstract"],
                writeup["reason"],
                json.dumps(writeup["builds_on"]),
            ),
        )
        self._connection.commit()


def cache_key(method: str, paper_ids: list[str]) -> str:
    return f"v{WRITEUP_VERSION}|{method}|{','.join(sorted(paper_ids))}"


def parse_writeup_json(text: str) -> dict:
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1]
        body = body.rsplit("```", 1)[0]
    start = body.find("{")
    end = body.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The model did not return a JSON object")
    payload = json.loads(body[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("The model did not return a JSON object")
    return payload


def normalize_writeup(payload: dict, papers: list[dict]) -> dict:
    """Keep a write-up that matches the website's fields, with ids chosen from ``papers``."""
    title = clean_text(str(payload.get("title", "")))
    abstract = str(payload.get("abstract", "")).strip()
    reason = str(payload.get("reason", "")).strip()
    if not title or not abstract or not reason:
        raise ValueError("The write-up is missing a title, abstract, or reason")

    allowed = [paper["id"] for paper in papers]
    allowed_set = set(allowed)
    builds_on: list[str] = []
    raw_builds = payload.get("builds_on") or []
    if not isinstance(raw_builds, list):
        raw_builds = []
    for item in raw_builds:
        paper_id = str(item).strip()
        if paper_id in allowed_set and paper_id not in builds_on:
            builds_on.append(paper_id)
    if not builds_on:
        builds_on = allowed[:2]
    return {
        "title": title,
        "abstract": abstract,
        "reason": reason,
        "builds_on": builds_on,
    }


def placeholder_writeup(query: str, papers: list[dict]) -> dict:
    """A write-up made from the surrounding titles, used when the LLM is unavailable."""
    left = papers[0]["title"]
    right = papers[min(len(papers) - 1, len(papers) // 2)]["title"]
    title = clean_text(f"Between {left} and {right}")
    if len(title) > 180:
        title = title[:177].rstrip() + "..."
    names = "; ".join(paper["title"] for paper in papers[:6])
    return {
        "title": title,
        "abstract": (
            f"This paper would sit in the empty space near “{query}”, between these "
            f"lines of work: {names}."
        ),
        "reason": (
            "These papers surround an empty region near the query, and no paper in "
            "the corpus sits at their midpoint."
        ),
        "builds_on": [paper["id"] for paper in papers[:2]],
    }


def _prompt(query: str, papers: list[dict], correction: str | None) -> str:
    lines = []
    for paper in papers:
        snippet = clean_text(paper.get("abstract", ""))[:ABSTRACT_SNIPPET_CHARS]
        lines.append(f"- id: {paper['id']}\n  title: {paper['title']}\n  abstract: {snippet}")
    papers_block = "\n".join(lines)
    correction_block = f"\n\nRevise the previous draft. {correction}\n" if correction else ""
    return f"""You are drafting the research paper that would fill one gap in arXiv computer science.

The visitor searched for: {query}

The gap is an empty spot surrounded by these real papers. The draft must be about the unoccupied space between them, not a summary of only one of them.
{correction_block}
{papers_block}

Return one JSON object and no other text. Use these keys:
- "title": a paper title
- "abstract": a short abstract of about 120 words
- "reason": one or two sentences on why this paper does not exist yet
- "builds_on": a JSON list of 2 to 4 ids copied from the papers above

Choose builds_on only from those ids."""


def deepseek_api_key() -> str:
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def _deepseek_message(payload: dict, api_key: str) -> str:
    request = urllib.request.Request(
        LLM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"DeepSeek returned {error.code}: {detail}") from error
    message = body["choices"][0]["message"]
    text = message.get("content") or ""
    if not text.strip():
        raise RuntimeError("DeepSeek returned an empty write-up")
    return text


def generate_writeup(query: str, papers: list[dict], correction: str | None = None) -> dict:
    """The only function that calls the LLM. Without an API key, it returns a placeholder."""
    api_key = deepseek_api_key()
    if not api_key:
        return placeholder_writeup(query, papers)

    payload = {
        "model": os.environ.get("LLM_MODEL", LLM_MODEL),
        "messages": [
            {"role": "system", "content": "You return one JSON object and no other text."},
            {"role": "user", "content": _prompt(query, papers, correction)},
        ],
        "max_tokens": LLM_MAX_TOKENS,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    try:
        text = _deepseek_message(payload, api_key)
    except RuntimeError as error:
        if "returned 400" not in str(error):
            raise
        payload.pop("thinking", None)
        payload.pop("response_format", None)
        text = _deepseek_message(payload, api_key)
    return normalize_writeup(parse_writeup_json(text), papers)


def abstract_is_in_gap(abstract_vector, midpoint, neighbor_vectors, factor: float) -> bool:
    """True when the abstract's vector lands inside the cloud of papers around the gap."""
    import numpy as np

    radius = float(np.linalg.norm(neighbor_vectors - midpoint, axis=1).max())
    distance = float(np.linalg.norm(np.asarray(abstract_vector) - midpoint))
    return distance <= max(radius, 1e-6) * factor
