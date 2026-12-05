"""Write-ups for gaps. `ask_llm` is the only function that calls an LLM.

`generate_writeup` drafts one idea for a gap, checks it against the nearest real papers,
and revises it once if a real paper already covers it. The writer in engine/config.py
(WRITERS) sets the draft model. The month's spend picks the writer.
"""

from __future__ import annotations

import calendar
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from .config import (
    ABSTRACT_SNIPPET_CHARS,
    HARD_STOP_SHARE,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT_SECONDS,
    METHODS,
    MONTHLY_BUDGET_USD,
    NEARBY_COUNT,
    PREMIUM_SHARE,
    PRICES,
    VERIFY_COUNT,
    VERIFY_MODEL,
    WRITEUP_VERSION,
    WRITERS,
)
from .corpus import clean_text

logger = logging.getLogger("engine")

# The JSON shape of one write-up. The Claude API enforces it.
WRITEUP_SCHEMA = {
    "type": "object",
    "properties": {
        # The writer names the obvious idea first, so that it then proposes a different one. The engine drops this key.
        "obvious": {"type": "string"},
        "title": {"type": "string"},
        "abstract": {"type": "string"},
        "reason": {"type": "string"},
        "builds_on": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["obvious", "title", "abstract", "reason", "builds_on"],
    "additionalProperties": False,
}

# The JSON shape of the verifier's answer.
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "covered": {"type": "string", "enum": ["yes", "partly", "no"]},
        "by": {"type": "string"},
        "missing": {"type": "string"},
    },
    "required": ["covered", "by", "missing"],
    "additionalProperties": False,
}

# Verdict ranks. A higher number is better: no paper covers the idea.
VERDICT_RANK = {"no": 2, "partly": 1, "yes": 0}

SYSTEM = "You are a sharp research scientist. You return one JSON object and no other text."

_CLIENT = None


class WriteupStore:
    """Saved write-ups survive a restart, so the same gap is written only once.

    The same file holds one row for each month with the dollars spent on LLM calls.
    """

    def __init__(self, path: Path):
        self._connection = sqlite3.connect(path, check_same_thread=False)
        # Several requests use the store at the same time. The lock lets one thread use the connection at a time.
        self._lock = threading.Lock()
        self._run(
            """
            CREATE TABLE IF NOT EXISTS checked_writeups (
                cache_key TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                abstract TEXT NOT NULL,
                reason TEXT NOT NULL,
                builds_on TEXT NOT NULL,
                check_json TEXT
            )
            """
        )
        self._run("CREATE TABLE IF NOT EXISTS spend (month TEXT PRIMARY KEY, usd REAL NOT NULL)")

    def _run(self, sql: str, values: tuple = ()) -> list:
        """Run one SQL statement, save its change, and return its rows."""
        with self._lock:
            rows = self._connection.execute(sql, values).fetchall()
            self._connection.commit()
            return rows

    def get(self, cache_key: str) -> dict | None:
        rows = self._run(
            "SELECT title, abstract, reason, builds_on, check_json FROM checked_writeups WHERE cache_key = ?",
            (cache_key,),
        )
        if not rows:
            return None
        title, abstract, reason, builds_on, check_json = rows[0]
        writeup = {"title": title, "abstract": abstract, "reason": reason, "builds_on": json.loads(builds_on)}
        if check_json:
            writeup["check"] = json.loads(check_json)
        return writeup

    def put(self, cache_key: str, writeup: dict) -> None:
        check = writeup.get("check")
        self._run(
            "INSERT OR REPLACE INTO checked_writeups VALUES (?, ?, ?, ?, ?, ?)",
            (
                cache_key,
                writeup["title"],
                writeup["abstract"],
                writeup["reason"],
                json.dumps(writeup["builds_on"]),
                None if check is None else json.dumps(check),
            ),
        )

    def spent(self) -> float:
        """The dollars spent this month."""
        rows = self._run("SELECT usd FROM spend WHERE month = ?", (datetime.now().strftime("%Y-%m"),))
        return rows[0][0] if rows else 0.0

    def add_spend(self, usd: float) -> None:
        self._run(
            "INSERT INTO spend VALUES (?, ?) ON CONFLICT(month) DO UPDATE SET usd = usd + excluded.usd",
            (datetime.now().strftime("%Y-%m"), usd),
        )


def cache_key(method: str, paper_ids: list[str]) -> str:
    return f"v{WRITEUP_VERSION}|{method}|{','.join(sorted(paper_ids))}"


def writer_for(spent: float) -> str | None:
    """Return the writer name for a new write-up, or None after the hard stop."""
    if spent >= MONTHLY_BUDGET_USD * HARD_STOP_SHARE:
        return None
    now = datetime.now()
    month_passed = (now.day - 1 + now.hour / 24) / calendar.monthrange(now.year, now.month)[1]
    return "premium" if spent < MONTHLY_BUDGET_USD * PREMIUM_SHARE * month_passed else "economy"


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
            "the corpus sits in the middle."
        ),
        "builds_on": [paper["id"] for paper in papers[:2]],
    }


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def ask_llm(
    system: str,
    user: str,
    schema: dict,
    usage: dict,
    model: str,
    effort: str,
) -> dict:
    """Ask Claude. The API forces the answer to match `schema`. It returns that JSON object.

    `usage["usd"]` grows by the cost of this call.
    """
    import anthropic

    global _CLIENT
    if _CLIENT is None:
        _CLIENT = anthropic.Anthropic(timeout=LLM_TIMEOUT_SECONDS)
    response = _CLIENT.messages.create(
        model=model,
        max_tokens=LLM_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    price_in, price_out = PRICES[model]
    usage["usd"] += (response.usage.input_tokens * price_in + response.usage.output_tokens * price_out) / 1_000_000
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Claude stopped with {response.stop_reason} (request {response._request_id})")
    return json.loads("".join(block.text for block in response.content if block.type == "text"))


# ---------------------------------------------------------------- the writer


def _paper_lines(papers: list[dict]) -> str:
    return "\n".join(
        f"- id: {p['id']}\n  title: {p['title']}\n  abstract: {p['abstract'][:ABSTRACT_SNIPPET_CHARS]}"
        for p in papers
    )


def _draft_prompt(query: str, papers: list[dict], nearby: list[dict], revision: str = "") -> str:
    """The prompt that asks for one idea. `revision` is the text of _revision_text, or "" for the first draft."""
    return f"""The visitor searched for: {query}

The search names an area of research. On a map of papers, the real papers below surround one spot in that area, and no paper sits on the spot. Propose the ONE paper that belongs on the spot.

REAL PAPERS AROUND THE SPOT.
{_paper_lines(papers)}

EXISTING NEARBY WORK. These papers already exist. Do not propose any of them, or a close variant of them.
{_paper_lines(nearby)}
{revision}
How to choose the idea:
1. Start from the real papers around the spot, not from the search text. Sort them into two or three groups. A group is a set of papers that share a problem or a method.
2. Find something that one group has and another group lacks: a method, a signal, a kind of data, a guarantee, or an open question. The missing paper uses it to resolve one limitation that the other group leaves open. Do not summarize the papers.
3. The search text is not the idea. Do not turn the visitor's words into the title or the mechanism. The proposal must tell the visitor something that the search text does not already say. First write the obvious idea: the paper that a person proposes from the search text alone, without the real papers. Then propose a paper with a different central contribution. It must still be a paper that a person who made this search wants to read. Do not move to a distant application.
4. The real papers also exist. The central contribution must not be what any one of them already does, and it must not be a small variant of one.
5. Propose ONE central mechanism (the algorithm, the signal, the data structure, or the objective). Do not stack several components.
6. Prefer a key insight (a reformulation, a property that can be used, a failure that can be explained) over a mere combination of known components. An expert in the area must find the insight plausible.
7. Say what the mechanism makes possible that no listed paper can do, and how to evaluate it (data, metric, baseline).

How to write:
- Use plain words and short sentences. A computer scientist from another field must understand each sentence on the first read.
- Do not coin a name or an acronym for the method. Say what the method does.
- Do not write paper ids in the title, the abstract, or the reason. Refer to a paper by what it does.
- Do not write a vague integration such as "a unified framework" or "a holistic approach".

Return one JSON object with these keys:
- "obvious": one sentence with the obvious idea from rule 3. The paper that you propose must not be this idea or a variant of it.
- "title": one phrase of at most 14 words that says what the paper does. It has no colon, no coined name, and no acronym.
- "abstract": an abstract of 5 or 6 sentences and at most 130 words. Sentence 1 states the open problem. Then "We propose", with the one mechanism in plain words. Then one sentence with the key insight. Then what it makes possible. End with the evaluation.
- "reason": two sentences. Sentence 1 says what the groups of real papers around the spot already do. Sentence 2 says what none of them does.
- "builds_on": a JSON list of 2 to 4 ids copied from the real papers around the spot"""


def _verify_prompt(query: str, title: str, abstract: str, candidates: list[dict]) -> str:
    return f"""A visitor searched for: {query}

PROPOSED PAPER
Title: {title}
Abstract: {abstract}

REAL PAPERS that sit closest to the proposed paper
{_paper_lines(candidates)}

Does ONE of these real papers already do the central contribution of the proposed paper?
Return one JSON object with these keys:
- "covered": "yes" if one paper already does essentially this. "partly" if one paper does a major part of the central contribution. "no" if no single paper does a major part.
- "by": the id of that one paper, or "" when "covered" is "no".
- "missing": one or two sentences on what the proposed paper adds that these papers do not. If covered is "yes" or "partly", say what is already done and what is still open."""


def _revision_text(draft: dict, verdict: dict, covering: dict | None) -> str:
    cover = ""
    if covering:
        cover = (
            f"\nThe covering paper is {covering['id']}: {covering['title']}. "
            f"Abstract: {covering['abstract'][:ABSTRACT_SNIPPET_CHARS]}\n"
        )
    return f"""
REVISE THE PREVIOUS DRAFT. A reviewer found that existing work already covers it.
Previous title: {draft['title']}
Previous abstract: {draft['abstract']}
Reviewer verdict: {verdict['covered']}. {verdict['missing']}
{cover}Write a different idea in the same area. Do not just add a component to the previous idea. Its central contribution must differ from the covering paper's contribution. Use a different single mechanism, or resolve a different limitation that the covering paper leaves open. Stay on the visitor's topic.
"""


def _verify(engine, query: str, writeup: dict, usage: dict) -> tuple[dict, dict]:
    """Check one write-up against real papers. Returns the verdict and the checked papers by id.

    The write-up's title and abstract are encoded for both methods. The VERIFY_COUNT nearest
    papers for each method go to the LLM, which says whether one of them already does the idea.
    """
    text = f"{writeup['title']}. {writeup['abstract']}"
    rows: list[int] = []
    for method in METHODS:
        for row in engine.nearest(engine.encode(text, method), method, VERIFY_COUNT)[0]:
            if int(row) not in rows:
                rows.append(int(row))
    candidates = engine.papers(rows)
    prompt = _verify_prompt(query, writeup["title"], writeup["abstract"], candidates)
    verdict = ask_llm(SYSTEM, prompt, VERIFY_SCHEMA, usage, VERIFY_MODEL, "low")
    return verdict, {c["id"]: c for c in candidates}


def generate_writeup(
    engine, query: str, method: str, gap: dict, papers: list[dict], writer: str, usage: dict
) -> dict:
    """Write one idea for a gap, check it against real papers, and revise it once if needed.

    `gap` is a dict from engine/gaps.py. `papers` is a list of {"id", "title", "abstract"}, one for each
    paper of the gap. `writer` is a name in WRITERS. `usage["usd"]` grows by the cost of every call.

    Returns title, abstract, reason, builds_on, and `check`.
    `check` is {"verdict": "no" | "partly" | "yes", "checked": n, "closest": {"id", "title"} | None}.
    The verdict is the final verifier's answer, `checked` is how many distinct real papers that verifier saw,
    and `closest` is the paper it names. `check` is left out when the verifier failed.
    """
    draft_model, draft_effort = WRITERS[writer]
    taken = {int(row) for row in gap["rows"]}
    rows, _ = engine.nearest(gap["spot"], method, NEARBY_COUNT + len(taken))
    nearby = engine.papers([int(row) for row in rows if int(row) not in taken][:NEARBY_COUNT])

    def write(revision: str = "") -> dict:
        prompt = _draft_prompt(query, papers, nearby, revision)
        answer = ask_llm(SYSTEM, prompt, WRITEUP_SCHEMA, usage, draft_model, draft_effort)
        return normalize_writeup(answer, papers)

    chosen = write()
    verdict = checked = None
    try:
        verdict, checked = _verify(engine, query, chosen, usage)
        if verdict["covered"] != "no":
            revision = write(_revision_text(chosen, verdict, checked.get(verdict["by"])))
            new_verdict, new_checked = _verify(engine, query, revision, usage)
            if VERDICT_RANK[new_verdict["covered"]] > VERDICT_RANK[verdict["covered"]]:
                chosen, verdict, checked = revision, new_verdict, new_checked
    except Exception:
        # The draft is a good write-up already. A failed check must not lose it.
        logger.exception("The check or the revision failed. Keeping the draft.")

    if verdict is None:
        return chosen
    closest = checked.get(verdict["by"])
    check = {
        "verdict": verdict["covered"],
        "checked": len(checked),
        "closest": None if closest is None else {"id": closest["id"], "title": closest["title"]},
    }
    return {**chosen, "check": check}
