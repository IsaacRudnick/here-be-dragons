"""Serve /topic, /gaps, /writeup, /search, and /paper on localhost, and the website at /.

Run from the repository root, after the indexes are built:

    python -m engine.server
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from .config import METHODS, REPO_ROOT
from .search import SearchEngine, load_env

load_env()
logger = logging.getLogger("engine")

app = FastAPI(title="Here Be Dragons")

_engine: SearchEngine | None = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return _engine


def _run(function, q: str, method: str, *more):
    if method not in METHODS:
        raise HTTPException(status_code=400, detail=f"method must be one of {METHODS}")
    try:
        return function(q, method, *more)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/topic")
def topic(q: str = Query(...), method: str = Query(...)):
    """The nearest papers of a query and its map position. No LLM call."""
    return _run(get_engine().topic, q, method)


@app.get("/gaps")
def gaps(q: str = Query(...), method: str = Query(...)):
    """The topic fields and the gaps. A gap without a saved write-up has no text. This starts no write-up."""
    return _run(get_engine().search_gaps, q, method)


@app.get("/writeup")
def writeup(q: str = Query(...), method: str = Query(...), gap: int = Query(...)):
    """Write gap number ``gap`` of /gaps now, or return its saved write-up. A gap that does not exist returns 404."""
    found = _run(get_engine().writeup, q, method, gap)
    if found is None:
        raise HTTPException(status_code=404, detail=f"No gap number {gap}")
    return found


@app.get("/search")
def search(q: str = Query(...), method: str = Query(...)):
    """The same response as /gaps, after every write-up is ready."""
    return _run(get_engine().search, q, method)


@app.get("/paper")
def paper(paper_id: str = Query(..., alias="id")):
    try:
        found = get_engine().paper(paper_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    if found is None:
        raise HTTPException(status_code=404, detail=f"No paper with id {paper_id}")
    return found


# The website folder comes last, so every route above wins over a file with the same path.
app.mount("/", StaticFiles(directory=REPO_ROOT / "website", html=True))


def main() -> None:
    import os

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    get_engine()
    host = os.environ.get("ENGINE_HOST", "127.0.0.1")
    port = int(os.environ.get("ENGINE_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
