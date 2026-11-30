"""Serve /search and /paper on localhost.

Run from the repository root, after the indexes are built:

    python -m engine.server
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import METHODS
from .search import SearchEngine, load_env

load_env()
logger = logging.getLogger("engine")

app = FastAPI(title="Here Be Dragons")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

_engine: SearchEngine | None = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return _engine


@app.get("/search")
def search(q: str = Query(...), method: str = Query(...)):
    if method not in METHODS:
        raise HTTPException(status_code=400, detail=f"method must be one of {METHODS}")
    try:
        return get_engine().search(q, method)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/paper")
def paper(paper_id: str = Query(..., alias="id")):
    try:
        found = get_engine().paper(paper_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    if found is None:
        raise HTTPException(status_code=404, detail=f"No paper with id {paper_id}")
    return found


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
