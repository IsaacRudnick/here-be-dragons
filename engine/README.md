# Engine

This folder runs on every search. It finds research gaps near a query and returns them as JSON for the website.

A gap is a spot between nearby papers where the surrounding papers leave the middle empty. For each gap, the engine asks an LLM to draft the paper that could fill it. The same search code runs for SPECTER2 and for TF-IDF.

## Install

Use Python 3.10 or newer. Use the virtual environment at the repository root, the same one the data folder uses. From the repository root, on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r data\requirements.txt
python -m pip install -r engine\requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` and use forward slashes.

`encode_query` lives in `data/` and needs the packages in `data/requirements.txt`. The first SPECTER2 query also downloads the SPECTER2 model. `data/README.md` explains that download, including the Windows `WinError 1314` workaround.

Copy `engine/.env.example` to `engine/.env` and set `DEEPSEEK_API_KEY`. Without the key, searches still run and the write-ups are placeholders built from the surrounding paper titles.

## Input files

Put the data hand-off in `data/artifacts/`. The engine reads these files. Every row lines up with the paper table.

| File | What it holds |
| --- | --- |
| `documents.sqlite3` | The paper table: `arxiv_id`, `row_index`, `title`, `abstract` |
| `specter2_64.npy` | One 64-number SPECTER2 vector per paper |
| `tfidf_64.npy` | One 64-number TF-IDF vector per paper |
| `specter2_incremental_pca.joblib` | Loaded by `encode_query` |
| `vectorizer.joblib` | Loaded by `encode_query` |
| `tfidf_truncated_svd.joblib` | Loaded by `encode_query` |

`data/README.md` describes the same files. The website's map file is separate. It belongs in `website/data/`.

## Build the indexes

From the repository root, with the virtual environment active:

```powershell
python -m engine.build_index
```

This runs once. It writes `engine/indexes/specter2_tenth.npy` and `engine/indexes/tfidf_tenth.npy`. Each file holds the distance from every paper to its 10th nearest other paper. Rebuild it if the paper vectors change.

The command does not call the LLM.

## Run a search without the server

```powershell
python -m engine.search "robotic manipulation of thin objects" specter2
python -m engine.search "robotic manipulation of thin objects" tfidf
```

`--save-example` writes that response to `engine/example_response.json` and to `website/data/example_response.json`. The website's practice mode reads the copy under `website/data/`.

## Start the server

```powershell
python -m engine.server
```

The server listens on `http://127.0.0.1:8000`. The website's `ENGINE_URL` is already `http://localhost:8000`.

The first start loads both vector files and builds an exact search index in memory. That takes about a minute. Later searches reuse it until the process stops.

Docker is the other way to start it, for the final hosting work. From the repository root, after the indexes exist:

```powershell
docker build -f engine/Dockerfile -t here-be-dragons-engine .
docker run --rm -p 8000:8000 -v "%CD%\data\artifacts:/app/data/artifacts" -v "%CD%\engine\indexes:/app/engine/indexes" --env-file engine/.env here-be-dragons-engine
```

## Requests

Both requests return JSON. On an error, the status is not 200.

`GET /search?q=<text>&method=specter2`

`method` is `specter2` or `tfidf`.

```json
{
  "query": "robotic manipulation of thin objects",
  "method": "specter2",
  "nearest_papers": ["2101.01234"],
  "gaps": [
    {
      "title": "A robust robot playing-card handling system",
      "abstract": "We propose ...",
      "reason": "Cloth-handling papers and precise-picking papers do not cite each other.",
      "builds_on": ["2101.01234"],
      "papers": [
        {"id": "2101.01234", "title": "Learning to fold cloth"}
      ]
    }
  ]
}
```

- `nearest_papers` holds the 10 papers nearest the query, nearest first. The website draws the query star at their average map position.
- `gaps` holds up to 5 gaps, best first. `papers` holds the 10 real papers nearest the gap. `builds_on` holds ids from that list.

`GET /paper?id=<id>`

```json
{"id": "0704.0001", "title": "...", "abstract": "..."}
```

Use `?id=`, not `/paper/<id>`, because older arXiv ids contain a slash. An unknown id returns 404.

## What a search does

1. `encode_query` from `data/` turns the query into a 64-number vector.
2. An exact FAISS index returns the 400 nearest papers. Nearness is L2 distance on the 64-number vectors, the same code for both methods. The vectors are not renormalized.
3. Candidate spots are midpoints of pairs drawn from those 400 papers. A pair has to be far apart relative to the local density, and not so far apart that the papers are unrelated.
4. Each midpoint gets a score of emptiness × surroundedness × closeness. The numbers in that formula are in `engine/config.py`.
5. The highest-scoring spots become the gaps, skipping a spot when most of its surrounding papers were already used by a higher-scoring gap. The 10 papers nearest each midpoint, in the full corpus, are the papers around that gap.
6. One function, `generate_writeup` in `engine/llm.py`, asks DeepSeek (`deepseek-flash`) for the title, abstract, reason, and `builds_on` list. The abstract is encoded with `encode_query`. It is kept when that vector lands among the papers around the gap. A failed check gets one retry. Write-ups are saved in `engine/writeups.sqlite3`, keyed by the method and the surrounding paper ids, so a restart does not call the model again for the same gap.

## Test

From the repository root, build the indexes, start the server, and request:

```powershell
curl.exe "http://127.0.0.1:8000/search?q=robotic%20manipulation%20of%20thin%20objects&method=tfidf"
curl.exe "http://127.0.0.1:8000/paper?id=0704.0047"
```

Finding the neighboring papers is well under a second for TF-IDF once the vectorizer is loaded. The first SPECTER2 query loads the model and takes longer. Later SPECTER2 encodings are short. A search that asks DeepSeek for new write-ups waits on those calls, one gap after another. A repeated gap is read from `engine/writeups.sqlite3` and skips the call.

## Settings

Every tunable number is in `engine/config.py`. The API key and the optional host, port, and model override are in `engine/.env`.
