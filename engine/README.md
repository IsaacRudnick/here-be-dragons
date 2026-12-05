# Engine

The engine is a Python FastAPI server that runs on every search. It finds the gaps near a query and asks Claude to write about each gap. It also serves the `website/` folder, so one process runs the whole site. A gap is a spot that related papers surround, but where no paper sits. The same search code runs for both vector methods, `specter2` and `tfidf`.

## Install

Use Python 3.12 or newer, and the virtual environment at the repository root. From the repository root, on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r data\requirements.txt
python -m pip install -r engine\requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` and use forward slashes. The engine imports `encode_query` from `data/`, so it needs both requirements files. `data/README.md` explains the SPECTER2 model download.

Copy `engine/.env.example` to `engine/.env` and set `ANTHROPIC_API_KEY`. Without a key, searches run and each write-up is a placeholder.

## Input files

The engine reads these files from `data/artifacts/`. Every file with one row per paper uses the row order of the paper table.

| File | What it holds |
| --- | --- |
| `documents.sqlite3` | The paper table: id, title, abstract, first-submission date |
| `specter2_64.npy` | One 64-number SPECTER2 vector per paper |
| `tfidf_64.npy` | One 64-number TF-IDF vector per paper |
| `map_points.json` | The 2-D map position of every paper |
| `specter2_incremental_pca.joblib` | The model that `encode_query` loads for SPECTER2 |
| `vectorizer.joblib` | The model that `encode_query` loads for TF-IDF words |
| `tfidf_truncated_svd.joblib` | The model that `encode_query` loads to compress TF-IDF vectors |

## Build the indexes

From the repository root, with the virtual environment active:

```powershell
python -m engine.build_index
```

This runs once and does not call Claude. It writes two files to `engine/indexes/`, one for each method. Each file holds the distance from every paper to its 10th nearest paper. Run it again when the paper vectors change.

## Start the server

```powershell
python -m engine.server
```

The server listens on `http://127.0.0.1:8000` and also serves the website, so open `http://localhost:8000`. The first start takes about a minute, because it loads the vectors and builds the search index in memory. For Docker, build from the repository root and mount the data folders, because the image does not contain them. The commands below are for Windows Command Prompt:

```bat
docker build -f engine/Dockerfile -t here-be-dragons-engine .
docker run --rm -p 8000:8000 -v "%CD%\data\artifacts:/app/data/artifacts" -v "%CD%\engine\indexes:/app/engine/indexes" -v "%CD%\website\data:/app/website/data" --env-file engine/.env here-be-dragons-engine
```

## Run a search without the server

```powershell
python -m engine.search "robotic manipulation of thin objects" specter2
```

The command waits for every write-up and prints the response. The flag `--save-example` also saves it as `engine/example_response.json` and `website/data/example_response.json`.

## Requests

Every request takes `q` (the search text) and `method` (`specter2` or `tfidf`), except `/paper`. An unknown `method` or an empty `q` returns 400.

| Request | Returns | Usual time | Calls Claude |
| --- | --- | --- | --- |
| `GET /topic?q=&method=` | The nearest papers, the 700 related papers, and the map position of the query star | 0.1 s | No |
| `GET /gaps?q=&method=` | The `/topic` fields, up to 3 gaps with their papers and pin positions, and counts. A gap with a saved write-up also has its text. | 0.2 to 0.9 s | No |
| `GET /writeup?q=&method=&gap=` | The write-up of one gap, by its 0-based position in the `/gaps` list. An unknown position returns 404. | 7 to 23 s for a new gap, instant for a saved one | Yes |
| `GET /search?q=&method=` | The `/gaps` response with every write-up filled in | 7 to 23 s for a new search | Yes |
| `GET /paper?id=` | The title and abstract of one paper. An unknown id returns 404. | Not measured (one database read) | No |

`engine/example_response.json` is a saved real response of `/search`. The website calls `/topic`, `/gaps`, `/writeup`, and `/paper`, and does not call `/search`.

## How a search works

1. `encode_query` turns the query into a 64-number vector.
2. The engine finds the 700 papers nearest the query. These are the related papers.
3. The engine places the query star on the map, at a paper near the query that has many related papers around it.
4. The pool is the related papers near the star on the map. Only pool papers can form a gap, so every gap sits near the search. A pool that is too small returns no gaps.
5. The engine pairs pool papers that are neither close neighbors nor far apart. Each pair gives one candidate spot: the midpoint of the pair, moved to the mean of the pool papers nearest it.
6. The engine multiplies three metrics to get the score of a spot: emptiness, surroundedness, and closeness to the query.
7. For each high-scoring spot, the engine takes the 10 nearest pool papers that also sit close together on the map. It keeps up to 3 gaps that share few papers with each other.
8. The engine sets the pin of each gap, which is the map position where the website draws the gap. The pin is a position among the gap's 10 papers with no paper on it.

`engine/gaps.py` holds the gap code, and each of its docstrings gives the exact rule.

## Write-ups and cost

For each new gap, Claude drafts a title, an abstract, and a reason that no paper exists yet. A second call checks the draft against the real papers nearest to it. If a real paper covers the idea, the engine asks for one revision, and it keeps the revision only if the check improves. The engine saves each write-up in `engine/writeups.sqlite3`, so it writes each gap once.

There are two writers: `premium` (Sonnet 5.5 writes the draft) and `economy` (Haiku 5.5 writes the draft). Haiku 5.5 does the check in both. The engine picks the writer for each new write-up from the month's spend so far. `MONTHLY_BUDGET_USD` in `engine/config.py` sets the monthly budget. After the budget stop, new gaps get a placeholder write-up that says the budget is used up. Saved write-ups still appear.

## Known limits

- A vague query, such as "explaining the decisions of neural networks", returns generic papers, and its gaps are generic too.
- Papers fill the vector space near every query, so "empty" means that no paper sits at the spot and the check found no paper that covers the idea. It does not mean a large hole.
- The server has no rate limit. A public host needs one in front of it.
- Two requests at the same moment for the same new gap both call Claude.
- `engine/writeups.sqlite3` holds the saved write-ups and the month's spend. A Docker host must keep this file on a mounted folder, or the saved write-ups and the spend are lost when the container stops.

## Settings

Every setting is in `engine/config.py`. A comment above each setting says what it does and how its value was chosen.
