# Here Be Dragons

Here Be Dragons is a search engine for research gaps. A visitor types a research topic and sees a 2-D map of 699,120 arXiv computer science papers. A click on "Find gaps" returns up to 3 gaps near the topic. A gap is a spot that related papers surround, but where no paper sits. For each gap, Claude drafts the title and abstract of the paper that could fill it. A second Claude call checks the draft against the nearest real papers.

This is a team project for an Information Retrieval course.

![How the system works](docs/flowchart.png)

## Structure

| Folder | Owner | What it does |
| --- | --- | --- |
| [`data/`](data/README.md) | Ashlesha | Runs once. Builds the paper table, the paper vectors, and the map positions. |
| [`engine/`](engine/README.md) | Rio and Aditya | Runs on every search. Finds the gaps, asks Claude to write about them, and serves the website. |
| [`website/`](website/README.md) | Isaac | Shows the search box, the map, and the gaps. It is a static site with no build step. |
| `docs/` | | Holds the flowchart source (`flowchart.html`) and its render (`flowchart.png`). |

The data folder writes its files to `data/artifacts/`. The engine reads the paper table, the vectors, and the map positions (`map_points.json`) from there. The engine also imports `encode_query` from `data/`, which turns a search text into a vector. The website reads `map_points.json` from `website/data/`. The website calls the engine's `/topic`, `/gaps`, `/writeup`, and `/paper` requests.

## Get it running

1. Install Python 3.12 or newer.
2. From the repository root, create a virtual environment and install both requirements files. On macOS or Linux, run `source .venv/bin/activate` and use forward slashes.

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r data\requirements.txt
   python -m pip install -r engine\requirements.txt
   ```

3. Put the data files in `data/artifacts/`, and copy `map_points.json` from there to `website/data/`. The data files are not in the repository. Build them with the steps in [`data/README.md`](data/README.md). The build takes about 4.5 hours on a GPU.
4. Build the indexes:

   ```powershell
   python -m engine.build_index
   ```

5. Copy `engine/.env.example` to `engine/.env` and set `ANTHROPIC_API_KEY`. Without a key, searches still run, and each write-up is a placeholder made from the titles of nearby papers.
6. Start the server, and open `http://localhost:8000`:

   ```powershell
   python -m engine.server
   ```

[`engine/README.md`](engine/README.md) also covers Docker.
