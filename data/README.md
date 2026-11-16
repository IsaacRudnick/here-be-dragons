# Data

This folder turns the arXiv metadata snapshot into files that the engine and the website use. It also gives the engine one function, `encode_query`, that turns a search query into a vector.

## For the engine

### Get the files

Get the built `artifacts/` folder from Isaac, and put it at `data/artifacts/`. You can also build it yourself (see [Build the files](#build-the-files)).

The engine needs these 6 files. Every file with one row per paper uses the same row order.

| File | What it holds |
| --- | --- |
| `documents.sqlite3` | The paper table `documents`: `arxiv_id`, `row_index`, `title`, `abstract`, `first_submitted`, `categories` |
| `specter2_64.npy` | One 64-number SPECTER2 vector per paper, float32, shape `(papers, 64)` |
| `tfidf_64.npy` | One 64-number TF-IDF vector per paper, float32, shape `(papers, 64)` |
| `specter2_incremental_pca.joblib` | The model that compresses SPECTER2 vectors to 64 numbers. `encode_query` loads it. |
| `vectorizer.joblib` | The fitted TF-IDF vocabulary and word weights. `encode_query` loads it. |
| `tfidf_truncated_svd.joblib` | The model that compresses TF-IDF vectors to 64 numbers. `encode_query` loads it. |

The website needs one more file, `map_points.json`. Copy it to `website/data/`.

### Install the packages

Use Python 3.10 or newer. Use one virtual environment at the repository root for the engine and this folder. From the repository root, on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
```

On Windows, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r data\requirements.txt
```

Activate the environment again in each new terminal.

The engine does not need a GPU. On the CPU, the first SPECTER2 query takes about 6 s, because it loads the model. After that, each SPECTER2 query takes about 25 ms, and each TF-IDF query takes about 2 ms.

The first SPECTER2 query also downloads the model from Hugging Face. On Windows, the download can stop with `WinError 1314`. If it does, run this command once, and then try again:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/specter2', max_workers=1)"
```

The message "There are adapters available but none are activated for the forward pass" is harmless. The model shows it while it loads.

### Use the files

The code imports `config` and `src` from this folder. So add this folder to the Python path first.

```python
import sqlite3
import sys

import numpy as np

DATA_DIR = "/path/to/here-be-dragons/data"  # change to the path on your computer
sys.path.insert(0, DATA_DIR)
from src.query import encode_query

# Row i of each vector file belongs to the paper ids[i].
vectors = np.load(f"{DATA_DIR}/artifacts/specter2_64.npy")  # or tfidf_64.npy
papers = sqlite3.connect(f"{DATA_DIR}/artifacts/documents.sqlite3", check_same_thread=False)
ids = [row[0] for row in papers.execute("SELECT arxiv_id FROM documents ORDER BY row_index")]

# Turn a query into a 64-number vector. The method is "specter2" or "tfidf".
query = encode_query("robotic manipulation of thin objects", "specter2")  # float32, shape (64,)

# Get the title and abstract of one paper, for /paper.
title, abstract = papers.execute(
    "SELECT title, abstract FROM documents WHERE arxiv_id = ?", ("0704.0047",)
).fetchone()
```

- **The paper IDs** are strings, exactly as arXiv writes them, without a version, such as `"0704.0047"` or `"cs/0701001"`. `map_points.json` uses the same strings.
- **The query vectors** come from the same code and the same saved models as the paper vectors. So a query and a paper are in the same 64-number space.
- **The vectors** are not normalized to length 1.
- **`encode_query`** always reads its models from `data/artifacts/`. `ARTIFACTS_DIR` in `config.py` sets that path.
- **`check_same_thread=False`** lets the threads of a web server share one connection. Without it, Python's `sqlite3` module raises an error for each lookup from another thread.

### Which papers are in the table

The table holds each paper with a computer science category listed first, such as `cs.RO`. `CATEGORIES` in `config.py` lists the 40 categories. The table also leaves out papers first submitted after December 31, 2025, and papers with no title or abstract. It has one row per arXiv ID.

## Build the files

Only the person who builds the files needs this section. The build uses a GPU and takes about 4.5 hours for the full data. These steps are for Windows with an NVIDIA GPU. A Mac has no NVIDIA GPU, so SPECTER2 would run on the CPU there.

1. Remove the CPU-only PyTorch that `requirements.txt` installs on Windows:

   ```powershell
   python -m pip uninstall -y torch
   ```

2. Run `nvidia-smi`, and read the `CUDA UMD Version` in its header.
3. Install the newest PyTorch CUDA build that is not above that version. For example, version 13.3 takes `cu132`. The [PyTorch selector](https://pytorch.org/get-started/locally/) lists the builds.

   ```powershell
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
   ```

4. Check the GPU. This command must print `True`:

   ```powershell
   python -c "import torch; print(torch.cuda.is_available())"
   ```

5. From this `data/` folder, download the snapshot from Kaggle. The download needs no Kaggle account. The snapshot goes to `data/data/arxiv-metadata-oai-snapshot.json`, and git ignores it.

   ```powershell
   curl.exe -L -o arxiv.zip https://www.kaggle.com/api/v1/datasets/download/Cornell-University/arxiv
   python -c "import zipfile; zipfile.ZipFile('arxiv.zip').extractall('data')"
   Remove-Item arxiv.zip
   ```

6. From this `data/` folder, run the two build steps:

   ```powershell
   python -m src build --batch-size 32
   python -m src projections
   ```

The build cannot continue after a stop. A stop means a new start.

<sub>Times from one full build in November 2026: 699,120 papers, an NVIDIA RTX 3060 (12 GB), an Intel Core i7-12700K, and 64 GB of RAM. `build` took about 3 h 6 min. The paper table took 1.5 min, TF-IDF took 1.5 min, and SPECTER2 took 3 h 3 min (64 papers per second at `--batch-size 32`). `projections` took about 85 min. PCA and SVD took 6.5 min, each of the 3 UMAP runs took about 3 min, and t-SNE took 68 min (2,000 rounds) on all CPU cores.</sub>

### What the build does

- **`build`** reads the snapshot, keeps the papers in `CATEGORIES`, and writes the paper table. If an ID shows up more than once, it keeps the latest version. Then it fits TF-IDF on `title + " " + abstract`. Last, it computes a 768-number SPECTER2 vector for each paper with `allenai/specter2_base` and the `allenai/specter2` adapter.
- **`projections`** compresses the SPECTER2 vectors to 64 numbers with PCA, and the TF-IDF vectors with truncated SVD. Then it runs UMAP three times: 2D on SPECTER2, 2D on TF-IDF, and 3D on SPECTER2. The 3D run gives the map colors. Then t-SNE lays out the 64-number SPECTER2 vectors in 2D, and gives the map positions (`specter2_tsne.npy`). Last, it writes `map_points.json`.
- **Why t-SNE gives the map positions:** a visitor judges the map by the dots next to a paper. On the 2D UMAP map, a paper's nearest dot is typically its 4,273rd most similar paper out of 699,120, and 4 of its 10 nearest dots fall outside its most similar 1%. On the t-SNE map, the nearest dot is typically the 10th most similar paper, and fewer than 1 of 25 nearby dots falls outside the most similar 1%. Both maps keep the large-scale layout equally well.
- **Why t-SNE runs 2,000 rounds:** in each round, t-SNE moves every dot toward the dots of similar papers and away from the others. After 1,000 rounds, the nearest dot is typically the 36th most similar paper, and 4.7% of the 10 nearest dots fall outside the most similar 1%. After 2,000 rounds, these numbers are the 10th paper and 3.7%. The extra rounds take about 30 min.

The other files in `artifacts/` are the full-size vectors, the UMAP outputs and models, and a build summary (`manifest.json`). The engine does not use them. `src/storage.py` has lookup functions for them.

### Topic labels (optional)

The website can show topic names over regions of the map. The build does not make them yet.

1. From this `data/` folder, run `python map_regions.py`. It writes `artifacts/map_regions.json`: 24 large and 200 small regions of the map, each with its top words and 20 sample titles. It takes about 1 min.
2. Name each region in `artifacts/map_region_names.json`, as `{"1-0": "Algorithms and complexity", ...}`. TODO: the names are placeholders written with Claude's help for now. The LLM API step will write them.
3. Run `python map_regions.py` again. It writes `artifacts/map_labels.json`. Copy it to `website/data/`. TODO: commit the website code that draws the labels. Until then, the website ignores this file.

## Test

From this `data/` folder, on any system:

```bash
python -m unittest discover -s tests
```
