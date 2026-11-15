# ArXiv Information Retrieval Artifacts

This project creates reusable SPECTER2 and TF-IDF representations for ArXiv papers first submitted on or before **December 31, 2025**. The JSONL corpus is streamed during ingestion; output rows are ordered by source-file order after filtering.

## Data And Document Identity

The source file is `data/arxiv-metadata-oai-snapshot.json`, with one JSON object per line. The first entry in `versions` (`versions[0].created`) is treated as the original submission date. `update_date` is not used for filtering. The cutoff is inclusive. Malformed JSON, invalid or missing first-version dates, missing IDs, and missing or empty titles/abstracts are reported and skipped.

The unique key for every paper is its canonical, versionless ArXiv ID from the record's `id` field:

```python
from src.preprocessing import canonicalize_arxiv_id

arxiv_id = canonicalize_arxiv_id(paper["id"])
```

The shared `canonicalize_arxiv_id` function normalizes this ID (including removing a trailing version suffix) and uses it as the SQLite primary key and lookup key for every representation. If multiple JSONL records have the same canonical ID, the builder keeps one record: the highest version number wins, then the record with the latest version creation timestamp; if those also tie, the later JSONL line wins. The selected record supplies the title, abstract, first-submission date, and categories, and only one embedding row is generated. Each canonical ID keeps the row position of its first appearance in the source file. Different ArXiv IDs remain distinct even if their titles and abstracts are identical.

The ArXiv ID is the key, not model input. The title and abstract remain the paper content used to generate representations: TF-IDF uses `title + " " + abstract`; SPECTER2 input joins the title and abstract with the tokenizer's separator token, as specified by [AllenAI's SPECTER2 model card](https://huggingface.co/allenai/specter2) and [official repository](https://github.com/allenai/SPECTER2). Corpus and new-paper embedding use the same SPECTER2 input formatter.

## Model Procedure

The implementation uses the `allenai/specter2_base` encoder with the `allenai/specter2` proximity/retrieval adapter. AllenAI's documented procedure pools `last_hidden_state[:, 0, :]` (the CLS/first token), not the mean of token vectors. The model runs in evaluation mode under `torch.inference_mode()`, uses truncation at 512 tokens, batches documents, selects CUDA when available, and otherwise falls back to CPU. SPECTER2 vectors are float32 and are **not L2-normalized**. TF-IDF uses scikit-learn's default L2 normalization and float32 values.

## Installation

Use Python 3.10 or newer. From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first SPECTER2 run downloads the model and adapter from Hugging Face. For CUDA, install a PyTorch build compatible with the machine's CUDA setup using the [official PyTorch selector](https://pytorch.org/get-started/locally/) before installing the remaining requirements. CPU execution is supported but substantially slower.

## Generate Artifacts

From the project root, run:

```powershell
python -m src build --batch-size 32
```

Optional arguments:

```powershell
python -m src build --dataset data/arxiv-metadata-oai-snapshot.json --artifacts artifacts --batch-size 16 --device cuda --max-length 512
```

Omit `--device` for automatic CUDA/CPU selection. Reduce batch size if GPU memory is limited. Generation is intentionally opt-in; it processes the full 5.67 GB source snapshot and downloads model weights. Failures during reading, embedding, or vectorization leave previous outputs untouched. Final installation replaces files individually. A subsequent run starts from the beginning; batch-level resume is not implemented.

The build is also available as a Python function:

```python
from src.embeddings import make_embeddings

artifacts = make_embeddings(
	dataset_path="data/arxiv-metadata-oai-snapshot.json",
	artifacts_dir="artifacts",
	batch_size=32,
)
print(artifacts.document_count, artifacts.embedding_dimension)
```

## Build 64D And UMAP Artifacts

After the original vectors and TF-IDF matrix have been generated, run the separate projection stage:

```powershell
python -m src projections --projection-batch-size 4096 --umap-fit-sample-size 100000
```

This fits a 64-component `IncrementalPCA` for dense SPECTER2 in batches and a 64-component `TruncatedSVD` directly on sparse TF-IDF. It then fits two seeded 2D UMAP models using at most 100,000 rows each and transforms all documents in batches. The 64D reductions and UMAP coordinates are generated once and saved; lookup calls do not fit or transform models. UMAP is stochastic in general; the fixed `--random-state` makes this build reproducible for a given input, dependency stack, and hardware, though exact results can vary across library versions.

The UMAP getters return `[x, y, red, green, blue]`. `x` and `y` are learned coordinates; RGB values come from the first category listed in the ArXiv record, mapped to a fixed broad-family palette and normalized to `[0, 1]`. Current families are computer science (`cs`), mathematics (`math`), physics (including `hep-ph`, `astro-ph`, `cond-mat`, and related roots), quantitative biology (`q-bio`), quantitative finance (`q-fin`), statistics (`stat`), economics (`econ`), electrical engineering and systems (`eess`), and a neutral `other` fallback. For multi-category papers, the first listed category wins. Category family and color are descriptive metadata, not learned UMAP dimensions.

Projection artifacts are stored beside the original vectors:

- `specter2_64.npy` and `tfidf_64.npy`: float32 arrays with shape `(documents, 64)`.
- `specter2_umap.npy` and `tfidf_umap.npy`: float32 arrays with shape `(documents, 5)` containing XY plus category RGB.
- `category_rgb.npy`: shared RGB values, shape `(documents, 3)`.
- `specter2_incremental_pca.joblib`, `tfidf_truncated_svd.joblib`, and the two UMAP model files: fitted reducers for future transformations.

Projection generation requires the current SQLite schema, including the category column. If the index does not match it, rebuild the base artifacts from the source dataset before generating projections. The reduction and UMAP fitting steps require at least 64 documents and at least 64 TF-IDF features; UMAP requires at least three documents.

### Memory And Runtime

The dense array is written in batches through a NumPy memory map, and TF-IDF is stored as a compressed sparse matrix. Nevertheless, the full-corpus `TfidfVectorizer.fit_transform` requires all document strings and the fitted sparse corpus in memory. This can require many gigabytes of RAM for the complete snapshot, in addition to disk space for the output arrays and matrices. The SPECTER2 base is expected to produce 768-dimensional vectors; the implementation reads `hidden_size` from the loaded model and records the actual dimension in the manifest. Ensure adequate free disk space before starting. The large dataset and generated artifacts are excluded from Git.

## Artifacts

`artifacts/` contains:

- `specter2_embeddings.npy`: float32 dense matrix, memory-mappable, shape `(documents, embedding_dimension)`.
- `tfidf_matrix.npz`: compressed SciPy CSR matrix, shape `(documents, vocabulary_size)`.
- `documents.sqlite3`: canonical ArXiv ID primary key, row index, title, abstract, submission date, and categories.
- `vectorizer.joblib`: fitted `TfidfVectorizer` for consistent new-document transforms.
- `vocabulary.json` and `idf_weights.npy`: explicit vocabulary and IDF data.
- `manifest.json`: row count, model, pooling, cutoff, order, and normalization details.

The single SQLite `row_index` aligns the dense SPECTER2 and sparse TF-IDF rows. Dense vectors are memory-mapped on load. The TF-IDF CSR matrix is loaded into memory for efficient repeated row access. Artifact loading checks file presence, row counts, row-index continuity, embedding dimensions, and TF-IDF feature-space consistency.

## Use The APIs

Load the saved resources once. The loaded store can be passed explicitly to lookups; without it, the lookup helpers lazily load the default `artifacts/` directory. Precomputed lookups take an ArXiv ID, not title/abstract.

```python
from src.storage import load_embeddings
from src.specter2 import (
	get_paper_specter2,
	get_specter2_64,
	get_specter2_umap,
	make_paper_to_specter2,
)
from src.tfidf import (
	get_paper_tf_idf,
	get_tfidf_truncated,
	get_tfidf_umap,
	transform_new_document,
)

store = load_embeddings()
title = "A paper title"
abstract = "The paper abstract."
arxiv_id = "0708.0094"

# Precomputed rows; these do not run the SPECTER2 model or refit TF-IDF.
specter2_vector = get_paper_specter2(arxiv_id, store)
tfidf_row = get_paper_tf_idf(arxiv_id, store)
specter2_64 = get_specter2_64(arxiv_id, store)
tfidf_64 = get_tfidf_truncated(arxiv_id, store)
specter2_plot = get_specter2_umap(arxiv_id, store)
tfidf_plot = get_tfidf_umap(arxiv_id, store)

# Embed a new paper with the loaded-once SPECTER2 model and proximity adapter.
new_specter2_vector = make_paper_to_specter2(title, abstract)

# Transform a new paper in the already-fitted corpus vocabulary.
new_tfidf_row = transform_new_document(title, abstract, store)

# Retrieve all stored metadata and representations together (requires projections).
paper_record = store.get_paper_record(arxiv_id)
print(paper_record.title, paper_record.category)
print(paper_record.specter2_embedding.shape, paper_record.tfidf_vector.shape)
print(paper_record.specter2_umap, paper_record.tfidf_umap)
```

`get_paper_specter2` returns a one-dimensional NumPy vector. `get_paper_tf_idf` and `transform_new_document` return one-row CSR sparse matrices. Stored getters take an ArXiv ID (a version suffix is optional); a missing ID raises `KeyError`. Lookup does not silently compute a replacement. `make_paper_to_specter2(title, abstract)` and `transform_new_document(title, abstract, store)` use title and abstract to generate representations for new content; they do not look up an existing paper. `store.get_paper_record(arxiv_id)` returns a `PaperArtifactRecord` containing the canonical ID, title, abstract, categories, row index, original vectors, category RGB, both 64D vectors, and both UMAP values. This complete record requires the projection stage.

The two `*_64` getters return float32 arrays of shape `(64,)`; the two UMAP getters return float32 arrays of shape `(5,)`. They require the projection stage to have completed. Existing artifacts without projections can still serve the original full-dimension lookups, but projection getters raise an informative `FileNotFoundError` until projections are built.

`make_tf_idf(documents, output_dir=None)` is also available for fitting a separate corpus. Pass title-plus-abstract texts; it returns `(tfidf_vectors, vocabulary, idf_weights)` and, when `output_dir` is provided, saves the matrix, vectorizer, vocabulary, and IDF array:

```python
from src.tfidf import make_tf_idf

documents = ["Graph paper Abstract about graph retrieval.", "Neural paper Abstract about ranking."]
tfidf_vectors, vocabulary, idf_weights = make_tf_idf(documents, output_dir="my_tfidf")
```

## Rerun And Test

Rerun the build command after changing the source dataset or project cutoff. Outputs are built in a temporary directory and moved into place only after generation and validation succeed. For basic tests that do not download or load SPECTER2:

```powershell
python -m unittest discover -s tests
```

The tests cover canonical/versionless ID handling, latest-version deduplication, separate retrieval for papers with identical title/abstract text, first-version inclusive date filtering, aligned artifact rows, and TF-IDF row/vocabulary dimensions.