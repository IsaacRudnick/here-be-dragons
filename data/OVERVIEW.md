# Data: overview

- **Owner:** Ashlesha
- **Uses:** the arXiv metadata snapshot from Kaggle (`arxiv-metadata-oai-snapshot.json`)
- **Produces:** files for the engine and the website, and the `encode_query` function for the engine

The data part runs once. It turns 100,000 to 500,000 arXiv papers into vectors and map positions. The engine searches the compressed vectors. The website uses the map positions to draw each paper as a dot.

## What to make

1. **Download** the arXiv metadata snapshot from Kaggle.
2. **Choose the categories with the group** by Tue Nov 3. Before the group meets, post the paper count and a few example titles for each candidate category.
3. **Clean** the data. Keep only the chosen categories. Use the first submission date of each paper. Remove duplicate papers and papers with no abstract. The result is the paper table, with one row per paper.
4. **Compute SPECTER2 vectors** from the title and abstract of each paper. Each vector has 768 numbers.
5. **Compute TF-IDF vectors.** Each vector has one number per vocabulary word. Most of the numbers are zero. Save the fitted TF-IDF vectorizer (the vocabulary and the word weights).
6. **Compress** both vector types to 64 numbers per paper. Use PCA for SPECTER2 and truncated SVD for TF-IDF. Save the fitted PCA and SVD models.
7. **Write `encode_query(text, method)`.** This Python function takes a query and a method (SPECTER2 or TF-IDF). It returns the 64-number vector for the query. It loads the saved models from steps 5 and 6. Use the same code to encode the papers, so papers and queries always go through the same steps.
8. **Compute map positions** with UMAP: 5 numbers per paper to start. We may change this number later. The website uses the map positions only to draw the map. The engine does not use them.

Numbers such as 64 and 5 are starting values. Put them, the category list, and the file paths in one config file. Then you can change each value in one place.

**Categories.** Choose the categories before you compute vectors, because the vectors take the most time to compute. Choose categories that a general audience can understand, such as robotics. Then the audience at the demo can judge if a gap makes sense.

**SPECTER2.** SPECTER2 is a model that learned from citations. Papers that cite each other get vectors that are close together. This is the core idea of the project. You need a GPU to compute the vectors. A free Kaggle or Colab GPU is enough. Load the base model `allenai/specter2_base`, then add the `allenai/specter2` adapter.

**Why compress.** When each paper has hundreds of numbers, all papers are at about the same distance from each other. Then the engine cannot measure empty space. PCA first subtracts the average from each vector. For the TF-IDF vectors, this step changes the zeros to other numbers, and the data becomes too large. Truncated SVD does not do this step, so it works for TF-IDF.

## Your choices

| Choice | Consider | Suggestion |
| --- | --- | --- |
| How TF-IDF reads the text | The vocabulary size and the stop words decide which words count when TF-IDF compares papers. | scikit-learn `TfidfVectorizer` |
| How SPECTER2 encodes a query | A query is one line of text, not a title and an abstract. | Compare the `allenai/specter2_adhoc_query` adapter with the `allenai/specter2` adapter on a few test queries |
| How to load and filter the records | You load a few hundred thousand records each time you run the pipeline again. | pandas |
| How to store the paper table | The engine needs the rows in a fixed order. It must also load the table quickly. | Parquet |
| How to store the vectors | The engine loads the compressed vectors each time it starts. You keep the full-size vectors for reruns, and a dense array of full TF-IDF vectors is too large. | `.npy` for dense vectors, `.npz` for sparse TF-IDF vectors |
| How to structure the pipeline | You will run steps again when the categories or the settings change. | One script for each step. Each script reads files and writes files. |

## Hand-off

Give these items to the other teams. Each file with one row per paper uses the same row order as the paper table.

| Item | Contents | Who uses it |
| --- | --- | --- |
| Paper table | The ID, title, and abstract of each paper | Engine |
| Compressed SPECTER2 vectors | 64 numbers per paper | Engine |
| Compressed TF-IDF vectors | 64 numbers per paper | Engine |
| `encode_query(text, method)` | A Python function that returns the 64-number vector for a query. It loads the saved TF-IDF vectorizer, PCA model, and SVD model, and it runs SPECTER2. | Engine |
| Map positions | The paper ID and the UMAP numbers of each paper (5 to start) | Website |

The full-size vectors and the saved models stay inside `data/`. Only `encode_query` loads the saved models.

You choose the file formats. In `data/README.md`, give:

- a description of each file
- the input, the output, and the import line for `encode_query`

## Deliverables

- [ ] Scripts that run all steps, from the download to the files for the engine and the website
- [ ] `encode_query`, ready for the engine to import
- [ ] `data/README.md` and `data/requirements.txt`
- [ ] **Sun Nov 8:** sample release. All output files for hopefully at least 5,000 papers, and `encode_query`.
- [ ] **Wed Nov 18:** full release. All output files for all papers in the chosen categories.
