# Here Be Dragons

Here Be Dragons is a search engine for research gaps. A user types a topic. The engine does not return existing papers. Instead, it returns the **gaps** near that topic. A gap is a spot in arXiv computer science where related papers surround an area, but no paper is in the middle. For each gap, an LLM writes a draft of the paper that could fill it.

This is a team project for an Information Retrieval course.

![How the system works](docs/flowchart.png)

## The three parts

| Folder | Owner | What it does | Details |
| --- | --- | --- | --- |
| `data/` | Ashlesha | Runs once. Downloads arXiv metadata, cleans it, and computes SPECTER2 and TF-IDF vectors for each paper. | [data/OVERVIEW.md](data/OVERVIEW.md) |
| `engine/` | Rio and Aditya | Runs on every search. Finds the gaps near the query and asks an LLM to write about each gap. | [engine/OVERVIEW.md](engine/OVERVIEW.md) |
| `website/` | Isaac | Shows a search box, a map of all papers, and the gaps that the engine finds. | [website/OVERVIEW.md](website/OVERVIEW.md) |

Each OVERVIEW file lists the choices that its owner makes. The whole group chooses the paper categories.

## How the parts connect

The parts connect in three places. Each team documents what it gives in its folder's `README.md`. The website needs fixed formats, so the formats for the website are already in the OVERVIEW files. If a format changes, tell the team that uses it.

| From | To | What | Format |
| --- | --- | --- | --- |
| Data | Engine | The paper table (one row per paper), the compressed vectors (64 numbers per paper), and the `encode_query` function | The data team chooses it, in `data/README.md` |
| Data | Website | `map_points.json`: the ID, map position, color numbers, and arXiv category of each paper | `data/OVERVIEW.md` |
| Engine | Website | The `/search` and `/paper` responses in JSON, one saved example response, and about 20 saved demo searches | `engine/OVERVIEW.md` |

**Paper IDs are the glue.** The website finds every paper on the map by its arXiv ID. So all three parts use the same ID strings, exactly as arXiv writes them, such as `"0704.0001"` or `"cs/0701001"`.

**Why `encode_query` is a function.** The engine must turn each query into a vector in exactly the same way that the data part turned the papers into vectors. If the two ways differ, the search gives bad results and shows no error. So the data part writes one function, `encode_query(text, method)`, and the engine calls it. The function returns the 64-number vector for the query.

During development, run everything on `localhost`.

## Schedule

Isaac needs the last week for the final hosting and integration work. So **every team must finish its part by Wed Dec 2**.

| Date | Who | Milestone |
| --- | --- | --- |
| Thu Oct 29 | All | Proposal presentation (course) |
| Tue Nov 3 | All | The group chooses the categories |
| Sun Nov 8 | Data | Sample release: all output files for about 5,000 papers, and `encode_query` |
| Sun Nov 15 | Engine | `/search` works on `localhost` with the sample |
| Wed Nov 18 | Data | Full release: all output files for all papers |
| Sun Nov 22 | Website | The search page gets results from the engine on `localhost` |
| **Wed Dec 2** | **All** | **Every team finishes its code and folder README** |
| Dec 2 to 9 | Isaac | Final hosting and integration |
| Wed Dec 9 | Isaac | Course project page on GitHub Pages (course) |
| Thu Dec 10 | All | Workshop presentation (course) |

## Ground rules

1. **Keep data and keys out of git.** The `.gitignore` file already ignores large files and `.env` files.
2. **Make each folder run on its own.** Each folder has its own `README.md`. Each Python folder also has its own `requirements.txt`. The one exception is `encode_query`. The engine imports it from `data/`, so the engine also installs the packages in `data/requirements.txt`.
3. **Document your output** in your folder's `README.md`.

## Using AI

If you are going to use AI, a great way to do it is to have it review your code. Check out [AGENTS.md](AGENTS.md) for a prompt that AI can use to review your code for good practices.
