# Engine: overview

- **Owners:** Rio and Aditya (you decide how to split the work)
- **Uses:** the paper table, the compressed vectors, and the `encode_query` function from `data/`
- **Produces:** the `/search` response in JSON, one saved example response, and about 20 saved demo searches, all for the website

The engine runs on every search. It finds the gaps near the query. Then it asks an LLM to write the paper that could fill each gap. The engine uses Python, so it can load the data files and call `encode_query` directly.

## What to make

0. **Build a search index** for each method, SPECTER2 and TF-IDF, from the compressed vectors. Do this once, before the first search. Also store the distance from each paper to its 10th nearest neighbor. This distance shows how crowded the area around the paper is.
1. **Receive a search.** A search has a query (the topic text) and a method.
2. **Turn the query into a vector.** Call `encode_query(query, method)` from `data/`. It returns a 64-number vector, made in the same way as the paper vectors.
3. **Find the 400 papers nearest to the query.**
4. **Find candidate spots** between pairs of these papers. Give each spot a score from three factors: how empty the spot is, whether papers surround it, and how close it is to the query.
5. **Keep the 5 spots with the highest scores.** These spots are the gaps. Add the 6 to 10 real papers around each gap.
6. **Get a write-up for each gap from an LLM.** A write-up has a title, a short abstract, the papers it builds on, and the reason the paper does not exist yet. Check that each write-up describes its gap. Save each write-up, so the LLM writes about each gap only once.

The numbers in these steps are starting values: 400, 5, the 10th neighbor, and the scoring formula. Put them in one config file and tune them. Put the API key in `.env`, and add a `.env.example` file that shows the variable names.

Put all LLM calls in one small function. Then you can change to a different model with one setting. Make the search code run without the web server, so you can test it alone. Use the same code for SPECTER2 and TF-IDF.

## Your choices

| Choice | Consider | Suggestion |
| --- | --- | --- |
| How to score candidate spots | The score decides which gaps the users see. | Multiply the three factors, then tune |
| How to check a write-up | The LLM can write about a topic that is not the gap. | Turn the abstract into a vector and make sure the vector is in the gap |
| Which LLM to use | Compare the cost, the speed, and the quality of short abstracts. A local model is also an option. | Claude Haiku 5.5 |
| How to find the nearest papers | The search must find the nearest 400 of 500,000 papers in much less than one second. | FAISS |
| How to serve `/search` | Any Python web framework that returns JSON on `localhost` is acceptable. | FastAPI |
| How to save write-ups | The saved write-ups must stay after a restart, so the LLM does not write about the same gap twice. | SQLite |
| How someone else starts the server | Isaac must start the server with one command during the final hosting work. | Docker |

## Hand-off

**From the data part,** you get the paper table, the compressed vectors (64 numbers per paper), and `encode_query`. `data/README.md` describes them. Also install the packages in `data/requirements.txt`, because `encode_query` needs them.

**To the website,** you give three items. All three use the same JSON format.

| Item | Contents |
| --- | --- |
| `/search` response | The 5 gaps for one query. For each gap: the write-up (title, abstract, papers it builds on, reason), and the ID and title of each nearby paper. |
| Saved example response | One real `/search` response in a file. The website uses it in practice mode, so give it to Isaac as soon as you have a first version. |
| Saved demo searches | About 20 queries with their responses. The website shows them if the server stops during the demo. |

The website finds where to draw each gap from the IDs of the nearby papers. So the engine does not need the map positions.

You choose the JSON format. In `engine/README.md`, describe the `/search` request and the response.

## Deliverables

- [ ] A command that builds the index, and a command that starts the server on `localhost`
- [ ] `engine/README.md`, `engine/requirements.txt`, and `engine/.env.example`
- [ ] One saved example response, given to Isaac
- [ ] **Sun Nov 15:** `/search` works on `localhost` with the sample. Placeholder write-ups are acceptable.
- [ ] **Wed Dec 2:** `/search` works on the full data with real write-ups. Save about 20 demo searches with their results. The website shows them if the server stops during the demo.
