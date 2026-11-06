# Website: overview

- **Owner:** Isaac
- **Uses:** the map file from the data part. From the engine: the `/search` and `/paper` responses, the saved example response, and the saved demo searches.
- **Produces:** the search site and the course project page

The website is the part that users see. It shows a map of all papers, a search box, and the gaps that the engine finds.

## What to make

1. **Map.** Draw each paper as a dot at its map position. Use regl-scatterplot. It can draw more than 100,000 dots, and the user can pan and zoom.
2. **Search page.** Add a search box and a switch between SPECTER2 and TF-IDF. Show the 5 gaps as a list and as rings on the map. Put each ring at the average map position of the gap's nearby papers. Put a star at the average map position of the 10 papers nearest the query. For each gap, show the write-up and the links to the nearby papers on arXiv. When a visitor points at or clicks a dot, show that paper's title and abstract from `/paper`.
3. **Practice mode.** Load the saved example response from the engine. Then you can build the page before the engine is ready.
4. **Fallback.** If the engine does not respond, show the saved demo searches.
5. **Course project page.** Publish it on GitHub Pages. Show the main question and the results. Add a link to this repository with the setup steps, and a link to the data.

Keep the engine address in one setting. Then you change one line to switch between `localhost`, practice mode, and the hosted engine.

## Your choices

| Choice | Consider | Suggestion |
| --- | --- | --- |
| How to show a gap | A visitor must see where the gap is and which papers surround it. | A ring on the map and a card with the write-up |
| How to color the map | The data part gives 3 UMAP color numbers and the arXiv category of each paper. | Support both, with one setting to switch between them |
| How to build the page | The page must build to static files, so the engine is the only program anyone has to run. | Plain HTML and JavaScript |
| Where to host the search site | GitHub Pages holds only the course project page. The search site needs its own host. | Decide during the final hosting work |

## Hand-off

**From the data part,** you get `map_points.json`: the ID, map position, color numbers, and category of each paper. `data/OVERVIEW.md` gives the format.

**From the engine,** you get the `/search` and `/paper` responses, one saved example response, and about 20 saved demo searches. `engine/OVERVIEW.md` gives the format. To place a ring or the query star, match paper IDs to their map positions.

**Your output** is the site. In `website/README.md`, tell how to run the site and how to connect it to an engine.

## Deliverables

- [ ] `website/README.md`
- [ ] **Sun Nov 22:** the search page gets results from the engine on `localhost`
- [ ] **Wed Dec 2:** the site is complete
- [ ] **Wed Dec 9:** the course project page is on GitHub Pages
