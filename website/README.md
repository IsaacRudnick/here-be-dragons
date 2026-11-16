# Website

The website is the part of Here Be Dragons that visitors use. It shows a search box, a map where each dot is one paper, and the 5 research gaps that the engine finds for a query. A research gap is a spot where related papers surround an area, but no paper sits in the middle.

## How a visitor uses the site

1. **The visitor types a topic** on the start page, or clicks an example search. A switch in the search box picks the method: SPECTER2 or TF-IDF.
2. **The gap panel opens on the right.** It shows one card for each gap. The map shows a red ring around each gap and a star among the papers nearest the query.
3. **A click on a gap card** shows the details of the gap and zooms the map to its ring.
4. **A click on a dot, or on a paper title in a card,** opens the paper card with the title and the abstract.

## Run the site

1. **Copy the input files.** Copy the files in [Input files](#input-files) into `website/data/`. Git ignores that folder, so each team member copies the files by hand. Create the folder if it does not exist.
2. **Start a web server.** Open a terminal in the repository folder and run:

   ```
   cd website
   python -m http.server 8080
   ```

3. **Open the page.** Go to `http://localhost:8080` in a browser.

Opening `index.html` as a file does not work. The browser loads the code files as modules, and it only does that over HTTP. The page also needs internet access, because it loads the map library and the font from the web.

If the map is empty, open the browser console. It names the file that did not load.

## Connect to an engine

Set `ENGINE_URL` in `config.js`:

- `"http://localhost:8000"` sends each search to an engine on your computer.
- `"practice"` uses the saved example response for every query. The engine does not run.
- `""` sends each search to the server that serves the page. Use it if the engine's own server also serves the files in `website/`.

The page uses two engine requests. `GET /search` returns the gaps for a query, and `GET /paper` returns the title and abstract of one paper. [engine/OVERVIEW.md](../engine/OVERVIEW.md) gives both formats.

With `python -m http.server`, the page and the engine run on different ports. Then the engine must allow requests from other addresses (CORS, cross-origin resource sharing), or the browser blocks its answers. If the engine's server also serves the page, CORS does not apply.

## Settings

All settings are in `config.js`. A comment above each setting tells what it does. Change a value there, then reload the page.

## Input files

Put these files in `website/data/`. The exact formats are in the OVERVIEW files of the teams that make them.

| File | Comes from | What the website uses it for | Format |
| --- | --- | --- | --- |
| `map_points.json` | Data | The ID, map position, color numbers, and arXiv category of each paper: one dot per paper | [data/OVERVIEW.md](../data/OVERVIEW.md), "The map file" |
| `example_response.json` | Engine | One saved `/search` response. Practice mode shows it for every query. | [engine/OVERVIEW.md](../engine/OVERVIEW.md), "The response format" |
| `map_labels.json` (optional) | Data | Topic labels over regions of the map. Without the file, the map has no labels. | A list of `{ "name", "level", "id", "size" }`: level 1 for large regions (shown zoomed out) and 2 for small ones, the ID of the paper the label sits on, and the region's paper count |

`data/map_regions.py` finds the regions and writes `map_labels.json`. TODO: the region names are placeholders written with Claude's help, not by the build. The LLM API step will write them.

The website finds each paper on the map by its ID. So the IDs must be the same strings in every input file and in every engine response.

## Code files

| File | What it does |
| --- | --- |
| `index.html` | Holds the page layout: the top bar, the start page text, the search box, and the map with the gap panel and the paper card over it. |
| `style.css` | Holds the page style: white and light gray, black text, and one red color for the gaps. Its colors are at the top of the file. |
| `config.js` | Holds every setting in one file. |
| `map.js` | Loads the map file, then draws the dots, the topic labels, the rings, the star, and the highlight ring. |
| `engine.js` | Gets results from the engine, or from the saved example file in practice mode. |
| `main.js` | Connects the page parts: the start page and its example searches, the search box, the gap panel, the paper card, the tooltip, and the URL. |
