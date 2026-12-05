# Website

The website is the part of Here Be Dragons that visitors use. It shows a search box and a map where each dot is one arXiv computer science paper. It also shows the gaps (up to 3) that the engine finds for a search. A gap is a spot that related papers surround but where no paper sits. The site is static: it has no build step. The Python engine in `engine/` serves it.

## How a visitor uses the site

1. **Search.** The visitor types a topic, or clicks an example search. A switch in the search box picks the method: SPECTER2 or TF-IDF. "Explore the map" opens the map without a search.
2. **Read the topic view.** The map lights the related papers and shows a star at the map position of the search. The panel on the right lists the nearest papers and has a "Find gaps" button.
3. **Find gaps.** The panel shows one card for each gap. Each card shows "Drafting the idea" until the write-up of that gap arrives. A write-up is the title and abstract of the paper that could fill the gap.
4. **Select a gap.** A click on a card selects the gap and shows it on the map. A click on an expanded card's title collapses it.
5. **Read a paper.** A click on a dot, or on a paper title in a card, opens the paper card. Resting the pointer on a dot shows its title.

Keyboard shortcuts: "/" focuses the search box, the arrow keys select a gap, Enter expands or collapses the selected card, and Escape closes the paper card.

## Run the site

1. Put the input files in `website/data/` (see [Input files](#input-files)).
2. Start the engine from the repository folder with `python -m engine.server`. [engine/README.md](../engine/README.md) explains the engine setup.
3. Open `http://localhost:8000`.

The engine serves the files in `website/`, so no second server runs. Opening `index.html` as a file does not work, because the browser loads the code files as modules only over HTTP. The page also needs internet access for the map library and the font.

## Input files

Git ignores `website/data/`. Copy the files into it by hand.

| File | Comes from | What it holds |
| --- | --- | --- |
| `map_points.json` | Data part | The ID, map position, color, and category of each paper. See [data/README.md](../data/README.md). |
| `example_response.json` | Engine | One saved search response with its write-ups, for practice mode. See [engine/README.md](../engine/README.md). |
| `map_labels.json` (optional) | `data/map_regions.py` | Topic labels over regions of the map. Without it, the map has no labels. See [data/README.md](../data/README.md). |

TODO: the label names in `map_labels.json` are placeholders written with Claude's help. The LLM API step will write the final names.

## Connect to an engine

`ENGINE_URL` in `config.js` sets where the page sends its requests. The default `""` is the server that serves the page. The value `"practice"` turns on practice mode: the page reads the saved example response and ignores the query, and the engine does not run. Any other value, such as `"http://localhost:8000"`, is the address of an engine. That engine must allow requests from other addresses (CORS), and the engine in this repository does not. The engine requests are `/topic`, `/gaps`, `/writeup`, and `/paper`. `engine.js` makes them.

## The address

The page keeps the search in the URL, so a copied link reopens the same search and gap. The "Copy link" button copies that link. The Back and Forward buttons of the browser move between views.

## How the map shows a search

- **Topic view.** The related papers stay bright and the other dots fade. A star marks the map position of the search.
- **Gap view.** Only the 10 papers of the selected gap stay bright. A dashed circle with the gap's number marks the missing paper.
- **Red lines.** One red line runs from each of the 10 papers to the missing paper.
- **Thin gray lines.** Each paper around the gap links to one paper that is closer to the missing paper, chosen to minimize the link's length plus a fraction of the straight-line distance that remains from there to the missing paper. A line is thicker where more papers' paths use it.

## Code files

| File | What it does |
| --- | --- |
| `index.html` | Holds the page layout. |
| `style.css` | Holds the page style. |
| `config.js` | Holds every setting. |
| `engine.js` | Gets results from the engine, or from the example file in practice mode. |
| `main.js` | Connects the page: the search, the panel and its cards, the paper card, and the URL. |
| `map.js` | Draws the dots, the labels, the star, and the selected gap. |

## Settings

Every setting is in `config.js`. A comment above each setting says what it does.
