// Every website setting is in this file.

// The engine address. Set it to "practice" to use the saved example response instead.
// Set it to "" when the engine's own server serves these files.
export const ENGINE_URL = "http://localhost:8000";

// The dot color: "umap" uses the 3 UMAP color numbers, "category" uses the arXiv category.
export const COLOR_BY = "umap";

// The query star sits at the average map position of the papers nearest the query (nearest_papers).
// Set to false to hide it.
export const SHOW_QUERY_STAR = true;

// The input files. Copy them into website/data/ by hand (git ignores that folder).
// Eventually we will have the website ask the engine for these and it will pass them forward, but for now copying is fine
// I (Isaac) will handle modifying this process (to use engine as an intermediary) when I set up our hosting
export const MAP_FILE = "data/map_points.json";
export const EXAMPLE_FILE = "data/example_response.json";

// Topic labels over regions of the map. The file is optional: without it, the map has no labels.
// TODO: the names in this file are placeholders written with Claude's help, not by the build (data/map_regions.py finds the regions).
// The LLM API step will write the names later.
export const LABELS_FILE = "data/map_labels.json";

// Below this zoom, the map shows the labels of its large regions. From this zoom on, it shows the small regions.
// TODO: tune LABEL_ZOOM in the browser once the final labels exist.
export const LABEL_ZOOM = 3;

// The example searches. The start page shows each one as a button. A click runs that search.
// TODO: replace these with real queries in the chosen arXiv categories before the demo.
export const EXAMPLE_QUERIES = [
	"robotic manipulation of thin objects",
	"efficient attention for long documents",
	"privacy in federated learning",
	"explaining the decisions of neural networks",
];

// How long the pointer must rest on a dot before the page asks the engine for details.
export const HOVER_DELAY_MS = 200;

// Levels per color channel for the UMAP colors. 8 levels give 8 x 8 x 8 = 512 colors.
export const UMAP_COLOR_LEVELS = 8;

// The lowest and highest value (0 to 255) of each UMAP color channel.
// 45 to 205 keeps every dot visible on the white map: no dot is near white or near black.
export const UMAP_COLOR_RANGE = [45, 205];

// Category colors. The categories are sorted A to Z and take these colors in order.
// No color is close to the red accent, so the gaps stay easy to see.
export const CATEGORY_COLORS = ["#3b6fd8", "#e5862a", "#2f9e6e", "#8b5bd6", "#1d9bb0", "#c9a227", "#8c6d4f", "#64748b"];

// Map colors. style.css uses the same values (--map, --accent, --text), so change both together.
export const MAP_BACKGROUND = "#ffffff";
export const ACCENT_COLOR = "#d03a2b"; // the gap rings and the selected gap's papers
export const INK_COLOR = "#111111"; // the query star and the outlines of pointed-at dots

// While papers are selected, the other dots keep this share of their opacity (0 to 1).
export const INACTIVE_POINT_OPACITY = 0.3;

// Ring widths in pixels. The rings are dashed. The selected ring is solid and wider.
export const RING_WIDTH = 2;
export const SELECTED_RING_WIDTH = 3.5;

// Star size in map units at the starting zoom (the map goes from -1 to 1).
// The star keeps the same screen size when the visitor zooms.
// TODO: tune STAR_SIZE when the real data arrives.
export const STAR_SIZE = 0.025;

// Extra space around the papers when the map zooms to a gap or to a search's results.
// TODO: tune ZOOM_PADDING when the real data arrives.
export const ZOOM_PADDING = 0.5;
