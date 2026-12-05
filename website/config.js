// Every website setting is in this file.

// The engine address. "" is the server that serves these files: the engine's own server does that.
// Set it to "practice" to use the saved example response instead.
export const ENGINE_URL = "";

// The dot color: "umap" uses the 3 UMAP color numbers, "category" uses the arXiv category.
export const COLOR_BY = "umap";

// The query star sits at the "star" position that the engine sends. Set to false to hide it.
export const SHOW_QUERY_STAR = true;

// The input files. Copy them into website/data/ by hand (git ignores that folder).
export const MAP_FILE = "data/map_points.json";
export const EXAMPLE_FILE = "data/example_response.json";

// Topic labels over regions of the map. The file is optional: without it, the map has no labels.
// TODO: the names in this file are placeholders written with Claude's help, not by the build (data/map_regions.py finds the regions).
// The LLM API step will write the names later.
export const LABELS_FILE = "data/map_labels.json";

// Below this zoom, the map shows the labels of its large regions. From this zoom on, it shows the small regions.
// TODO: check LABEL_ZOOM again once the final labels exist. With the placeholder names, 3 shows about 29 small labels at once just above that zoom, which is busy but readable, and the topic and gap views show only 1 to 6.
export const LABEL_ZOOM = 3;

// The example searches. The start page shows each one as a button. A click runs that search.
// Chosen from 31 candidate searches: each one gives 3 gaps with both methods, its gap papers are on topic and are not surveys,
// and its 3 ideas differ from each other. The four come from four areas: robotics, image generation, distributed systems, databases.
export const EXAMPLE_QUERIES = [
	"robotic manipulation of thin objects",
	"text-to-image diffusion models",
	"distributed consensus protocols",
	"query optimization in databases",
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
export const ACCENT_COLOR = "#d03a2b"; // the gap lines and the pin marker
export const INK_COLOR = "#111111"; // the query star and the outlines of pointed-at dots

// While a search shows, every dot that is not a related paper keeps this share of its opacity (0 to 1).
// While one gap is selected, every dot that is not one of its papers keeps GAP_INACTIVE_OPACITY, so the area around the pin reads as empty.
// Chosen in the browser on 3 topic searches and 3 gap views. In the topic view, 0.15 makes the map's zones hard to see, and 0.35 makes the related papers blend into the map.
// In the gap view, 0.07 leaves almost no field around the gap, and 0.2 or 0.3 fill it with dots, so the middle no longer reads as empty.
export const INACTIVE_POINT_OPACITY = 0.25;
export const GAP_INACTIVE_OPACITY = 0.13;

// The related papers, and the papers of the selected gap, are drawn this many pixels wider than a plain dot.
// Chosen in the browser on 3 searches: at 1 the related papers fade into the map, and at 3 or 4 the gain is small while dense areas merge into blobs.
export const LIT_DOT_EXTRA = 2;

// A gap has a radius around its pin. The camera and the label placement use it. It is RING_PADDING x the distance from the pin to the 8th nearest of the gap's 10 papers,
// but at least RING_MIN_RADIUS and at most RING_MAX_RADIUS (map units; the map goes from -1 to 1).
// The 2 farthest papers may lie outside the radius. They stay lit.
// Example: the 8th nearest paper is 0.0129 from the pin, so the radius is 1.15 x 0.0129 = 0.0148.
export const RING_PADDING = 1.15;
export const RING_MIN_RADIUS = 0.008;
// 0.04 is above the widest gap the engine returns: every paper of a gap lies within 0.03 map units of the gap's center.
export const RING_MAX_RADIUS = 0.04;

// The selected gap draws a red line from each of its 10 papers to its pin.
// It also draws thin branch lines through the papers around the gap. Any paper of the map counts, not only the related papers.
// The papers are those within LINE_REACH x the gap's radius of the pin. If more than LINE_PAPER_COUNT lie inside, an even share stays.
// Each of those papers has one line to a "parent" paper that lies closer to the pin, so the lines branch like cracks in glass.
// A line is thicker and darker where more papers flow through it (see BRANCH_CLASSES in map.js).
// BRANCH_STRAIGHTNESS tells how much a paper prefers a parent that lies on the straight way to the pin. 0 picks the nearest paper that is closer to the pin.
// With a larger value, the branches head inward with smaller kinks. See drawBranches() in map.js for the cost.
// Chosen by eye on saved gap views. The camera makes the gap's radius about 22% of the free height, so a LINE_REACH of 2.2 ends the outer twigs near the top and bottom of the map.
// BRANCH_STRAIGHTNESS: 0 gave wandering roads in sparse views, and 3 gave branches that head toward the gap.
export const LINE_REACH = 2.2;
export const LINE_PAPER_COUNT = 400;
export const BRANCH_STRAIGHTNESS = 3;

// The camera. A search shows a square of TOPIC_VIEW_WIDTH map units around the star: 0.2 of the map's 2 units is 0.1 of its width.
// The radius of a selected gap fills GAP_VIEW_FILL of the free height of the map (the part the panel does not cover).
// The camera never shows less than GAP_VIEW_MIN_WIDTH map units, so a very small radius does not zoom to an empty screen.
// A camera move takes CAMERA_MOVE_MS. The page skips it for visitors who ask for less motion.
// Chosen in the browser on 3 searches and 3 gap views. TOPIC_VIEW_WIDTH: at 0.16 the circle of gap candidates touches the screen edge, and at 0.25 or 0.3 the related papers look small.
// GAP_VIEW_FILL: at 0.35 the gap looks small, and at 0.55 the outer papers of a gap move under the top bar or off the screen.
// Of 9 saved gap views, 1 reaches GAP_VIEW_MIN_WIDTH (its radius fills 0.35). It still looks right, so the limit stays.
// TODO: set CAMERA_MOVE_MS by feel in a live browser. A screenshot cannot show the speed of a move.
export const TOPIC_VIEW_WIDTH = 0.2;
export const GAP_VIEW_FILL = 0.45;
export const GAP_VIEW_MIN_WIDTH = 0.05;
export const CAMERA_MOVE_MS = 500;

// Star size in map units at the starting zoom (the map goes from -1 to 1).
// The star keeps the same screen size when the visitor zooms.
// Chosen in the browser on 3 searches with the real data: at 0.025 the star is hard to find in a dense group of related papers, at 0.02 it is smaller still, and at 0.045 it is clearly too large.
export const STAR_SIZE = 0.035;
