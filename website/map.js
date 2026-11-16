// The map: draws every paper as a dot, and draws the gap rings and the query star.
//
// The library (regl-scatterplot) draws the dots with WebGL. It needs every position between -1 and 1,
// so normalizePositions() turns the raw t-SNE positions into these "map units".
// Rings, the star, and the highlight ring are "annotations": lines that the library draws over the dots,
// in the same map units. Every change to them goes through redraw().
// main.js calls the exported functions: initMap, showResults, selectGap, highlightPaper, clearResults.
import createScatterplot from 'https://cdn.jsdelivr.net/npm/regl-scatterplot@1.16.0/+esm';
import {
  MAP_FILE, LABELS_FILE, LABEL_ZOOM, COLOR_BY, UMAP_COLOR_LEVELS, UMAP_COLOR_RANGE, CATEGORY_COLORS, SHOW_QUERY_STAR,
  MAP_BACKGROUND, ACCENT_COLOR, INK_COLOR, INACTIVE_POINT_OPACITY,
  RING_WIDTH, SELECTED_RING_WIDTH, STAR_SIZE, ZOOM_PADDING,
} from './config.js';

const DOT_SIZE = 2; // dot width in pixels at zoom 1. With 700,000 papers, wider dots hide the gaps between topics.
const RING_CORNERS = 48; // a ring is a polygon with this many corners, which looks like a circle
const STAR_POINTS = 5; // 5 outer tips and 5 inner corners make 10 corners
const STAR_INNER_RATIO = 0.45; // inner corners sit at 45% of the tip distance

let scatterplot = null; // the library's map object
let mapCanvas = null;
let ids = []; // the paper ID of each dot, in the order of the map file
let idToIndex = new Map(); // paper ID -> dot index, to find papers on the map
let positions = []; // [x, y] of each paper in map units
let rings = []; // one { centerX, centerY, radius, indices } per gap; indices are the dots of the gap's papers
let selectedGap = -1; // the number of the selected ring, or -1
let starCenter = null; // the query star's [x, y], or null
let highlightedPosition = null; // [x, y] of the paper that a gap card row points at, or null
let zoom = 1; // the camera zoom when the star and the highlight ring were last drawn
let getCoveredWidth = () => 0; // pixels on the right of the map that a panel covers (main.js gives this)

// ---------- Loading and coloring the dots ----------

// Read the map file. This is the only function in map.js that reads a file.
async function loadMapFile() {
  const reply = await fetch(MAP_FILE);
  if (!reply.ok) throw new Error(`Could not load ${MAP_FILE}`);
  return reply.json();
}

// Smallest and largest value of a list. A loop is safe for very long lists.
function minMax(list) {
  let min = Infinity, max = -Infinity;
  for (const value of list) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return [min, max];
}

// Turn raw positions into map units: center each axis, then multiply both axes by one scale,
// 2 / (the larger range), so the map keeps its shape.
// Example: x from -4 to 16 and y from 2 to 12 give the scale 2 / 20 = 0.1, and (-4, 2) becomes (-1, -0.5).
function normalizePositions(xs, ys) {
  const [xMin, xMax] = minMax(xs);
  const [yMin, yMax] = minMax(ys);
  const largerRange = Math.max(xMax - xMin, yMax - yMin);
  const scale = 2 / (largerRange || 1); // || 1: if all papers sit at one point, the range is 0, so do not divide by 0
  const xCenter = (xMin + xMax) / 2;
  const yCenter = (yMin + yMax) / 2;
  return xs.map((x, i) => [(x - xCenter) * scale, (ys[i] - yCenter) * scale]);
}

// The library colors each dot from a list of colors (the palette).
// valueA is the library's name for the list that gives each dot's position in the palette.
//
// UMAP colors: each paper has 3 color numbers from UMAP. The 1st sets red, the 2nd green, and the 3rd blue.
// Each number becomes a level from 0 to levels - 1. The 3 levels then give one palette position,
// like the digits of a 3-digit number in base `levels`.
// Example with 8 levels: red level 2, green level 5, and blue level 1 give the position
// 2 x 8 x 8 + 5 x 8 + 1 = 169, and palette[169] is the color with those 3 levels.
// These colors have no legend.
function umapColors(colorNumbers) {
  const levels = UMAP_COLOR_LEVELS;

  // The smallest and largest value of each color number over all papers: one [min, max] each for red, green, blue.
  const channelRanges = [0, 1, 2].map((channel) => minMax(colorNumbers.map((paperNumbers) => paperNumbers[channel])));

  // Turn one color number into a level. The smallest value gets level 0, and the largest gets level levels - 1.
  // Example with 8 levels and the range 0 to 1: the value 0.5 gives 0.5 x 7 = 3.5, which rounds to level 4.
  const toLevel = (value, channel) => {
    const [min, max] = channelRanges[channel];
    const fraction = max > min ? (value - min) / (max - min) : 0; // 0 to 1; 0 if all values are equal (no divide by 0)
    return Math.round(fraction * (levels - 1));
  };

  const valueA = colorNumbers.map((paperNumbers) => {
    const [redLevel, greenLevel, blueLevel] = paperNumbers.map(toLevel);
    return redLevel * levels * levels + greenLevel * levels + blueLevel;
  });

  // Turn a level into 2 hex digits. Level 0 gives the lowest channel value, and level levels - 1 gives
  // the highest (see UMAP_COLOR_RANGE). Example with 8 levels and [45, 205]: level 3 gives
  // 45 + (3 / 7) x 160 = 114, which is "72" in hex.
  const [lowest, highest] = UMAP_COLOR_RANGE;
  const levelToHex = (level) => {
    const channelValue = Math.round(lowest + (level / (levels - 1)) * (highest - lowest));
    return channelValue.toString(16).padStart(2, '0'); // padStart adds a leading 0 to values below 16
  };

  // List every color in the same order as the position formula: blue changes fastest, red slowest.
  // So the color at position 169 has red level 2, green level 5, and blue level 1.
  const palette = [];
  for (let redLevel = 0; redLevel < levels; redLevel++)
    for (let greenLevel = 0; greenLevel < levels; greenLevel++)
      for (let blueLevel = 0; blueLevel < levels; blueLevel++)
        palette.push(`#${levelToHex(redLevel)}${levelToHex(greenLevel)}${levelToHex(blueLevel)}`);
  return { valueA, palette, legend: [] };
}

// Category colors: one color per category, with the categories sorted A to Z. The legend lists them.
// categories holds each paper's first arXiv category, such as "cs.LG".
// With 8 colors, the 9th category takes the 1st color again (8 % 8 = 0).
function categoryColors(categories) {
  const categoryNames = [...new Set(categories)].sort(); // each category once, A to Z
  const palette = categoryNames.map((_name, i) => CATEGORY_COLORS[i % CATEGORY_COLORS.length]);
  const valueA = categories.map((name) => categoryNames.indexOf(name));
  return { valueA, palette, legend: categoryNames.map((name, i) => [name, palette[i]]) };
}

// Fill the legend with one row per [name, color]. An empty list hides the legend.
function fillLegend(legendElement, legend) {
  legendElement.replaceChildren();
  for (const [name, color] of legend) {
    const square = document.createElement('span');
    square.style.cssText = `display:inline-block;width:10px;height:10px;margin-right:6px;background:${color}`;
    const row = document.createElement('div');
    row.append(square, name);
    legendElement.append(row);
  }
  legendElement.hidden = legend.length === 0;
}

// Load the map file and draw every paper as a dot. The handlers come from main.js:
// onHover(id) and onLeave() run the tooltip, onClick(id) opens the paper card,
// and coveredWidth() tells how many pixels of the map the gap panel covers.
export async function initMap(canvas, legendElement, { onHover, onLeave, onClick, coveredWidth }) {
  mapCanvas = canvas;
  getCoveredWidth = coveredWidth;
  const data = await loadMapFile();
  ids = data.id;
  idToIndex = new Map(ids.map((id, i) => [id, i]));
  positions = normalizePositions(data.x, data.y);
  const colors = COLOR_BY === 'category' ? categoryColors(data.category) : umapColors(data.color);
  fillLegend(legendElement, colors.legend);

  // The width and height default to 'auto', so the plot fills the canvas and follows resizes.
  scatterplot = createScatterplot({
    canvas,
    pointSize: DOT_SIZE,
    colorBy: 'valueA',
    pointColor: colors.palette,
    backgroundColor: MAP_BACKGROUND,
    // The library uses each dot's own color for selection and hover unless it gets
    // one selection color and one hover color for every color in the palette.
    pointColorActive: colors.palette.map(() => ACCENT_COLOR),
    pointColorHover: colors.palette.map(() => INK_COLOR),
    opacityInactiveScale: INACTIVE_POINT_OPACITY,
  });
  await scatterplot.draw({
    x: positions.map((p) => p[0]),
    y: positions.map((p) => p[1]),
    valueA: colors.valueA,
  });

  // Library events: the pointer enters a dot, leaves it, or clicks it (a click selects one dot).
  scatterplot.subscribe('pointover', (index) => onHover(ids[index]));
  scatterplot.subscribe('pointout', () => onLeave());
  scatterplot.subscribe('select', ({ points }) => {
    if (points.length === 1) onClick(ids[points[0]]);
  });

  // Move the topic labels with the map.
  scatterplot.subscribe('view', ({ camera }) => {
    labelZoom = camera.scaling[0];
    scheduleLabels();
  });
  loadLabels().catch(() => {}); // the labels file is optional

  // Keep the star and the highlight ring at the right screen size:
  // draw them again when the zoom changes by more than 10%.
  scatterplot.subscribe('view', ({ camera }) => {
    const newZoom = camera.scaling[0];
    if (Math.abs(newZoom / zoom - 1) < 0.1) return;
    zoom = newZoom;
    if (starCenter || highlightedPosition) redraw();
  });
}

// ---------- Topic labels ----------

// Each label sits on one paper's dot (its "anchor"), so the library can tell where the label is on screen.
// The labels file holds one { name, level, id, size } per region: level 1 regions are large, level 2 small,
// id is the anchor paper, and size is the region's number of papers.
let labels = []; // { name, level, index, size, element, width, height }, the bigger regions first
let labelZoom = 1; // the camera zoom at the last view change
let labelFrame = 0; // the waiting animation frame of a label update, or 0

async function loadLabels() {
  const reply = await fetch(LABELS_FILE);
  if (!reply.ok) return; // no labels file: the map has no labels
  const regions = await reply.json();
  const layer = document.createElement('div');
  layer.id = 'label-layer';
  mapCanvas.parentElement.append(layer);
  labels = regions
    .map((region) => ({ ...region, index: idToIndex.get(region.id) }))
    .filter((label) => label.index !== undefined)
    .sort((a, b) => b.size - a.size);
  for (const label of labels) {
    label.element = document.createElement('div');
    label.element.className = `map-label level-${label.level}`;
    label.element.textContent = label.name;
    layer.append(label.element);
    // Measure each label once, while it is still visible.
    label.width = label.element.offsetWidth;
    label.height = label.element.offsetHeight;
  }
  placeLabels();
}

// Update the labels at most once per drawn frame, however many view changes arrive.
function scheduleLabels() {
  if (labelFrame || labels.length === 0) return;
  labelFrame = requestAnimationFrame(() => {
    labelFrame = 0;
    placeLabels();
  });
}

// Show the labels of one level at their anchors' screen positions. Skip a label that would leave the map
// or cover a label already shown, so the label of a bigger region wins.
function placeLabels() {
  const level = labelZoom < LABEL_ZOOM ? 1 : 2;
  const shown = []; // the boxes of the labels shown so far
  for (const label of labels) {
    let show = label.level === level;
    if (show) {
      const [x, y] = scatterplot.getScreenPosition(label.index);
      const box = { left: x - label.width / 2, top: y - label.height / 2 };
      box.right = box.left + label.width;
      box.bottom = box.top + label.height;
      const inside = box.left >= 0 && box.top >= 0 && box.right <= mapCanvas.clientWidth && box.bottom <= mapCanvas.clientHeight;
      const covers = shown.some((other) => box.left < other.right && box.right > other.left
        && box.top < other.bottom && box.bottom > other.top);
      show = inside && !covers;
      if (show) {
        shown.push(box);
        label.element.style.transform = `translate(${box.left}px, ${box.top}px)`;
      }
    }
    label.element.hidden = !show;
  }
}

// ---------- Rings, the star, and the highlight ring ----------

// The dot indices of some paper IDs. IDs that are not on the map are skipped.
function indicesOf(paperIds) {
  return paperIds.map((id) => idToIndex.get(id)).filter((i) => i !== undefined);
}

// The average map position of some papers.
function averagePosition(indices) {
  const x = indices.reduce((sum, i) => sum + positions[i][0], 0) / indices.length;
  const y = indices.reduce((sum, i) => sum + positions[i][1], 0) / indices.length;
  return [x, y];
}

// A ring around some papers. Its center is their average position. Its radius is their average
// distance from that center, so the ring passes through the middle of the papers around the gap.
function makeRing(indices) {
  // An empty ring keeps rings[i] matched to gap number i.
  if (indices.length === 0) return { centerX: 0, centerY: 0, radius: 0, indices };
  const [centerX, centerY] = averagePosition(indices);
  const distances = indices.map((i) => Math.hypot(positions[i][0] - centerX, positions[i][1] - centerY));
  const radius = distances.reduce((sum, d) => sum + d, 0) / indices.length;
  return { centerX, centerY, radius, indices };
}

// The [x, y] of one corner of a ring. Corner 0 sits to the right of the center.
// Each next corner turns 360 / RING_CORNERS degrees around the center (7.5 degrees for 48 corners).
function corner(ring, cornerNumber) {
  const angle = (2 * Math.PI * cornerNumber) / RING_CORNERS;
  return [ring.centerX + ring.radius * Math.cos(angle), ring.centerY + ring.radius * Math.sin(angle)];
}

// A solid ring: one closed line through all corners.
function solidRing(ring) {
  const vertices = [];
  // The last corner number, RING_CORNERS, is at the same place as corner 0, so it closes the line.
  for (let cornerNumber = 0; cornerNumber <= RING_CORNERS; cornerNumber++) vertices.push(corner(ring, cornerNumber));
  return [vertices];
}

// A dashed ring: one short line from each even corner to the next corner (48 / 2 = 24 dashes).
function dashedRing(ring) {
  const dashes = [];
  for (let cornerNumber = 0; cornerNumber < RING_CORNERS; cornerNumber += 2) {
    dashes.push([corner(ring, cornerNumber), corner(ring, cornerNumber + 1)]);
  }
  return dashes;
}

// A closed line for a star with 10 corners. The even corners are the 5 tips, and the odd corners
// are the 5 inner corners. Each corner turns 180 / 5 = 36 degrees from the one before.
// Dividing by the zoom keeps the star's screen size the same at every zoom.
function makeStar([centerX, centerY]) {
  const tipDistance = STAR_SIZE / zoom;
  const vertices = [];
  // The last corner number, STAR_POINTS * 2, is at the same place as corner 0, so it closes the line.
  for (let cornerNumber = 0; cornerNumber <= STAR_POINTS * 2; cornerNumber++) {
    const distance = cornerNumber % 2 === 0 ? tipDistance : tipDistance * STAR_INNER_RATIO;
    const angle = Math.PI / 2 + (Math.PI * cornerNumber) / STAR_POINTS; // first tip points up
    vertices.push([centerX + distance * Math.cos(angle), centerY + distance * Math.sin(angle)]);
  }
  return vertices;
}

// Pixels on screen for one map unit at the current zoom.
// At zoom 1, the map's 2 units fill the shorter side of the canvas.
function pixelsPerUnit() {
  return (Math.min(mapCanvas.clientWidth, mapCanvas.clientHeight) / 2) * zoom;
}

// The radius of a dot on screen, in pixels. The library grows dots by asinh(zoom) / asinh(1)
// above zoom 1 (its default "asinh" point scale mode). At zoom 1 or below, the size follows the zoom.
// Example: at zoom 20, a dot is 2 x asinh(20) / asinh(1) = 2 x 3.69 / 0.88 = 8.4 pixels wide.
function dotRadius() {
  const growth = zoom > 1 ? Math.asinh(zoom) / Math.asinh(1) : zoom;
  return (DOT_SIZE / 2) * growth;
}

// Draw all rings, the star, and the highlight ring. The selected ring is solid and wider; the others are dashed.
function redraw() {
  const lines = [];
  rings.forEach((ring, gapNumber) => {
    if (ring.indices.length === 0) return; // a gap with no papers on the map has no ring
    const isSelected = gapNumber === selectedGap;
    const ringLines = isSelected ? solidRing(ring) : dashedRing(ring); // 1 closed line, or 24 dashes
    for (const vertices of ringLines) {
      lines.push({ vertices, lineColor: ACCENT_COLOR, lineWidth: isSelected ? SELECTED_RING_WIDTH : RING_WIDTH });
    }
  });
  if (starCenter) lines.push({ vertices: makeStar(starCenter), lineColor: INK_COLOR, lineWidth: RING_WIDTH });
  if (highlightedPosition) {
    // A thin ring 7 px outside the dot: 3 px for the dot's red selection outline and 4 px of space.
    // Pixels divided by pixels per map unit give the radius in map units.
    const radius = (dotRadius() + 7) / pixelsPerUnit();
    const [highlightLine] = solidRing({ centerX: highlightedPosition[0], centerY: highlightedPosition[1], radius });
    lines.push({ vertices: highlightLine, lineColor: INK_COLOR, lineWidth: 2 });
  }
  scatterplot.drawAnnotations(lines);
}

// Zoom so that the papers fill the part of the map that no panel covers.
// The box around the papers grows by ZOOM_PADDING. Then it grows to the right by the covered share,
// so the papers sit left of the panel. Example: a panel covers 31% of the width, so the box
// becomes 1 / (1 - 0.31) = 1.45 times wider. The library centers the box and fits it in the view.
function zoomTo(indices) {
  if (indices.length === 0) return;
  const [xMin, xMax] = minMax(indices.map((i) => positions[i][0]));
  const [yMin, yMax] = minMax(indices.map((i) => positions[i][1]));
  const paddingScale = 1 + ZOOM_PADDING;
  const width = Math.max(xMax - xMin, 0.01) * paddingScale; // 0.01: a minimum size for a single paper
  const height = Math.max(yMax - yMin, 0.01) * paddingScale;
  // The share of the map width that the panel covers, such as 0.31.
  // At most half: above that, centering the wider box no longer keeps the papers left of the panel.
  const coveredShare = Math.min(0.5, getCoveredWidth() / mapCanvas.clientWidth);
  // The lower-left corner of the padded box. The papers' center stays in the middle of the box.
  const left = (xMin + xMax) / 2 - width / 2;
  const bottom = (yMin + yMax) / 2 - height / 2;
  scatterplot.zoomToArea({ x: left, y: bottom, width: width / (1 - coveredShare), height }, { transition: true });
}

// ---------- Functions for main.js ----------

// Draw a /search response: one dashed ring per gap, and the query star. Then zoom to show all rings.
export function showResults(response) {
  rings = response.gaps.map((gap) => makeRing(indicesOf(gap.papers.map((p) => p.id))));
  selectedGap = -1;
  highlightedPosition = null;
  // The star sits at the average position of the papers nearest the query.
  const nearest = indicesOf(response.nearest_papers || []);
  starCenter = SHOW_QUERY_STAR && nearest.length > 0 ? averagePosition(nearest) : null;
  scatterplot.deselect();
  redraw();
  zoomTo(rings.flatMap((ring) => ring.indices));
}

// Select one gap: its ring becomes solid, its papers turn red, the other dots fade, and the map zooms to it.
export function selectGap(index) {
  const ring = rings[index];
  if (!ring) return;
  selectedGap = index;
  redraw();
  scatterplot.select(ring.indices, { preventEvent: true });
  zoomTo(ring.indices);
}

// Draw a thin black ring around one paper's dot. null removes the ring.
// (The library's own hover outline is hidden under the red selection, so the page draws its own ring.)
export function highlightPaper(id) {
  const [index] = indicesOf(id === null ? [] : [id]); // undefined if id is null or not on the map
  highlightedPosition = index === undefined ? null : positions[index];
  if (scatterplot) redraw();
}

// Remove all rings and the star, and show the full map again.
export function clearResults() {
  rings = [];
  selectedGap = -1;
  starCenter = null;
  highlightedPosition = null;
  scatterplot.clearAnnotations();
  scatterplot.deselect();
  scatterplot.zoomToOrigin({ transition: true });
}
