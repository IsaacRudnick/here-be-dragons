// The map: draws every paper as a dot, lights up the papers of a search, and draws the selected gap and the query star.
//
// The library (regl-scatterplot) draws the dots with WebGL. It needs every position between -1 and 1,
// so normalizePositions() turns the raw t-SNE positions into these "map units".
// A "lit" dot is a selected dot of the library: it keeps its own color and is a little larger, and the library fades every other dot.
// A search lights its related papers. A selected gap lights only its own papers.
// An SVG layer lies over the canvas. It draws the selected gap (branch lines that run to its pin, and a pin marker with the gap's number),
// the query star, the papers of the gap with a white outline, and the ring around a pointed-at paper.
// placeShapes() moves the SVG shapes at every camera change.
// main.js calls the exported functions: initMap, showTopic, showGaps, selectGap, hideGaps, highlightPaper, clearResults.
import createScatterplot from 'https://cdn.jsdelivr.net/npm/regl-scatterplot@1.16.0/+esm';
import {
  MAP_FILE, LABELS_FILE, LABEL_ZOOM, COLOR_BY, UMAP_COLOR_LEVELS, UMAP_COLOR_RANGE, CATEGORY_COLORS, SHOW_QUERY_STAR,
  MAP_BACKGROUND, ACCENT_COLOR, INK_COLOR, INACTIVE_POINT_OPACITY, GAP_INACTIVE_OPACITY, LIT_DOT_EXTRA,
  RING_PADDING, RING_MIN_RADIUS, RING_MAX_RADIUS, LINE_PAPER_COUNT, LINE_REACH, BRANCH_STRAIGHTNESS,
  TOPIC_VIEW_WIDTH, GAP_VIEW_FILL, GAP_VIEW_MIN_WIDTH, CAMERA_MOVE_MS, STAR_SIZE,
} from './config.js';

// The lines of the selected gap. The 10 papers of the gap each get a red line to the pin.
// The papers of the map near the pin ("the many": any paper, thinned to at most LINE_PAPER_COUNT) each get one thin line to a "parent" paper
// that lies closer to the pin, so the thin lines branch like cracks in glass.
// A thin line is drawn in one of 4 classes, by how many papers flow through it (the paper itself plus every paper whose chain of parents passes through it).
// Each class is one path. A line near the pin carries more papers, so it is thicker and darker.
// Chosen by eye on saved gap views (thin objects gap 1 to 3, diffusion gap 2, consensus gap 1, databases gap 1 and 3).
const GAP_LINE = { width: 1.75, opacity: 0.9 }; // the 10 papers of the gap, in the accent color
const BRANCH_CLASSES = [ // in the ink color
  { minPapers: 1, width: 0.5, opacity: 0.16 },
  { minPapers: 2, width: 0.75, opacity: 0.24 },
  { minPapers: 4, width: 1, opacity: 0.3 },
  { minPapers: 10, width: 1.25, opacity: 0.38 },
];

const DOT_SIZE = 2; // dot width in pixels at zoom 1. With 700,000 papers, wider dots hide the gaps between topics.
const STAR_POINTS = 5; // 5 outer tips and 5 inner corners make 10 corners
const STAR_INNER_RATIO = 0.45; // inner corners sit at 45% of the tip distance
const PIN_RADIUS = 10; // pixels: the pin marker, a dashed circle for the missing paper with the gap's number inside
const SVG = 'http://www.w3.org/2000/svg';

let scatterplot = null; // the library's map object
let mapCanvas = null;
let shapes = null; // the SVG layer over the map canvas
let ids = []; // the paper ID of each dot, in the order of the map file
let idToIndex = new Map(); // paper ID -> dot index, to find papers on the map
let positions = []; // [x, y] of each paper in map units
let origin = { xCenter: 0, yCenter: 0, scale: 1 }; // how normalizePositions() moved the raw positions. toMapUnits() applies it to the engine's positions.
let palette = []; // the dot colors, one per palette position
let colorValues = []; // the palette position of each dot, in the order of the map file
let related = []; // the dot indices of the related papers of the search on screen
let gaps = []; // one { center, radius, indices } per gap: its pin and radius in map units, and the dots of its papers
let selectedGap = -1; // the number of the selected gap, or -1
let mark = null; // the SVG shapes of the selected gap (see makeMark), or null
let star = null; // the query star: { center, screen, shape }, or null
let outlines = []; // the SVG circles of the selected gap's papers: { index, circle }
let highlight = null; // the ring around the paper that a card row points at: { index, circle }, or null
let getCoveredWidth = () => 0; // pixels on the right of the map that the panel covers (main.js gives this)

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
// 2 / (the larger range), so the map keeps its shape. The numbers go to `origin`, because the engine's positions use the raw units too.
// Example: x from -4 to 16 and y from 2 to 12 give the scale 2 / 20 = 0.1, and (-4, 2) becomes (-1, -0.5).
function normalizePositions(xs, ys) {
  const [xMin, xMax] = minMax(xs);
  const [yMin, yMax] = minMax(ys);
  const largerRange = Math.max(xMax - xMin, yMax - yMin);
  const scale = 2 / (largerRange || 1); // || 1: if all papers sit at one point, the range is 0, so do not divide by 0
  const xCenter = (xMin + xMax) / 2;
  const yCenter = (yMin + yMax) / 2;
  origin = { xCenter, yCenter, scale };
  return xs.map((x, i) => [(x - xCenter) * scale, (ys[i] - yCenter) * scale]);
}

// A position in the engine's units (the units of map_points.json) -> map units.
function toMapUnits([x, y]) {
  return [(x - origin.xCenter) * origin.scale, (y - origin.yCenter) * origin.scale];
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
// and coveredWidth() tells how many pixels of the map the panel covers.
export async function initMap(canvas, legendElement, { onHover, onLeave, onClick, coveredWidth }) {
  mapCanvas = canvas;
  getCoveredWidth = coveredWidth;
  const data = await loadMapFile();
  ids = data.id;
  idToIndex = new Map(ids.map((id, i) => [id, i]));
  positions = normalizePositions(data.x, data.y);
  const colors = COLOR_BY === 'category' ? categoryColors(data.category) : umapColors(data.color);
  palette = colors.palette;
  colorValues = colors.valueA;
  fillLegend(legendElement, colors.legend);

  // The width and height default to 'auto', so the plot fills the canvas and follows resizes.
  scatterplot = createScatterplot({
    canvas,
    pointSize: DOT_SIZE,
    colorBy: 'valueA',
    pointColor: palette,
    backgroundColor: MAP_BACKGROUND,
    opacityInactiveScale: INACTIVE_POINT_OPACITY,
    // A selected (lit) dot keeps its own color and grows by LIT_DOT_EXTRA pixels. Hover turns a dot to the ink color.
    pointColorActive: palette,
    pointSizeSelected: LIT_DOT_EXTRA,
    pointOutlineWidth: 0,
    pointColorHover: palette.map(() => INK_COLOR),
    // By default, dragging with Alt held rotates the whole map and dragging with Shift draws a lasso.
    // After Alt+Tab the browser can think Alt is still held, so a plain drag starts rotating.
    // An empty key map turns both off: a drag always pans.
    actionKeyMap: {},
  });
  await scatterplot.draw({
    x: positions.map((p) => p[0]),
    y: positions.map((p) => p[1]),
    valueA: colorValues,
  });

  // Library events: the pointer enters a dot, leaves it, or clicks it (a click selects one dot, or clears the selection on empty space).
  // Either click replaces the lit dots, so showLook() sets them back.
  scatterplot.subscribe('pointover', (index) => onHover(ids[index]));
  scatterplot.subscribe('pointout', () => onLeave());
  scatterplot.subscribe('select', ({ points }) => {
    if (points.length === 1) onClick(ids[points[0]]);
    setTimeout(showLook, 0);
  });
  scatterplot.subscribe('deselect', () => setTimeout(showLook, 0));

  // The SVG layer. It ignores the pointer (see style.css).
  shapes = document.createElementNS(SVG, 'svg');
  shapes.id = 'shapes';
  canvas.parentElement.append(shapes);
  // Move the topic labels and the shapes with the map.
  scatterplot.subscribe('view', ({ camera }) => {
    labelZoom = camera.scaling[0];
    placeShapes();
    scheduleLabels();
  });
  new ResizeObserver(placeShapes).observe(canvas);
  loadLabels().catch(() => {}); // the labels file is optional
}

// ---------- Topic labels ----------

// Each label sits on one paper's dot (its "anchor"), so the library can tell where the label is on screen.
// The labels file holds one { name, level, id, size } per region: level 1 regions are large, level 2 small,
// id is the anchor paper, and size is the region's number of papers.
let labels = []; // { name, level, index, size, element, width, height }, the bigger regions first
let labelZoom = 1; // the camera zoom now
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

// The distance in pixels from the center of a circle { x, y } to the nearest point of a box.
function distanceToBox({ x, y }, box) {
  return Math.hypot(Math.max(box.left - x, 0, x - box.right), Math.max(box.top - y, 0, y - box.bottom));
}

// Show the labels of one level at their anchors' screen positions. Skip a label that would leave the map,
// cover a label already shown (so the label of a bigger region wins), or touch the gap's pin marker, its papers, or the star.
function placeLabels() {
  const level = labelZoom < LABEL_ZOOM ? 1 : 2;
  const shown = []; // the boxes of the labels shown so far
  // The progress line lies over the top of the map. Its box goes in first, so no label shows under it.
  const progress = document.getElementById('progress');
  if (progress && !progress.hidden) {
    const line = progress.getBoundingClientRect();
    const canvas = mapCanvas.getBoundingClientRect();
    shown.push({ left: line.left - canvas.left, top: line.top - canvas.top, right: line.right - canvas.left, bottom: line.bottom - canvas.top });
  }
  for (const label of labels) {
    let show = label.level === level;
    if (show) {
      const [x, y] = scatterplot.getScreenPosition(label.index);
      const box = { left: x - label.width / 2, top: y - label.height / 2 };
      box.right = box.left + label.width;
      box.bottom = box.top + label.height;
      const inside = box.left >= 0 && box.top >= 0 && box.right <= mapCanvas.clientWidth - getCoveredWidth() && box.bottom <= mapCanvas.clientHeight; // not under the panel
      const covers = shown.some((other) => box.left < other.right && box.right > other.left
        && box.top < other.bottom && box.bottom > other.top);
      const touchesShape = [mark && mark.screen, star && star.screen].some((circle) => circle && distanceToBox(circle, box) < circle.r + 14);
      show = inside && !covers && !touchesShape;
      if (show) {
        shown.push(box);
        label.element.style.transform = `translate(${box.left}px, ${box.top}px)`;
      }
    }
    label.element.hidden = !show;
  }
}


// ---------- Camera ----------

// The numbers that turn a map position into a screen position: screen x = ax x + bx, and screen y = ay y + by.
// The camera's view matrix turns a map position into the library's screen coordinates, which go from -1 to 1.
// Its entries 0 and 5 scale x and y, and its entries 12 and 13 move them. The map's 2 units fill the
// shorter side of the canvas, so one screen unit is half of that side in pixels.
// Example: a 1000 x 800 canvas at zoom 1 with the camera at the map's center. Half the shorter side is 400 px,
// so the map position (0.5, 0.25) lands at x = 500 + 400 x 0.5 = 700 and y = 400 - 400 x 0.25 = 300.
function screenTransform() {
  const view = scatterplot.get('cameraView');
  const width = mapCanvas.clientWidth;
  const height = mapCanvas.clientHeight;
  const half = Math.min(width, height) / 2;
  return { ax: half * view[0], bx: width / 2 + half * view[12], ay: -half * view[5], by: height / 2 - half * view[13], half };
}

// The width of a dot on screen, in pixels. The library grows dots by asinh(zoom) / asinh(1)
// above zoom 1 (its default "asinh" point scale mode). At zoom 1 or below, the width follows the zoom.
// Example: at zoom 20, a dot is 2 x asinh(20) / asinh(1) = 2 x 3.69 / 0.88 = 8.4 pixels wide.
function dotSize() {
  return DOT_SIZE * (labelZoom > 1 ? Math.asinh(labelZoom) / Math.asinh(1) : labelZoom);
}

// Move the camera so that a box of the map fits in the part that the panel does not cover.
// The box is centered on (centerX, centerY) and is width x height map units.
// The library fits an area of the canvas's own shape and centers it. So the area is the free part's scale applied to the whole canvas,
// moved so that the box lands at the center of the free part, which is left of the canvas center by half the covered width.
function flyTo(centerX, centerY, width, height) {
  const canvasWidth = mapCanvas.clientWidth;
  const canvasHeight = mapCanvas.clientHeight;
  const covered = Math.min(getCoveredWidth(), canvasWidth - 100);
  const pixelsPerUnit = Math.min((canvasWidth - covered) / width, canvasHeight / height);
  const areaWidth = canvasWidth / pixelsPerUnit;
  const areaHeight = canvasHeight / pixelsPerUnit;
  const moves = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  scatterplot.zoomToArea(
    { x: centerX + covered / 2 / pixelsPerUnit - areaWidth / 2, y: centerY - areaHeight / 2, width: areaWidth, height: areaHeight },
    { transition: moves, transitionDuration: CAMERA_MOVE_MS },
  );
}

// ---------- Shapes ----------

// The dot indices of some paper IDs. IDs that are not on the map are skipped.
function indicesOf(paperIds) {
  return paperIds.map((id) => idToIndex.get(id)).filter((i) => i !== undefined);
}

// Make an SVG element with attributes.
function shape(tag, attributes, parent) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent.append(element);
  return element;
}

// The star as 10 corners around (0, 0), with the tips at distance 1. placeShapes() scales it.
// The even corners are the 5 tips, and the odd corners are the 5 inner corners. Each corner turns 180 / 5 = 36 degrees from the one before.
function starPoints() {
  const corners = [];
  for (let corner = 0; corner < STAR_POINTS * 2; corner++) {
    const distance = corner % 2 === 0 ? 1 : STAR_INNER_RATIO;
    const angle = (corner * Math.PI) / STAR_POINTS - Math.PI / 2; // the first tip points up on the screen
    corners.push(`${distance * Math.cos(angle)},${distance * Math.sin(angle)}`);
  }
  return corners.join(' ');
}

// One gap: its center (the pin), the dots of its papers, and its radius (see RING_PADDING in config.js). The camera and the label placement use the radius.
function makeGap(gap) {
  const indices = indicesOf(gap.papers.map((p) => p.id));
  const center = toMapUnits(gap.pin);
  const distances = indices.map((i) => Math.hypot(positions[i][0] - center[0], positions[i][1] - center[1])).sort((a, b) => a - b);
  const eighth = distances[Math.min(7, distances.length - 1)]; // the 8th nearest paper: the 2 farthest may lie outside the radius
  return { center, indices, radius: Math.min(RING_MAX_RADIUS, Math.max(RING_MIN_RADIUS, RING_PADDING * eighth)) };
}

// The shapes of the selected gap: the lines, and the pin marker at the gap's center. The marker is a circle with a white fill,
// so no line shows in the middle. It has a dashed outline (dashed like the logo) for the missing paper, and the gap's number inside. Switching gaps moves them.
function makeMark() {
  const group = shape('g', {}, shapes);
  const lines = shape('g', {}, group); // first in the group, so the pin marker lies above the lines
  // 11 dashes of 3.2 px and 11 gaps of 2.5 px fill the circumference of 62.8 px exactly.
  const pin = shape('circle', { r: PIN_RADIUS, fill: MAP_BACKGROUND, stroke: ACCENT_COLOR, 'stroke-width': 1.5, 'stroke-dasharray': '3.2 2.51' }, group);
  const number = shape('text', { 'text-anchor': 'middle', 'dominant-baseline': 'central', fill: ACCENT_COLOR }, group);
  return { group, pin, number, screen: null, lines }; // screen is { x, y, r } of the gap's radius in pixels
}

// A path for the lines of one style. The path is empty until its coordinates are set.
function linePath(color, width, opacity) {
  return shape('path', { fill: 'none', stroke: color, 'stroke-width': width, 'stroke-opacity': opacity, 'vector-effect': 'non-scaling-stroke' }, mark.lines);
}

// The path data of the lines from the points [dx, dy] to (0, 0): one "M dx dy L 0 0" for each point.
function lineData(points) {
  return points.map(([dx, dy]) => `M${dx} ${dy}L0 0`).join('');
}

// Draw the lines of the selected gap. The lines are in map units and measured from the pin, so placeShapes() only has to move and scale the group.
function drawLines() {
  mark.lines.replaceChildren();
  const gap = gaps[selectedGap];
  const own = new Set(gap.indices);
  const fromPin = (i) => [positions[i][0] - gap.center[0], positions[i][1] - gap.center[1]];
  // The many: every paper of the map within LINE_REACH x the gap's radius of the pin, without the gap's own papers.
  // One scan over all dots finds them. If more than LINE_PAPER_COUNT lie inside, an even share of them stays, taken in index order,
  // so the same gap always draws the same lines, and the kept papers cover the whole circle.
  // Example: 1,000 papers lie inside and LINE_PAPER_COUNT is 400. Kept paper number j is paper floor(j x 1000 / 400) of the 1,000.
  const reach = LINE_REACH * gap.radius;
  const inside = [];
  for (let i = 0; i < positions.length; i++) {
    const dx = positions[i][0] - gap.center[0], dy = positions[i][1] - gap.center[1];
    if (dx * dx + dy * dy <= reach * reach && !own.has(i)) inside.push(i);
  }
  const kept = inside.length <= LINE_PAPER_COUNT ? inside : Array.from({ length: LINE_PAPER_COUNT }, (_, j) => inside[Math.floor((j * inside.length) / LINE_PAPER_COUNT)]);
  const many = kept.map((i) => {
    const point = fromPin(i);
    return { point, distance: Math.hypot(point[0], point[1]) };
  }).filter((paper) => paper.distance > 0);
  const ownPoints = gap.indices.map(fromPin);
  if (ownPoints.length === 0) return; // none of the gap's papers is on the map
  drawBranches(many, ownPoints);
  // The red lines come last, so they lie above the thin ones.
  linePath(ACCENT_COLOR, GAP_LINE.width, GAP_LINE.opacity).setAttribute('d', lineData(ownPoints));
}

// Each of the many papers gets one thin line to its parent. The parent is the paper with the smallest cost among the many and the 10 papers of the gap
// that lie closer to the pin than this paper:
//   cost = distance(paper, candidate) + BRANCH_STRAIGHTNESS x detour
//   detour = distance(paper, candidate) + distance(candidate, pin) - distance(paper, pin)
// The detour is 0 when the candidate lies on the straight way from the paper to the pin. So a larger BRANCH_STRAIGHTNESS prefers a parent on the way in,
// and the branches head toward the gap. With 0, the parent is simply the nearest candidate.
// Example: a paper 10 from the pin has a candidate A that is 2 away from it and 9 from the pin, and a candidate B that is 5 away and 5 from the pin.
// The detour of A is 2 + 9 - 10 = 1 and the detour of B is 5 + 5 - 10 = 0. With straightness 0, A wins (2 against 5). With straightness 3, A costs 2 + 3 = 5 and B costs 5 + 0 = 5.
// If no paper lies closer to the pin, the parent is the nearest of the 10 papers.
function drawBranches(many, ownPoints) {
  const all = [...many, ...ownPoints.map((point) => ({ point, distance: Math.hypot(point[0], point[1]), own: true }))];
  const between = (a, b) => Math.hypot(a.point[0] - b.point[0], a.point[1] - b.point[1]);
  for (const paper of many) {
    let parent = null, best = Infinity;
    for (const other of all) {
      if (other === paper || other.distance >= paper.distance) continue;
      const away = between(paper, other);
      const cost = away + BRANCH_STRAIGHTNESS * (away + other.distance - paper.distance);
      if (cost < best) { best = cost; parent = other; }
    }
    if (!parent) {
      best = Infinity;
      for (const other of all) {
        if (!other.own) continue;
        const away = between(paper, other);
        if (away < best) { best = away; parent = other; }
      }
    }
    paper.parent = parent;
  }
  // The number of papers that flow through each paper's line: itself plus every paper whose chain of parents passes through it.
  // Going from the farthest paper to the nearest, each paper adds its flow to its parent before the parent is read.
  const flow = new Map(all.map((paper) => [paper, 1]));
  for (const paper of [...many].sort((a, b) => b.distance - a.distance)) flow.set(paper.parent, flow.get(paper.parent) + flow.get(paper));
  // One path for each class. A line goes in the last class whose minPapers its flow reaches.
  const classOf = (count) => BRANCH_CLASSES.reduce((best, branchClass, index) => (count >= branchClass.minPapers ? index : best), 0);
  const groups = BRANCH_CLASSES.map(() => []);
  for (const paper of many) groups[classOf(flow.get(paper))].push(paper);
  groups.forEach((papers, index) => {
    const { width, opacity } = BRANCH_CLASSES[index];
    const path = linePath(INK_COLOR, width, opacity);
    path.setAttribute('d', papers.map((paper) => `M${paper.point[0]} ${paper.point[1]}L${paper.parent.point[0]} ${paper.parent.point[1]}`).join(''));
  });
}

// Put every shape at its place on the screen. This runs at every camera change.
function placeShapes() {
  if (!scatterplot) return;
  const { ax, bx, ay, by, half } = screenTransform();
  const at = ([x, y]) => [ax * x + bx, ay * y + by];
  if (mark) {
    const gap = gaps[selectedGap];
    const [x, y] = at(gap.center);
    const r = gap.radius * ax;
    mark.screen = { x, y, r };
    mark.pin.setAttribute('cx', x);
    mark.pin.setAttribute('cy', y);
    mark.number.setAttribute('x', x);
    mark.number.setAttribute('y', y);
    // The lines are in map units around the pin. ay is negative, so the scale also flips the y axis like the dots.
    mark.lines.setAttribute('transform', `translate(${x} ${y}) scale(${ax} ${ay})`);
  }
  if (star) {
    const [x, y] = at(star.center);
    star.screen = { x, y, r: STAR_SIZE * half };
    star.shape.setAttribute('transform', `translate(${x} ${y}) scale(${star.screen.r})`);
  }
  for (const { index, circle } of outlines) {
    const [x, y] = at(positions[index]);
    circle.setAttribute('cx', x);
    circle.setAttribute('cy', y);
    circle.setAttribute('r', dotSize() / 2 + 2 * LIT_DOT_EXTRA); // dots grow with the zoom, so the outline grows too
  }
  if (highlight) {
    const [x, y] = at(positions[highlight.index]);
    highlight.circle.setAttribute('cx', x);
    highlight.circle.setAttribute('cy', y);
    highlight.circle.setAttribute('r', dotSize() / 2 + LIT_DOT_EXTRA + 5);
  }
}

// Show what is lit: the related papers, or only the papers of the selected gap. The library fades every other dot.
// The papers of the selected gap also get a larger disc with a white outline.
function showLook() {
  const gap = gaps[selectedGap];
  const lit = gap ? gap.indices : related;
  scatterplot.set({ opacityInactiveScale: gap ? GAP_INACTIVE_OPACITY : INACTIVE_POINT_OPACITY });
  if (lit.length > 0) scatterplot.select(lit, { preventEvent: true });
  else scatterplot.deselect({ preventEvent: true });

  for (const { circle } of outlines) circle.remove();
  outlines = (gap ? gap.indices : []).map((index) => ({
    index,
    circle: shape('circle', { fill: palette[colorValues[index]], stroke: '#fff', 'stroke-width': 2 }, shapes),
  }));
  if (star) shapes.append(star.shape); // the star stays on top of the outlines
  placeShapes();
  scheduleLabels();
}

// ---------- Functions for main.js ----------

// Remove every shape: the gap's lines and pin marker, the star, the outlines, and the ring around a pointed-at paper.
function clearShapes() {
  shapes.replaceChildren();
  gaps = [];
  mark = null;
  outlines = [];
  highlight = null;
  star = null;
  selectedGap = -1;
}

// Show a /topic response: the related papers are lit, the star marks the search, and the camera moves to the star.
export function showTopic(topic) {
  clearShapes();
  related = indicesOf(topic.related_papers);
  // The star always exists, because the camera returns to its position. SHOW_QUERY_STAR only hides its shape.
  const starShape = shape('polygon', { points: starPoints(), fill: INK_COLOR, stroke: '#fff', 'stroke-width': 1.2, 'stroke-linejoin': 'round', 'vector-effect': 'non-scaling-stroke' }, shapes);
  starShape.style.display = SHOW_QUERY_STAR ? '' : 'none';
  star = { center: toMapUnits(topic.star), screen: null, shape: starShape };
  showLook();
  flyToStar();
}

function flyToStar() {
  flyTo(star.center[0], star.center[1], TOPIC_VIEW_WIDTH, TOPIC_VIEW_WIDTH);
}

// Show the gaps of a /gaps response on top of the topic on screen, with gap number `number` selected.
export function showGaps(response, number) {
  gaps = response.gaps.map(makeGap);
  mark = makeMark();
  selectGap(number);
}

// Select one gap. Its papers light up, the other dots fade, and the camera moves so that its radius fills GAP_VIEW_FILL of the free height.
export function selectGap(number) {
  if (!gaps[number]) return;
  selectedGap = number;
  mark.number.textContent = String(number + 1);
  drawLines();
  showLook();
  const { center, radius } = gaps[number];
  const size = Math.max(GAP_VIEW_MIN_WIDTH, (2 * radius) / GAP_VIEW_FILL);
  flyTo(center[0], center[1], size, size);
}

// Remove the gap and keep the topic. The camera returns to the star.
export function hideGaps() {
  if (mark) mark.group.remove();
  mark = null;
  gaps = [];
  selectedGap = -1;
  showLook();
  flyToStar();
}

// Draw a thin black ring around one paper's dot. null removes the ring.
export function highlightPaper(id) {
  if (!shapes) return; // the map is not drawn yet
  if (highlight) highlight.circle.remove();
  const [index] = indicesOf(id === null ? [] : [id]); // undefined if id is null or not on the map
  highlight = null;
  if (index === undefined) return;
  const circle = shape('circle', { fill: 'none', stroke: INK_COLOR, 'stroke-width': 1.5 }, shapes);
  highlight = { index, circle };
  placeShapes();
}

// Remove everything that a search drew, and show the full map again.
export function clearResults() {
  clearShapes();
  related = [];
  showLook();
  scatterplot.zoomToOrigin({ transition: true });
}
