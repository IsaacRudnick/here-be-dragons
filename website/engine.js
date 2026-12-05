// Gets data for the page. In live mode, it calls the engine (the Python server) at ENGINE_URL:
// /topic for a search, /gaps for its gaps, /writeup for the text of one gap, and /paper?id=<id> for one paper.
// In practice mode, it reads the saved example file.
import { ENGINE_URL, EXAMPLE_FILE } from "./config.js";

// Papers we already asked the engine about, so we ask once per paper.
const paperCache = new Map();

// True in practice mode: the page reads the saved example instead of calling the engine.
export const IS_PRACTICE = ENGINE_URL === "practice";

// Returns what the engine answers to one request. Throws an error if the engine does not answer or answers with an error.
async function ask(path) {
  const reply = await fetch(`${ENGINE_URL}/${path}`);
  if (!reply.ok) throw new Error(`Engine answered ${reply.status}`);
  return reply.json();
}

// Practice mode reads the saved example and splits it as the engine does: searchGaps() returns the gaps without their text, and getWriteup() hands the text over after a short wait.
let practiceWriteups = [];
async function readExample() {
  const reply = await fetch(EXAMPLE_FILE);
  if (!reply.ok) throw new Error("Example file missing");
  return reply.json();
}

// Returns the topic of a query: the related papers, the nearest papers, and the star.
export async function searchTopic(query, method) {
  if (IS_PRACTICE) {
    const { gaps, stats, ...topic } = await readExample();
    return topic;
  }
  return ask(`topic?q=${encodeURIComponent(query)}&method=${encodeURIComponent(method)}`);
}

// Returns the topic fields and up to 3 gaps. A gap with no "title" has no write-up yet: getWriteup() returns its text.
export async function searchGaps(query, method) {
  if (IS_PRACTICE) {
    const example = await readExample();
    practiceWriteups = example.gaps.map(({ pin, papers, ...writeup }) => writeup);
    return { ...example, gaps: example.gaps.map(({ pin, papers }) => ({ pin, papers })) };
  }
  return ask(`gaps?q=${encodeURIComponent(query)}&method=${encodeURIComponent(method)}`);
}

// Returns { title, abstract, reason, builds_on, check } for one gap of a search. number is the gap's position in the gaps list, from 0.
// The engine writes the text during this request, so the answer takes 8 to 20 s for a new gap.
export async function getWriteup(query, method, number) {
  if (!IS_PRACTICE) return ask(`writeup?q=${encodeURIComponent(query)}&method=${encodeURIComponent(method)}&gap=${number}`);
  await new Promise((resolve) => setTimeout(resolve, 1500 * (number + 1))); // TODO: remove with practice mode
  return practiceWriteups[number];
}

// Returns { id, title, abstract } or null. Never throws, because a missing abstract is not an error.
export async function getPaper(id) {
  if (IS_PRACTICE) return null;
  if (paperCache.has(id)) return paperCache.get(id);
  try {
    // ?id= and not /paper/<id>: older arXiv IDs contain a slash, such as cs/0701001.
    const reply = await fetch(`${ENGINE_URL}/paper?id=${encodeURIComponent(id)}`);
    if (!reply.ok) return null;
    const paper = await reply.json();
    paperCache.set(id, paper);
    return paper;
  } catch (error) {
    return null;
  }
}
