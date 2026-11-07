// Gets data for the page. In live mode, it calls the engine (the Python server) at ENGINE_URL:
// /search for the gaps and /paper?id=<id> for one paper. In practice mode, it reads the saved example file.
import { ENGINE_URL, EXAMPLE_FILE } from "./config.js";

// Papers we already asked the engine about, so we ask once per paper.
const paperCache = new Map();

// True in practice mode: the page reads the saved example instead of calling the engine.
export const IS_PRACTICE = ENGINE_URL === "practice";

// Returns a /search response. Throws an error if the engine does not answer or answers with an error.
// The page waits as long as the engine needs, because a search with new write-ups takes a while.
export async function search(query, method) {
  if (IS_PRACTICE) {
    const reply = await fetch(EXAMPLE_FILE);
    if (!reply.ok) throw new Error("Example file missing");
    return reply.json();
  }
  const url = `${ENGINE_URL}/search?q=${encodeURIComponent(query)}&method=${encodeURIComponent(method)}`;
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`Engine answered ${reply.status}`);
  return reply.json();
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
