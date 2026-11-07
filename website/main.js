// The page logic. It connects the HTML (index.html), the map (map.js), and the engine (engine.js).
//
// The flow: start() loads the map and the example buttons, then shows the start page or the search in the URL.
// The visitor searches -> runSearch() asks the engine -> showResponse() fills the gap panel and draws the rings.
// A click on a gap card selects it on the map. A click on a dot or a paper title opens the paper card.
import { HOVER_DELAY_MS, EXAMPLE_QUERIES } from "./config.js";
import { IS_PRACTICE, search, getPaper } from "./engine.js";
import { initMap, showResults, selectGap, clearResults, highlightPaper } from "./map.js";

const $ = (id) => document.getElementById(id); // jQuery-style shortcut for convenience
const METHOD_NAMES = { specter2: "SPECTER2", tfidf: "TF-IDF" }; // method values -> names on screen

let mapReady = null; // a promise that resolves when the map has drawn its dots
let currentResponse = null; // the /search response on screen, or null
let currentMethod = "specter2"; // "specter2" or "tfidf"
let searchCounter = 0; // counts searches, so the page ignores the answer to an older search
let shownPaperId = null; // the paper in the paper card, or null
let hoverId = null; // the dot the pointer is on
let hoverTimer = null; // waits HOVER_DELAY_MS before the tooltip shows
let pointer = { x: 0, y: 0 }; // last pointer position, relative to the map

// Make an element with text and a class. Text always goes in with textContent, never as HTML,
// because the engine's text comes from an AI model and must not run as code.
function make(tag, text, className) {
	const element = document.createElement(tag);
	if (text !== undefined) element.textContent = text;
	if (className) element.className = className;
	return element;
}

// Show the mode in the top bar. style.css uses the data-mode value to color the status dot.
function showModeLabel() {
	$("mode-label").textContent = IS_PRACTICE ? "Practice mode" : "Live engine";
	$("mode-label").dataset.mode = IS_PRACTICE ? "practice" : "live";
}

// Find a paper title in the current results, so the page does not need to ask the engine.
function findTitle(id) {
	if (!currentResponse) return null;
	for (const gap of currentResponse.gaps) {
		const paper = gap.papers.find((p) => p.id === id);
		if (paper) return paper.title;
	}
	return null;
}

// ---------- Page state: the start page or the results ----------

// Remove the gap cards and the rings.
function clearGaps() {
	currentResponse = null;
	$("gap-list").replaceChildren();
	mapReady.then(clearResults).catch(() => {});
}

// The "landing" class on <body> switches between the two page states. style.css does the layout.
// The start page shows the search box in the middle, with examples. This also clears all results.
function showStartPage() {
	document.body.classList.add("landing");
	hideTooltip();
	searchCounter++; // ignore a search that is still running
	clearGaps();
	$("query-input").value = "";
	updateSearchButton();
	$("status").textContent = "";
	$("error-notice").hidden = true;
	closePaper();
	$("query-input").focus();
}

// After a search, the search box moves into the top bar and the map shows the results.
function leaveStartPage() {
	document.body.classList.remove("landing");
}

// ---------- Search box ----------

// The arrow button works only when the box has text.
function updateSearchButton() {
	$("search-button").disabled = $("query-input").value.trim() === "";
}

// Remember the method and mark its button as active.
function setMethod(method) {
	currentMethod = method;
	for (const button of document.querySelectorAll(".method-button")) {
		button.classList.toggle("active", button.dataset.method === method);
	}
}

// Run an example search. Fill the box first, so the page shows what runs.
// The search uses the method that the visitor picked.
function runExample(query) {
	$("query-input").value = query;
	updateSearchButton();
	runSearch(query, currentMethod, true);
}

// ---------- Search ----------

// Run one search and show its gaps. If the search fails, show the error message instead.
// addToHistory puts the search in the URL (false when the URL already has it).
async function runSearch(query, method, addToHistory) {
	query = query.trim();
	if (!query) return;
	const thisSearch = ++searchCounter;
	$("query-input").blur();
	leaveStartPage();
	if (addToHistory) {
		history.pushState(null, "", `?q=${encodeURIComponent(query)}&method=${method}`);
	}

	// Show "Finding gaps... N s" and update it every second.
	let seconds = 0;
	$("error-notice").hidden = true;
	$("status").textContent = "Finding gaps... 0 s";
	const clock = setInterval(() => {
		seconds += 1;
		$("status").textContent = `Finding gaps... ${seconds} s`;
	}, 1000);

	let response = null; // stays null when the engine does not answer or answers with an error
	try {
		response = await search(query, method);
	} catch {
		// The code below shows the error message.
	}
	clearInterval(clock);
	if (thisSearch !== searchCounter) return; // a newer search, or the start page, took over
	$("status").textContent = "";

	if (response) {
		await showResponse(response);
		return;
	}
	// The search failed. Clear the old results, so the screen does not show gaps for another query.
	clearGaps();
	$("error-notice").textContent = "The search failed. Check that the engine is running.";
	$("error-notice").hidden = false;
}

// A small button on the start page. The button text is the query.
function makeChip(query) {
	const chip = make("button", query, "chip");
	chip.type = "button";
	chip.addEventListener("click", () => runExample(query));
	return chip;
}

// ---------- Gap panel ----------

// Show a /search response: one card per gap in the panel, then the rings on the map.
async function showResponse(response) {
	currentResponse = response;
	closePaper();
	const list = $("gap-list");
	list.replaceChildren();
	response.gaps.forEach((gap, index) => list.append(makeCard(gap, index)));
	$("gap-heading").textContent = `${response.gaps.length} gaps`;
	$("gap-subheading").textContent = `for “${response.query}” · ${METHOD_NAMES[response.method] || response.method}`;
	setPanelCollapsed(false);
	// Draw the rings after the cards, so that the panel is open when the map zooms around it.
	try {
		await mapReady;
		showResults(response);
	} catch (error) {
		// The map file is missing. The cards still show; start() already reported the problem.
	}
}

// "Hide" shrinks the panel to its header.
function setPanelCollapsed(collapsed) {
	$("gap-panel").classList.toggle("collapsed", collapsed);
	$("gap-toggle").textContent = collapsed ? "Show" : "Hide";
}

// The width in pixels of the map part that the open gap panel covers. map.js zooms around it.
// offsetLeft ignores the panel's slide-in movement, so this works while the panel is still sliding in.
function coveredWidth() {
	if ($("gap-panel").classList.contains("collapsed") || !$("gap-list").hasChildNodes()) return 0;
	return $("map-container").clientWidth - $("gap-panel").offsetLeft;
}

// One paper row: the title opens the paper card, and "arXiv" opens the paper on arXiv.
// Pointing at the row outlines the paper's dot on the map.
function makePaperItem(id, title) {
	const item = make("li");
	const open = make("button", title, "paper-open");
	open.type = "button";
	open.addEventListener("click", (event) => {
		event.stopPropagation();
		showPaper(id);
	});
	const link = make("a", "arXiv", "paper-arxiv");
	link.href = `https://arxiv.org/abs/${id}`;
	link.target = "_blank";
	link.rel = "noopener";
	link.title = `Open ${id} on arXiv`;
	link.addEventListener("click", (event) => event.stopPropagation());
	item.append(open, link);
	item.addEventListener("mouseenter", () => highlightPaper(id));
	item.addEventListener("mouseleave", () => highlightPaper(null));
	return item;
}

// One gap card. Closed, it shows the title and the start of the abstract.
// A click opens it (style.css shows the details of the selected card) and selects the gap on the map.
function makeCard(gap, index) {
	const card = make("article", undefined, "gap-card");

	// The number badge and the title of the paper that could fill the gap.
	const head = make("div", undefined, "gap-head");
	head.append(make("span", String(index + 1), "gap-number"), make("h3", gap.title));
	card.append(head);
	card.append(make("p", gap.abstract, "gap-abstract"));

	// The details show only on the selected card (see style.css).
	const details = make("div", undefined, "gap-details");
	details.append(make("h4", "Why it does not exist yet"));
	details.append(make("p", gap.reason, "gap-reason"));

	// "Builds on": look up each id in this gap's papers. Use the id if there is no title.
	const buildsOn = gap.builds_on || [];
	if (buildsOn.length > 0) {
		details.append(make("h4", "Builds on"));
		const list = make("ul", undefined, "paper-list");
		for (const id of buildsOn) {
			const paper = gap.papers.find((p) => p.id === id);
			list.append(makePaperItem(id, paper ? paper.title : id));
		}
		details.append(list);
	}

	details.append(make("h4", `Nearby papers (${gap.papers.length})`));
	const papers = make("ul", undefined, "paper-list");
	for (const paper of gap.papers) papers.append(makePaperItem(paper.id, paper.title));
	details.append(papers);
	card.append(details);

	card.addEventListener("click", () => {
		if (card.classList.contains("selected")) return; // already open: clicks inside it change nothing
		for (const other of document.querySelectorAll(".gap-card")) other.classList.remove("selected");
		card.classList.add("selected");
		card.scrollIntoView({ block: "nearest", behavior: "smooth" });
		selectGap(index);
	});
	return card;
}

// ---------- Paper card and tooltip ----------

// Open the paper card for one paper. The title shows at once; the abstract comes from the engine.
async function showPaper(id) {
	shownPaperId = id;
	$("paper-id").textContent = id;
	$("paper-title").textContent = findTitle(id) || id;
	$("paper-link").href = `https://arxiv.org/abs/${id}`;
	const abstract = $("paper-abstract");
	abstract.textContent = IS_PRACTICE ? "" : "Loading the abstract...";
	abstract.classList.add("loading");
	$("paper-card").classList.add("open");

	const paper = await getPaper(id);
	if (shownPaperId !== id) return; // the visitor opened another paper meanwhile
	abstract.classList.remove("loading");
	abstract.textContent = paper && paper.abstract ? paper.abstract : "";
	if (paper && paper.title) $("paper-title").textContent = paper.title;
}

function closePaper() {
	shownPaperId = null;
	$("paper-card").classList.remove("open");
}

// The pointer entered a dot. After HOVER_DELAY_MS, show a tooltip with the paper's title.
// The delay keeps the page from asking the engine about every dot that the pointer crosses.
function onHover(id) {
	clearTimeout(hoverTimer);
	// The map library notices the pointer even through the start page layer. Ignore it there.
	if (document.body.classList.contains("landing")) return;
	hoverId = id;
	hoverTimer = setTimeout(async () => {
		let title = findTitle(id);
		if (!title) {
			const paper = await getPaper(id);
			title = paper ? paper.title : null;
		}
		if (hoverId !== id) return; // the pointer moved to another dot
		const tooltip = $("tooltip");
		tooltip.textContent = title || id;
		tooltip.style.display = "block";
		// Place it below and right of the pointer, but keep it inside the map near the right edge.
		const maxLeft = $("map-container").clientWidth - tooltip.offsetWidth - 8;
		tooltip.style.left = `${Math.min(pointer.x + 12, maxLeft)}px`;
		tooltip.style.top = `${pointer.y + 12}px`;
	}, HOVER_DELAY_MS);
}

// Cancel a waiting tooltip and hide a shown one. The map calls this when the pointer leaves a dot.
function hideTooltip() {
	clearTimeout(hoverTimer);
	hoverId = null;
	$("tooltip").style.display = "none";
}

// ---------- URL ----------

// Read ?q=...&method=... from the address bar and run it. Without a query, show the start page.
function runFromUrl() {
	const params = new URLSearchParams(location.search);
	const query = params.get("q");
	if (!query) {
		showStartPage();
		return;
	}
	const method = params.get("method") === "tfidf" ? "tfidf" : "specter2";
	$("query-input").value = query;
	updateSearchButton();
	setMethod(method);
	runSearch(query, method, false);
}

// ---------- Setup ----------

// Connect every box, button, key, and URL change to its handler.
function connectEvents() {
	const input = $("query-input");
	input.addEventListener("input", updateSearchButton);

	$("search-form").addEventListener("submit", (event) => {
		event.preventDefault();
		runSearch(input.value, currentMethod, true);
	});

	// A new method runs the current search again. On the start page, it only sets the method.
	for (const button of document.querySelectorAll(".method-button")) {
		button.addEventListener("click", () => {
			setMethod(button.dataset.method);
			const onStartPage = document.body.classList.contains("landing");
			if (!onStartPage && input.value.trim()) runSearch(input.value, currentMethod, true);
		});
	}

	// The logo returns to the start page without a reload, so the map does not load again.
	$("home-link").addEventListener("click", (event) => {
		event.preventDefault();
		history.pushState(null, "", location.pathname);
		showStartPage();
	});

	$("gap-toggle").addEventListener("click", () => {
		setPanelCollapsed(!$("gap-panel").classList.contains("collapsed"));
	});
	$("paper-close").addEventListener("click", closePaper);

	// Track the pointer on the whole window, because the map library does the same:
	// a hover can start while the pointer is over a floating panel.
	window.addEventListener("pointermove", (event) => {
		const box = $("map-container").getBoundingClientRect();
		pointer = { x: event.clientX - box.left, y: event.clientY - box.top };
	});

	// "/" jumps to the search box, as on many search sites. Escape closes the paper card.
	document.addEventListener("keydown", (event) => {
		if (event.key === "/" && document.activeElement !== input) {
			event.preventDefault();
			input.focus();
		} else if (event.key === "Escape" && document.activeElement !== input) {
			closePaper();
		}
	});

	window.addEventListener("popstate", runFromUrl); // the Back and Forward buttons
}

// Load the map, then show the page that the URL asks for.
function start() {
	showModeLabel();
	// A search link skips the start page, so the page does not flash it first.
	if (new URLSearchParams(location.search).get("q")) leaveStartPage();
	connectEvents();

	// Start loading the map now. A search can start before the map is ready.
	mapReady = initMap($("map-canvas"), $("legend"), { onHover, onLeave: hideTooltip, onClick: showPaper, coveredWidth });
	// Without the map file, the gap cards still work. The console tells the developer what is missing.
	mapReady.catch((error) => console.error(error));

	$("examples").replaceChildren(...EXAMPLE_QUERIES.map(makeChip));
	runFromUrl();
}

start();
