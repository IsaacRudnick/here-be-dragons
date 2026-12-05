// The page logic. It connects the HTML (index.html), the map (map.js), and the engine (engine.js).
//
// The flow: start() loads the map and the example buttons, then shows the page that the URL asks for.
// The start page has a quiet way past the search: "Explore the map". The map is then free to pan, zoom, and hover.
// The visitor searches -> runSearch() asks the engine for the topic -> showTopic() lights the related papers and fills the topic panel.
// The visitor clicks "Find gaps" -> findGaps() asks the engine for the gaps -> showGaps() fills the gap cards and draws the open gap.
// A gap whose write-up is not ready shows a "drafting" card, and loadWriteups() fills each card when its write-up arrives.
// The gap view always has one selected gap (the one on the map): gap 1 when the gaps arrive. A click on a card selects it and expands it,
// a click on the title of the expanded card collapses it, and the arrow keys select without expanding (chooseGap).
// A click on a dot or a paper title opens the paper card.
import { HOVER_DELAY_MS, EXAMPLE_QUERIES } from "./config.js";
import { IS_PRACTICE, searchTopic, searchGaps, getWriteup, getPaper } from "./engine.js";
import * as map from "./map.js";

const $ = (id) => document.getElementById(id); // jQuery-style shortcut for convenience
const METHOD_NAMES = { specter2: "SPECTER2", tfidf: "TF-IDF" }; // method values -> names on screen
const PAPER_WAIT_MS = 150; // how long the paper card waits for an abstract before it shows "Loading"

let mapReady = null; // a promise that resolves when the map has drawn its dots
let currentTopic = null; // the topic on screen (a /topic response, or a /gaps response, which has the same fields), or null
let currentGaps = null; // the /gaps response on screen, or null while the topic shows
let selectedGap = -1; // the number of the selected gap card. It means something only while currentGaps is set.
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

// A gap is pending while it has no write-up: it has no title yet.
function isPending(gap) {
	return !gap.title;
}

// Show the mode in the top bar. style.css uses the data-mode value to color the status dot.
function showModeLabel() {
	$("mode-label").textContent = IS_PRACTICE ? "Practice mode" : "Live engine";
	$("mode-label").dataset.mode = IS_PRACTICE ? "practice" : "live";
}

// Find a paper title in the current results (the gap papers and the nearest papers), so the page does not need to ask the engine.
function findTitle(id) {
	const gapPapers = currentGaps ? currentGaps.gaps.flatMap((gap) => gap.papers) : [];
	const nearest = currentTopic ? currentTopic.nearest_info : [];
	const paper = [...gapPapers, ...nearest].find((p) => p.id === id);
	return paper ? paper.title : null;
}

const count = (n) => n.toLocaleString("en-US");

// ---------- Page state: the start page, the free map, or the results ----------

// Remove the topic panel, the gap cards, the lit papers, and the gap.
function clearResultsView() {
	currentTopic = null;
	currentGaps = null;
	setPanelView(null);
	$("gap-list").replaceChildren();
	$("topic-body").replaceChildren();
	showProgress(null);
	mapReady.then(map.clearResults).catch(() => {});
}

// The "landing" class on <body> switches between the start page and the map. style.css does the layout.
// The start page shows the search box in the middle, with examples. This also clears all results.
function showStartPage() {
	showExplore();
	document.body.classList.add("landing");
	$("query-input").focus();
}

// After a search, the search box moves into the top bar and the map shows the results.
function leaveStartPage() {
	document.body.classList.remove("landing");
}

// "Explore the map": the visitor skips the search. The start page closes, and the map is free to pan, zoom, and hover.
// The URL gets ?explore=1, so the Back button returns to the start page.
function exploreMap() {
	history.pushState(null, "", "?explore=1");
	showExplore();
}

// The free map, with no search on screen. This also clears all results.
function showExplore() {
	searchCounter++; // ignore a search that is still running
	hideTooltip();
	clearResultsView();
	$("query-input").value = "";
	updateSearchButton();
	$("query-input").blur();
	document.body.classList.remove("searching");
	$("error-notice").hidden = true;
	closePaper();
	leaveStartPage();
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
	runSearch(query, currentMethod, true, false);
}

// ---------- Search ----------

// The address of a search. With gaps true, the address opens the gap view (&gaps=1). With a gap number, it opens that gap (&gap=2).
function searchUrl(query, method, gaps, gapNumber = -1) {
	const gap = gapNumber >= 0 ? `&gap=${gapNumber + 1}` : "";
	return `?q=${encodeURIComponent(query)}&method=${method}${gaps ? "&gaps=1" : ""}${gap}`;
}

// Add an address to the history. The same address twice (a double click, or Enter twice) adds one entry, so Back does not seem to do nothing.
function pushUrl(url) {
	if (url === location.search) history.replaceState(null, "", url);
	else history.pushState(null, "", url);
}

// Run one search and show its topic. With wantGaps true (a link that has &gaps=1, or a method switch while the gaps showed), show the gaps too.
// gapNumber is the gap to open (-1 for none). If the search fails, show the error message instead.
// addToHistory puts the search in the URL (false when the URL already has it).
async function runSearch(query, method, addToHistory, wantGaps, gapNumber = -1) {
	query = query.trim();
	if (!query) return;
	const thisSearch = ++searchCounter;
	$("query-input").blur();
	leaveStartPage();
	if (addToHistory) pushUrl(searchUrl(query, method, wantGaps));

	// The old results stay on screen, faded, while the engine reads. The progress line says what happens.
	$("error-notice").hidden = true;
	document.body.classList.add("searching");
	showProgress({ busy: true, parts: [["Reading papers near your query"]] });

	let response = null; // stays null when the engine does not answer or answers with an error
	try {
		// A /gaps response has every field of a /topic response, so one answer fills both views.
		response = wantGaps ? await searchGaps(query, method) : await searchTopic(query, method);
	} catch {
		// The code below shows the error message.
	}
	if (thisSearch !== searchCounter) return; // a newer search, or the start page, took over
	document.body.classList.remove("searching");

	if (response) {
		await showTopic(response);
		if (wantGaps && currentTopic === response) await showGaps(response, gapNumber);
		return;
	}
	// The search failed. Clear the old results, so the screen does not show another query's results.
	clearResultsView();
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

// ---------- Right panel: the topic or the gaps ----------

// Show the topic panel ("topic"), the gap panel ("gaps"), or neither (null: the panel slides out). style.css reads the data-view value.
function setPanelView(view) {
	const panel = $("gap-panel");
	if (view) panel.dataset.view = view;
	else delete panel.dataset.view;
	$("back-button").hidden = view !== "gaps";
	updateCovered();
}

// The "Find gaps" button shows a busy text while the engine looks for the gaps.
function setFindGapsBusy(busy) {
	$("find-gaps").disabled = busy;
	$("find-gaps").textContent = busy ? "Finding gaps..." : "Find gaps";
}

// Show a topic (a /topic response, or a /gaps response): the lit papers on the map, and the topic panel with the 5 nearest papers.
// The panel opens before the map moves, so the map moves around the panel.
async function showTopic(topic) {
	currentTopic = topic;
	currentGaps = null;
	closePaper();
	$("gap-list").replaceChildren();
	fillTopic(topic);
	setFindGapsBusy(false);
	showTopicPanel(topic);
	try {
		await mapReady;
		if (currentTopic === topic) map.showTopic(topic);
	} catch (error) {
		// The map file is missing. The panel still shows; start() already reported the problem.
	}
}

// The topic panel: how many related papers, and the nearest papers with their years. Pointing at a row rings the paper's dot on the map.
function fillTopic(topic) {
	const body = $("topic-body");
	body.replaceChildren();
	const total = make("p", undefined, "topic-count");
	total.append(make("b", count(topic.related_papers.length)), " related papers");
	const list = make("ul", undefined, "topic-papers");
	for (const paper of topic.nearest_info) {
		const row = make("li");
		const link = make("a", paper.title, "topic-paper");
		link.href = `https://arxiv.org/abs/${paper.id}`;
		link.target = "_blank";
		link.rel = "noopener";
		link.title = `Open ${paper.id} on arXiv`;
		row.append(link);
		if (paper.year) row.append(make("span", String(paper.year), "paper-year"));
		for (const name of ["mouseenter", "focusin"]) row.addEventListener(name, () => map.highlightPaper(paper.id));
		for (const name of ["mouseleave", "focusout"]) row.addEventListener(name, () => map.highlightPaper(null));
		list.append(row);
	}
	body.append(total, make("h4", "Nearest papers"), list);
}

// The line under the panel heading: the query, then the method. The dot and the method name stay together (style.css, .method-name),
// so "TF-IDF" never breaks at its hyphen.
function setSubheading(query, method) {
	$("gap-subheading").replaceChildren(`“${query}” `, make("span", `· ${METHOD_NAMES[method] || method}`, "method-name"));
}

// Open the topic panel and its progress line.
function showTopicPanel(topic) {
	$("gap-heading").textContent = "Topic";
	setSubheading(topic.query, topic.method);
	setPanelView("topic");
	setPanelCollapsed(false);
	showProgress({ busy: false, parts: [["Read ", count(topic.related_papers.length), " related papers"]] });
}

// The "Find gaps" button: ask the engine for the gaps of the topic on screen.
async function findGaps() {
	const topic = currentTopic;
	if (!topic || currentGaps || document.body.classList.contains("searching")) return; // the topic on screen is about to change
	const thisSearch = ++searchCounter;
	setFindGapsBusy(true);
	$("error-notice").hidden = true;
	showProgress({ busy: true, parts: [["Finding gaps near your query"]] });
	let response = null;
	try {
		response = await searchGaps(topic.query, topic.method);
	} catch {
		// The code below shows the error message.
	}
	if (thisSearch !== searchCounter || currentTopic !== topic) return; // a newer search, or the start page, took over
	setFindGapsBusy(false);
	if (!response) {
		showTopicPanel(topic);
		$("error-notice").textContent = "Finding gaps failed. Check that the engine is running.";
		$("error-notice").hidden = false;
		return;
	}
	pushUrl(searchUrl(topic.query, topic.method, true));
	await showGaps(response, -1);
}

// Ignore the answer of a search that is still running, and show the progress line of the results on screen again.
function stopRunningSearch() {
	searchCounter++;
	document.body.classList.remove("searching");
	if (currentGaps) updateProgress(currentGaps);
	else if (currentTopic) showProgress({ busy: false, parts: [["Read ", count(currentTopic.related_papers.length), " related papers"]] });
	setFindGapsBusy(false);
}

// The "Back to topic" link: remove the gap and the gap cards, and show the topic panel again.
function backToTopic() {
	const topic = currentTopic;
	if (!topic || !currentGaps) return;
	currentGaps = null;
	$("gap-list").replaceChildren();
	hideTooltip();
	closePaper();
	$("error-notice").hidden = true;
	showTopicPanel(topic);
	mapReady.then(map.hideGaps).catch(() => {});
}

// Fill the panel with a /gaps response: one card per gap. Then ask for the write-up of every gap that has none yet.
// gapNumber is the gap to select and expand. If there is no such gap, gap 1 is selected and every card stays collapsed.
async function showGaps(response, gapNumber) {
	// The engine returns no gaps when too few related papers sit together on the map. The topic stays on screen.
	if (response.gaps.length === 0) {
		showTopicPanel(response);
		$("error-notice").textContent = "No gaps found near this search. Try a broader search, or switch between SPECTER2 and TF-IDF.";
		$("error-notice").hidden = false;
		history.replaceState(null, "", searchUrl(response.query, response.method, false)); // the address names the view on screen
		return;
	}
	currentGaps = response;
	selectedGap = -1;
	closePaper();
	const list = $("gap-list");
	list.replaceChildren();
	response.gaps.forEach((gap, index) => {
		const card = make("article", undefined, "gap-card");
		fillCard(card, gap, index);
		card.addEventListener("click", (event) => {
			if (!card.classList.contains("expanded")) chooseGap(index, true);
			else if (event.target.closest("h3") && event.detail < 2) chooseGap(index, false); // the second click of a double click does not undo the first
		});
		card.addEventListener("mousedown", (event) => {
			if (event.detail > 1 && event.target.closest("h3")) event.preventDefault(); // a double click on the title selects no word
		});
		list.append(card);
	});
	$("gap-heading").textContent = response.gaps.length === 1 ? "1 gap" : `${response.gaps.length} gaps`;
	setSubheading(response.query, response.method);
	setPanelView("gaps");
	setPanelCollapsed(false);
	updateProgress(response);
	chooseGap(response.gaps[gapNumber] ? gapNumber : 0, Boolean(response.gaps[gapNumber]));
	loadWriteups(response); // do not wait: the cards fill while the gap appears
	try {
		await mapReady;
		if (currentGaps === response) map.showGaps(response, selectedGap);
	} catch (error) {
		// The map file is missing. The cards still show; start() already reported the problem.
	}
}

// Select one gap: tint its card, show the gap on the map, and scroll the card into view. With expand true, the card also shows everything.
// At most one card is expanded. A card click and the arrow keys call this. A number with no card changes nothing.
function chooseGap(index, expand) {
	const cards = document.querySelectorAll(".gap-card");
	if (!cards[index]) return;
	cards.forEach((card, number) => {
		card.classList.toggle("selected", number === index);
		card.classList.toggle("expanded", expand && number === index);
	});
	cards[index].scrollIntoView({ block: expand ? "start" : "nearest", behavior: "smooth" });
	if (index !== selectedGap) map.selectGap(index);
	selectedGap = index;
}

// ---------- Gap cards ----------

// One paper row of the open card: the title opens the paper card. Pointing at the row rings the paper's dot on the map.
// A paper that the idea builds on has a small "builds on" tag.
function makePaperItem(paper, buildsOn) {
	const item = make("li");
	const open = make("button", paper.title || paper.id, "paper-open");
	open.type = "button";
	open.addEventListener("click", (event) => {
		event.stopPropagation();
		showPaper(paper.id);
	});
	item.append(open);
	if (buildsOn) item.append(make("span", "builds on", "paper-tag"));
	for (const name of ["mouseenter", "focusin"]) item.addEventListener(name, () => map.highlightPaper(paper.id));
	for (const name of ["mouseleave", "focusout"]) item.addEventListener(name, () => map.highlightPaper(null));
	return item;
}

// The line that tells how the idea compares with real papers, or null when the gap has no check.
// "no": none of the nearest papers covers the idea. "partly" and "yes": the closest paper is a link that opens the paper card.
function makeCheckLine(check) {
	if (!check) return null;
	const line = make("p", undefined, "gap-check");
	const start = `Checked against the ${check.checked} nearest papers`;
	const what = check.verdict === "yes" ? "may already cover this idea" : "covers part of this idea";
	if (check.verdict === "no") {
		line.textContent = `${start}: none covers this idea.`;
	} else if (check.closest) {
		// A link and not a button: a button cannot break across lines, so a long title would leave a gap before and after it.
		const link = make("a", check.closest.title, "check-link");
		link.href = `https://arxiv.org/abs/${check.closest.id}`;
		link.addEventListener("click", (event) => {
			event.preventDefault();
			event.stopPropagation();
			showPaper(check.closest.id, check.closest.title);
		});
		line.append(`${start}. The closest, `, link, ` ${what}.`);
	} else {
		line.textContent = `${start}: one ${what}.`;
	}
	return line;
}

// The "Copy link" button: copies the address that opens the site at this gap.
function makeCopyButton(index) {
	const button = make("button", "Copy link", "copy-link");
	button.type = "button";
	button.addEventListener("click", async (event) => {
		event.stopPropagation();
		const url = location.origin + location.pathname + searchUrl(currentGaps.query, currentGaps.method, true, index);
		try {
			await navigator.clipboard.writeText(url);
			button.textContent = "Copied";
			setTimeout(() => { button.textContent = "Copy link"; }, 2000);
		} catch {
			// No clipboard (an address that is not secure, or the browser said no). A long address in the button would widen the list, so a dialog shows it.
			window.prompt("Copy this link:", url);
		}
	});
	return button;
}

// Put the content in a card. A card keeps its element, so a card that is open stays open when its write-up arrives.
// A closed card shows the number, the title, and 2 lines of the abstract. The open card shows the details too (style.css).
function fillCard(card, gap, index) {
	const pending = isPending(gap);
	card.classList.toggle("drafting", pending && !gap.failed);
	card.replaceChildren();
	const body = make("div", undefined, "gap-body");
	card.append(make("span", String(index + 1), "gap-number"), body);

	const title = make("h3", pending ? (gap.failed ? "The write-up failed" : "Drafting the idea") : gap.title);
	if (pending && !gap.failed) title.append(make("span", "...", "dots"));
	body.append(title);
	if (!pending) body.append(make("p", gap.abstract, "gap-abstract"));
	else if (gap.failed) body.append(make("p", "The engine did not return this write-up. Search again to retry.", "gap-abstract"));
	else body.append(make("div", undefined, "gap-bar")); // a thin bar that moves

	const details = make("div", undefined, "gap-details");
	details.append(makeCopyButton(index));
	if (!pending) {
		details.append(make("h4", "Why this paper does not exist yet"), make("p", gap.reason, "gap-reason"));
		const check = makeCheckLine(gap.check);
		if (check) details.append(check);
	}
	details.append(make("h4", "The 10 related papers closest to this spot"));
	const buildsOn = new Set(gap.builds_on || []);
	const list = make("ul", undefined, "paper-list");
	for (const paper of gap.papers) list.append(makePaperItem(paper, buildsOn.has(paper.id)));
	details.append(list);
	body.append(details);
}

// One engine request for each write-up. The engine writes a gap during the request and does not notice a second request for the same gap,
// so a visitor who goes Back and then Forward while a write-up runs must not start the same write-up again.
const writeupRequests = new Map();
function askWriteup(query, method, index) {
	const key = `${method}|${index}|${query}`;
	if (!writeupRequests.has(key)) {
		const request = getWriteup(query, method, index);
		request.catch(() => writeupRequests.delete(key)); // a failed request may be tried again
		writeupRequests.set(key, request);
	}
	return writeupRequests.get(key);
}

// Ask the engine for every pending write-up at the same time. Each card fills when its answer arrives.
// A failed write-up changes only its own card. If the visitor searched again meanwhile, the answer is dropped.
function loadWriteups(response) {
	response.gaps.forEach(async (gap, index) => {
		if (!isPending(gap)) return;
		let writeup = null;
		try {
			writeup = await askWriteup(response.query, response.method, index);
		} catch {
			// The card shows the error below.
		}
		if (currentGaps !== response) return;
		if (writeup) Object.assign(gap, writeup);
		else gap.failed = true;
		const card = document.querySelectorAll(".gap-card")[index];
		if (card) fillCard(card, gap, index);
		updateProgress(response);
	});
}

// ---------- Progress line ----------

// Show the progress line, or hide it with null. parts is a list of [text before, number, text after], and the number prints in bold.
// busy true shows a spinner. busy false shows a red dot.
function showProgress(state) {
	const line = $("progress");
	line.hidden = state === null;
	if (state === null) return;
	line.classList.toggle("busy", state.busy);
	const text = $("progress-text");
	text.replaceChildren();
	state.parts.forEach(([before, number, after], i) => {
		if (i > 0) text.append(make("span", "·", "progress-separator"));
		text.append(before);
		if (number !== undefined) text.append(make("b", String(number)), after || "");
	});
}

// Write the progress line of a /gaps response. The spinner stays while a write-up is still being written. A failed write-up is not pending.
function updateProgress(response) {
	const { read, spots, corpus } = response.stats;
	showProgress({
		busy: response.gaps.some((gap) => isPending(gap) && !gap.failed),
		parts: [["Read ", count(read), " related papers"], ["scored ", count(spots), " spots between them"],
			["", response.gaps.length, response.gaps.length === 1 ? " gap" : " gaps"], ["each checked against ", count(corpus), " papers"]],
	});
}

// ---------- Panel size ----------

// "Hide" shrinks the panel to its header.
function setPanelCollapsed(collapsed) {
	$("gap-panel").classList.toggle("collapsed", collapsed);
	$("gap-toggle").textContent = collapsed ? "Show" : "Hide";
	updateCovered();
}

// The width in pixels of the map part that the panel covers. map.js moves the camera around it.
// offsetLeft ignores the panel's slide-in movement, so this works while the panel is still sliding in.
function coveredWidth() {
	if ($("gap-panel").classList.contains("collapsed") || !$("gap-panel").dataset.view) return 0;
	return $("map-container").clientWidth - $("gap-panel").offsetLeft;
}

// The map hint and the progress line stay left of the panel. style.css reads this number (--covered).
function updateCovered() {
	$("map-container").style.setProperty("--covered", `${coveredWidth()}px`);
}

// ---------- Paper card and tooltip ----------

// Put a paper in the paper card. paper is the engine's answer, null (no answer), or undefined (still loading).
function fillPaperCard(id, title, paper) {
	const abstract = $("paper-abstract");
	$("paper-id").textContent = id;
	$("paper-title").textContent = (paper && paper.title) || title || findTitle(id) || id;
	$("paper-link").href = `https://arxiv.org/abs/${id}`;
	abstract.classList.toggle("loading", paper === undefined);
	abstract.textContent = paper === undefined ? "Loading the abstract..." : (paper && paper.abstract) || "";
	$("paper-card").classList.add("open");
}

// Open the paper card for one paper. The abstract comes from the engine. A quick answer fills the whole card in one step.
// Without this wait, the card would show "Loading" for a moment, shrink, and grow again, and its text would jump.
// A slow answer shows the title and "Loading the abstract..." first.
async function showPaper(id, title) {
	shownPaperId = id;
	const lookup = getPaper(id);
	const quick = await Promise.race([lookup, new Promise((resolve) => setTimeout(resolve, PAPER_WAIT_MS, undefined))]);
	if (shownPaperId !== id) return; // the visitor opened another paper meanwhile
	fillPaperCard(id, title, quick);
	if (quick !== undefined) return;
	const paper = await lookup;
	if (shownPaperId === id) fillPaperCard(id, title, paper);
}

function closePaper() {
	shownPaperId = null;
	$("paper-card").classList.remove("open");
}

// Put the tooltip below and right of spot (where the pointer was when the tooltip showed).
// Near the right edge of the free map (left of the panel) it moves left. Near the bottom edge it moves above the pointer.
// So it never covers the panel, and the edge never cuts it.
function placeTooltip(spot) {
	const tooltip = $("tooltip");
	const mapBox = $("map-container");
	const maxLeft = mapBox.clientWidth - coveredWidth() - tooltip.offsetWidth - 8;
	const above = spot.y + 12 + tooltip.offsetHeight > mapBox.clientHeight - 8;
	tooltip.style.left = `${Math.max(8, Math.min(spot.x + 12, maxLeft))}px`;
	tooltip.style.top = `${above ? spot.y - 12 - tooltip.offsetHeight : spot.y + 12}px`;
}

// The pointer entered a dot. After HOVER_DELAY_MS, show a tooltip with the paper's title.
// The delay keeps the page from asking the engine about every dot that the pointer crosses.
function onHover(id) {
	clearTimeout(hoverTimer);
	// The map library notices the pointer even through the start page layer. Ignore it there.
	if (document.body.classList.contains("landing")) return;
	hoverId = id;
	hoverTimer = setTimeout(async () => {
		const tooltip = $("tooltip");
		const spot = { ...pointer }; // the tooltip stays here, even if the pointer moves on the dot
		const title = findTitle(id);
		// Show the ID right away, then swap in the title when the engine answers.
		tooltip.textContent = title || id;
		tooltip.style.display = "block";
		placeTooltip(spot);
		if (title) return;
		const paper = await getPaper(id);
		if (hoverId !== id || !paper) return; // the pointer moved to another dot, or no title
		tooltip.textContent = paper.title;
		placeTooltip(spot);
	}, HOVER_DELAY_MS);
}

// Cancel a waiting tooltip and hide a shown one. The map calls this when the pointer leaves a dot.
function hideTooltip() {
	clearTimeout(hoverTimer);
	hoverId = null;
	$("tooltip").style.display = "none";
}

// ---------- URL ----------

// Read ?q=...&method=...&gaps=1&gap=2 from the address bar and show it. &gaps=1 opens the gap view, &gap=2 opens gap 2,
// and without them the topic view opens. ?explore=1 shows the free map. Without a query, the start page shows.
function runFromUrl() {
	const params = new URLSearchParams(location.search);
	const query = params.get("q");
	if (!query) {
		if (params.get("explore")) showExplore();
		else showStartPage();
		return;
	}
	const method = params.get("method") === "tfidf" ? "tfidf" : "specter2";
	const wantGaps = params.get("gaps") === "1";
	const gapNumber = wantGaps && params.get("gap") ? Number(params.get("gap")) - 1 : -1;
	$("query-input").value = query;
	updateSearchButton();
	setMethod(method);
	// The Back and Forward buttons between the two views of one search do not ask the engine again.
	if (currentTopic && currentTopic.query === query.trim() && currentTopic.method === method) {
		stopRunningSearch(); // a search that started from this view must not replace it
		if (wantGaps && !currentGaps) findGaps();
		else if (!wantGaps) backToTopic();
		return;
	}
	runSearch(query, method, false, wantGaps, gapNumber);
}

// ---------- Setup ----------

// Connect every box, button, key, and URL change to its handler.
function connectEvents() {
	const input = $("query-input");
	input.addEventListener("input", updateSearchButton);

	$("search-form").addEventListener("submit", (event) => {
		event.preventDefault();
		runSearch(input.value, currentMethod, true, false);
	});

	// A new method runs the current search again, in the view that shows now (the topic or the gaps).
	// On the start page, it only sets the method.
	for (const button of document.querySelectorAll(".method-button")) {
		button.addEventListener("click", () => {
			// The method that already shows, for the search that shows, changes nothing.
			if (button.dataset.method === currentMethod && currentTopic && currentTopic.query === input.value.trim()) return;
			setMethod(button.dataset.method);
			const onStartPage = document.body.classList.contains("landing");
			if (!onStartPage && input.value.trim()) runSearch(input.value, currentMethod, true, currentGaps !== null);
		});
	}

	// Three ways past the search on the start page: the "Explore the map" button, a click on the map outside the search box
	// (it reaches the white layer over the map), and the Escape key (see below).
	$("explore-button").addEventListener("click", exploreMap);
	$("landing-veil").addEventListener("click", exploreMap);

	$("find-gaps").addEventListener("click", findGaps);
	$("back-button").addEventListener("click", () => {
		history.pushState(null, "", searchUrl(currentTopic.query, currentTopic.method, false));
		backToTopic();
	});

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
	// Hide the tooltip when the pointer leaves the map canvas or enters the panel,
	// so a tooltip never stays on screen over the panel.
	$("map-canvas").addEventListener("pointerleave", hideTooltip);
	$("gap-panel").addEventListener("pointerenter", hideTooltip);

	// Track the pointer on the whole window, because the map library does the same:
	// a hover can start while the pointer is over a floating panel.
	window.addEventListener("pointermove", (event) => {
		const box = $("map-container").getBoundingClientRect();
		pointer = { x: event.clientX - box.left, y: event.clientY - box.top };
	});

	// "/" jumps to the search box, as on many search sites.
	// Escape closes the start page, or the paper card. The arrow keys select a gap, and Enter opens or closes the selected gap.
	document.addEventListener("keydown", (event) => {
		if (event.key === "Escape" && document.body.classList.contains("landing")) {
			exploreMap();
		} else if (event.key === "/" && document.activeElement !== input) {
			event.preventDefault();
			input.focus();
		} else if (event.key === "Escape" && document.activeElement !== input) {
			closePaper();
		} else if (currentGaps && document.activeElement !== input && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
			event.preventDefault();
			chooseGap(selectedGap + (event.key === "ArrowDown" ? 1 : -1), false);
		} else if (currentGaps && event.key === "Enter" && !event.repeat && document.activeElement === document.body) {
			// A visitor with the keyboard opens the selected card with Enter, and closes it with Enter.
			const open = document.querySelectorAll(".gap-card")[selectedGap].classList.contains("expanded");
			chooseGap(selectedGap, !open);
		}
	});

	window.addEventListener("popstate", runFromUrl); // the Back and Forward buttons
}

// Load the map, then show the page that the URL asks for.
function start() {
	showModeLabel();
	// A search link or an explore link skips the start page, so the page does not flash it first.
	const startParams = new URLSearchParams(location.search);
	if (startParams.get("q") || startParams.get("explore")) leaveStartPage();
	connectEvents();

	// Start loading the map now. A search can start before the map is ready.
	// The map library also reports dots under a pointer that rests on a floating panel while the map moves (a zoom after a card click).
	// Only a pointer on the map canvas itself may start a dot tooltip.
	mapReady = map.initMap($("map-canvas"), $("legend"), {
		onHover: (id) => { if ($("map-canvas").matches(":hover")) onHover(id); },
		onLeave: hideTooltip,
		onClick: showPaper,
		coveredWidth,
	});
	// Without the map file, the gap cards still work. The console tells the developer what is missing.
	mapReady.catch((error) => console.error(error));

	$("examples").replaceChildren(...EXAMPLE_QUERIES.map(makeChip));
	runFromUrl();
}

start();
