import {DomainMap} from "./map.js";
import {Backbone} from "./structure.js";

const byId = id => document.getElementById(id);
const num = new Intl.NumberFormat("en-GB");
const fmt = value => num.format(value);
const classStyles = ["", "alpha", "beta", "mixed"];
const state = {classes: new Set([1, 2, 3]), group: null, domain: null, results: [], active: -1};
const search = byId("search");
const results = byId("results");
const filters = byId("filters");
const filterButton = byId("filter-button");
const backbone = new Backbone(byId("structure"), byId("reset-structure"));
let atlas;
let domainMap;
let request;

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

async function get(url, signal) {
  const response = await fetch(url, {signal});
  if (!response.ok) throw new Error("Request failed (" + response.status + ")");
  return response.json();
}

function matchesGroup(code, group) {
  return !group || code === group || code.startsWith(group + ".");
}

function setFilter(fit = true) {
  const visible = atlas.domains.filter(domain => state.classes.has(domain.classId) &&
    matchesGroup(domain.code, state.group));
  domainMap.setVisible(visible);
  if (fit) domainMap.fit();
  byId("visible-count").textContent = fmt(visible.length) + (visible.length === 1 ? " domain shown" : " domains shown");
  byId("active-filter").hidden = !state.group;
  byId("filter-label").textContent = state.group
    ? state.group + " · " + (atlas.names[state.group] || "CATH group") : "";
  byId("class-label").textContent = state.classes.size === 3 ? "Classes" : "Classes " + state.classes.size + "/3";
}

function enableClass(classId) {
  state.classes.add(classId);
  filters.querySelector('input[value="' + classId + '"]').checked = true;
}

function showHover(domain, point) {
  const tooltip = byId("tooltip");
  tooltip.hidden = !domain;
  if (!domain) return;
  const box = byId("map-view").getBoundingClientRect();
  tooltip.textContent = domain.id + " · " + domain.code;
  tooltip.style.left = Math.max(3, Math.min(box.width - tooltip.offsetWidth - 4, point.x + 11)) + "px";
  tooltip.style.top = Math.max(3, Math.min(box.height - tooltip.offsetHeight - 4, point.y + 12)) + "px";
}

function showNeighbors(neighbors) {
  const list = byId("neighbors");
  list.replaceChildren();
  list.scrollTop = 0;
  for (const [id, score] of neighbors) {
    const domain = atlas.ids.get(id);
    const button = el("button", "", "neighbor");
    button.type = "button";
    button.dataset.domain = id;
    button.setAttribute("aria-label", id + ", CATH " + domain.code + ", cosine similarity " + score.toFixed(4));
    button.append(
      el("i", "", "dot " + classStyles[domain.classId]),
      el("strong", id),
      el("small", domain.code),
      el("span", score.toFixed(4), "neighbor-score"),
    );
    button.addEventListener("click", () => selectDomain(domain, true));
    list.append(button);
  }
}

async function selectDomain(domain, focus, writeURL = true) {
  if (!domain) return;
  if (focus && !domainMap.visible.has(domain)) {
    enableClass(domain.classId);
    if (!matchesGroup(domain.code, state.group)) state.group = null;
    setFilter(false);
  }
  domainMap.select(domain, focus);
  if (writeURL) {
    const url = new URL(location.href);
    url.searchParams.set("domain", domain.id);
    history.replaceState(null, "", url);
  }
  if (state.domain === domain) return;
  state.domain = domain;
  request?.abort();
  request = new AbortController();
  const current = request;
  byId("center-domain").disabled = false;
  byId("inspection-empty").hidden = true;
  byId("inspection-content").hidden = false;
  byId("domain-id").textContent = domain.id;
  byId("domain-name").textContent = atlas.names[domain.code] || "CATH superfamily " + domain.code;
  byId("domain-code").textContent = domain.code;
  byId("domain-length").textContent = domain.length ? fmt(domain.length) + " aa" : "Unavailable";
  byId("cath-link").href = "https://www.cathdb.info/version/v4_4_0/domain/" + encodeURIComponent(domain.id);
  const neighbors = byId("neighbors");
  neighbors.replaceChildren(el("p", "Finding nearest domains…"));
  const message = byId("structure-message");
  message.textContent = "Loading backbone…";
  message.hidden = false;
  backbone.setTrace([]);
  try {
    const detail = await get("/api/domain/" + encodeURIComponent(domain.id), current.signal);
    if (current.signal.aborted) return;
    showNeighbors(detail.neighbors);
    backbone.setTrace(detail.trace);
    message.hidden = detail.trace.length > 0;
    if (!message.hidden) message.textContent = "Local backbone unavailable";
  } catch (error) {
    if (current.signal.aborted) return;
    neighbors.replaceChildren(el("p", "Neighbors could not be loaded."));
    message.textContent = "Backbone could not be loaded";
  }
}

function setActive(index) {
  state.active = index;
  for (const [i, option] of [...results.querySelectorAll('[role="option"]')].entries()) {
    option.setAttribute("aria-selected", String(i === index));
    if (i === index) {
      search.setAttribute("aria-activedescendant", option.id);
      option.scrollIntoView({block: "nearest"});
    }
  }
  if (index === -1) search.removeAttribute("aria-activedescendant");
}

function closeSearch() {
  results.hidden = true;
  search.setAttribute("aria-expanded", "false");
  setActive(-1);
}

function chooseResult(item) {
  search.value = "";
  closeSearch();
  if (item.domain) {
    selectDomain(item.domain, true);
  } else {
    state.group = item.code;
    enableClass(Number(item.code[0]));
    setFilter();
  }
}

function searchResults() {
  const query = search.value.trim().toLowerCase();
  results.replaceChildren();
  state.results = [];
  if (!query || !atlas) {
    closeSearch();
    return;
  }
  const appendDomain = domain => state.results.push({
    domain,
    key: domain.id,
    label: domain.code + (atlas.names[domain.code] ? " · " + atlas.names[domain.code] : ""),
  });

  const exact = atlas.ids.get(search.value.trim());
  if (exact) appendDomain(exact);
  const groupMatches = atlas.groups.filter(group => group.key === query ||
    group.key.startsWith(query) || group.label.toLowerCase().includes(query));
  groupMatches.sort((a, b) => Number(b.key === query) - Number(a.key === query) ||
    Number(b.key.startsWith(query)) - Number(a.key.startsWith(query)) ||
    Number(b.label.toLowerCase().startsWith(query)) - Number(a.label.toLowerCase().startsWith(query)) ||
    b.count - a.count || a.key.localeCompare(b.key, "en", {numeric: true}));
  if (groupMatches[0]?.key === query) state.results.push(groupMatches.shift());

  if (/^[a-z0-9_]+$/.test(query)) {
    for (const domain of atlas.domains) {
      if (state.results.length >= 5) break;
      if (domain !== exact && domain.lower.startsWith(query)) appendDomain(domain);
    }
  }
  state.results.push(...groupMatches.slice(0, 9 - state.results.length));
  for (const [i, item] of state.results.entries()) {
    const option = el("button", "", "result");
    option.type = "button";
    option.id = "option-" + i;
    option.tabIndex = -1;
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", "false");
    const label = item.domain ? item.label : item.label + " · " + fmt(item.count) + " domains";
    option.append(el("strong", item.key), el("small", label));
    option.addEventListener("pointerdown", event => event.preventDefault());
    option.addEventListener("click", () => chooseResult(item));
    results.append(option);
  }
  if (!state.results.length) results.append(el("p", "No matching domains or CATH groups.", "result-empty"));
  setActive(-1);
  results.hidden = false;
  search.setAttribute("aria-expanded", "true");
}

function toggleFilters(open) {
  filters.hidden = !open;
  filterButton.setAttribute("aria-expanded", String(open));
}

search.addEventListener("input", searchResults);
search.addEventListener("focus", searchResults);
search.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    closeSearch();
    return;
  }
  if (results.hidden || !state.results.length) return;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const change = event.key === "ArrowDown" ? 1 : -1;
    const count = state.results.length;
    const current = state.active === -1 && change < 0 ? 0 : state.active;
    setActive((current + change + count) % count);
  } else if (event.key === "Enter") {
    event.preventDefault();
    chooseResult(state.results[Math.max(0, state.active)]);
  }
});
filterButton.addEventListener("click", () => toggleFilters(filters.hidden));
filters.addEventListener("change", event => {
  const value = Number(event.target.value);
  if (event.target.checked) state.classes.add(value);
  else state.classes.delete(value);
  setFilter();
});
byId("clear-filter").addEventListener("click", () => {
  state.group = null;
  setFilter();
});
document.addEventListener("pointerdown", event => {
  if (!event.target.closest(".search")) closeSearch();
  if (!event.target.closest("#filters, #filter-button")) toggleFilters(false);
});
document.addEventListener("focusin", event => {
  if (!event.target.closest(".search")) closeSearch();
  if (!event.target.closest("#filters, #filter-button")) toggleFilters(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "/" && !event.target.closest("input, textarea, [contenteditable]") && !byId("about").open) {
    event.preventDefault();
    search.focus();
  }
  if (event.key === "Escape" && !filters.hidden) {
    toggleFilters(false);
    filterButton.focus();
  }
});
byId("about-open").addEventListener("click", () => byId("about").showModal());
byId("zoom-in").addEventListener("click", () => domainMap?.zoom(1.5));
byId("zoom-out").addEventListener("click", () => domainMap?.zoom(1 / 1.5));
byId("zoom-fit").addEventListener("click", () => domainMap?.fit());
byId("center-domain").addEventListener("click", () => selectDomain(state.domain, true));
for (const button of document.querySelectorAll(".modes button")) {
  button.addEventListener("click", () => {
    const mode = button.dataset.mode;
    document.querySelectorAll(".modes button").forEach(modeButton => {
      modeButton.setAttribute("aria-pressed", String(modeButton === button));
    });
    byId("density-legend").hidden = mode !== "density";
    byId("points-legend").hidden = mode !== "points";
    domainMap?.setMode(mode);
  });
}

async function init() {
  const data = await get("/api/atlas");
  const groups = new Map();
  const domains = data.domains.map(([id, x, y, codeIndex, length]) => {
    const code = data.codes[codeIndex];
    let prefix = code;
    while (prefix) {
      groups.set(prefix, (groups.get(prefix) || 0) + 1);
      const lastDot = prefix.lastIndexOf(".");
      prefix = lastDot === -1 ? "" : prefix.slice(0, lastDot);
    }
    return {id, lower: id.toLowerCase(), x, y, code, classId: Number(code[0]), length};
  });
  atlas = {
    domains,
    ids: new Map(domains.map(domain => [domain.id, domain])),
    names: data.names,
    groups: Array.from(groups, ([key, count]) => ({key, count, code: key, label: data.names[key] || "CATH group"})),
  };
  domainMap = new DomainMap(byId("map"), byId("overview"), domains, {
    hover: showHover,
    select: domain => selectDomain(domain, false),
    zoom: factor => { byId("zoom-value").textContent = factor.toFixed(1) + "×"; },
  });
  const mode = document.querySelector(".modes [aria-pressed='true']").dataset.mode;
  domainMap.setMode(mode);
  byId("total").textContent = fmt(data.count);
  byId("families").textContent = fmt(data.codes.length);
  byId("dims").textContent = fmt(data.dims);
  byId("visible-count").textContent = fmt(data.count) + " domains shown";
  byId("coverage").textContent = "This atlas contains " + fmt(data.count) + " production embeddings. " +
    "Coverage is " + fmt(data.classRosterCovered) + " of " + fmt(data.classRosterCount) +
    " S100 domains in classes 1–3 and " + fmt(data.rosterCovered) + " of " + fmt(data.rosterCount) +
    " across the full CATH v4.4 S100 roster.";
  search.disabled = filterButton.disabled = false;
  byId("map-loading").hidden = true;
  const requested = atlas.ids.get(new URL(location.href).searchParams.get("domain"));
  selectDomain(requested || atlas.ids.get("1oaiA00") || domains[0], Boolean(requested), false);
}

init().catch(error => {
  byId("map-loading").textContent = "The atlas could not be loaded. Refresh to retry.";
  byId("visible-count").textContent = "Atlas unavailable";
  console.error(error);
});
