// A leaderboard page: fetches the published results and draws the tabs (config.js names them).
// Every value from the results is written as text (textContent), never as HTML.

"use strict";

const B = globalThis.Board || require("./board.js");  // require: the tests run it in Node
/** Every filter off. */
const NO_FILTER = {
  type: B.ALL, family: B.ALL, regime: B.ALL, query: "", license: "", maxParams: 0, since: 0, leaders: false,
};
/** Every filter of the test sets off, in the order of the board. */
const NO_SET_FILTER = { query: "", group: "", license: "", commercial: "", size: "", order: "" };
const state = {
  edition: B.LIVE, board: null, rows: [], ...NO_FILTER, every: false, sort: null,
  sets: { ...NO_SET_FILTER },  // the filters of the Datasets tab
  view: "table",  // the leaderboard as a table or as cards
  request: 0,  // the latest selection (a board or an edition); older replies are dropped
  space: null,  // the Space settings of the board shown
  samples: null,  // samples.json of the edition shown, if it has one (#423)
};
const latest = (request) => request === state.request;

/** The board and the edition named by the address (`#board=<title>&edition=<name>`), so a view
 * can be linked; each is used once, at the start. */
const linked = (() => {
  const params = new URLSearchParams((globalThis.location?.hash || "").slice(1));
  return { board: params.get("board"), edition: params.get("edition") };
})();

/** Write the board and the edition shown into the address, without a new history entry. */
function remember() {
  if (!globalThis.history?.replaceState) return;
  const params = new URLSearchParams();
  if ((globalThis.SPACES || []).length > 1) params.set("board", B.space().title);
  if (state.edition !== B.LIVE) params.set("edition", state.edition);
  const hash = params.toString();
  const { pathname, search } = globalThis.location;
  globalThis.history.replaceState(null, "", hash ? `#${hash}` : pathname + search);
}
/** The rows that pass the filters. */
const shown = () => B.filterRows(state.rows, state.type, state.family, state.regime, state);
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, text = "") {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text) node.textContent = text;
  return node;
}

/** The columns with the name of a row: they stay in view when a table scrolls sideways. */
const NAMES = ["Model", "Test set"];

/** The classes of a column: numbers to the right, the name, the score that ranks the board. */
function columnClass(data, i, numeric) {
  const header = data.headers[i];
  return [
    numeric ? "num" : "", NAMES.includes(header) ? "name" : "", header === data.score ? "score" : "",
  ].filter(Boolean).join(" ");
}

/** The bar of a score: full up to the low end of its interval, lighter up to the high end, and a
 * line at the score. The numbers are next to it as text. */
function barNode({ low, high, at }) {
  const percent = (v) => `${(100 * v).toFixed(2)}%`;
  const bar = el("span", { class: "bar", "aria-hidden": "true" });
  bar.appendChild(el("span", { class: "bar-high", style: `width: ${percent(high)}` }));
  bar.appendChild(el("span", { class: "bar-low", style: `width: ${percent(low)}` }));
  bar.appendChild(el("span", { class: "bar-at", style: `left: ${percent(at)}` }));
  return bar;
}

/** The colors of the model types (style.css); any other type is grey, with its name. */
const TYPE_COLORS = ["specialized", "vlm", "foundation"];
const typeClass = (type) => `type-${TYPE_COLORS.includes(type) ? type : "other"}`;

function cellNode(cell, header, name) {
  const td = el("td", name ? { class: name } : {});
  if (cell.href) {
    const a = el("a", { href: cell.href, target: "_blank", rel: "noopener" }, cell.text);
    td.appendChild(a);
  } else if (cell.type) {
    td.appendChild(el("span", { class: `chip ${typeClass(cell.type)}` }, cell.text));
  } else if (cell.bar) {
    td.appendChild(barNode(cell.bar));
    td.appendChild(el("span", {}, cell.text));
  } else {
    td.textContent = cell.text;
  }
  if (cell.heat !== undefined) {  // a shade of the share, behind the number
    td.setAttribute("class", `${name} heat`.trim());
    td.setAttribute("style", `--heat: ${cell.heat.toFixed(3)}`);
  }
  td.dataset.header = header;
  return td;
}

const still = () => globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Where each row of a table is, by its text. */
function placesOf(container) {
  const rows = [...container.querySelectorAll("tbody tr")];
  return new Map(rows.map((tr) => [tr.textContent, tr.getBoundingClientRect().top]));
}

/** Slide the rows of a sorted table from their earlier places, so the eye can follow a model. */
function slideFrom(before, container) {
  container.dataset.sorted = "1";  // the bars are not drawn from zero again
  if (still()) return;
  for (const tr of container.querySelectorAll("tbody tr")) {
    const by = before.get(tr.textContent) - tr.getBoundingClientRect().top;
    if (by) tr.animate([{ transform: `translateY(${by}px)` }, { transform: "none" }], { duration: 350, easing: "ease-out" });
  }
}

const noMatch = () => el("p", { class: "empty" }, "No model matches these filters.");

/** A table with headers that sort it when clicked (numbers high to low, text A to Z). */
function drawTable(container, data) {
  const rows = [...data.rows];
  const sort = state.sort;
  if (sort && sort.container === container.id) {
    const i = data.headers.indexOf(sort.header);
    if (i >= 0) {
      rows.sort((a, b) => {
        const x = a[i];
        const y = b[i];
        const unranked = (c) => c.text === "unranked";
        if (unranked(x) || unranked(y)) return unranked(x) - unranked(y); // last in both directions
        if (x.value !== undefined || y.value !== undefined) {
          const vx = x.value ?? -Infinity;
          const vy = y.value ?? -Infinity;
          const order = B.ASCENDING.includes(sort.header) ? vx - vy : vy - vx;
          return sort.reverse ? -order : order;
        }
        const order = x.text.localeCompare(y.text);
        return sort.reverse ? -order : order;
      });
    }
  }
  // a column without a value in any row takes no room
  const used = data.headers.map((h, i) => h !== data.hide
    && (!rows.length || rows.some((r) => r[i].text !== "")));
  const table = el("table");
  const head = el("tr");
  const active = sort && sort.container === container.id ? sort.header : null;
  const numeric = (i) => data.rows.some((r) => r[i].value !== undefined && r[i].value !== null);
  data.headers.forEach((h, at) => {
    if (!used[at]) return;
    const name = columnClass(data, at, numeric(at));
    const th = el("th", { scope: "col", ...(name ? { class: name } : {}) });
    if (h === active) {
      // Ranks (low to high) and text (A to Z) sort ascending first; other numbers descending.
      const column = data.headers.indexOf(h);
      const numeric = data.rows.some((r) => r[column].value !== undefined);
      const ascendingFirst = B.ASCENDING.includes(h) || !numeric;
      th.setAttribute("aria-sort", ascendingFirst !== sort.reverse ? "ascending" : "descending");
    }
    const button = el("button", { type: "button", class: "sort", title: `Sort by ${h}` }, h);
    button.addEventListener("click", () => {
      const same = state.sort && state.sort.container === container.id && state.sort.header === h;
      state.sort = { container: container.id, header: h, reverse: same ? !state.sort.reverse : false };
      const before = placesOf(container);
      drawTable(container, data);
      slideFrom(before, container);
      for (const b of container.querySelectorAll("button.sort")) {
        if (b.textContent === h) b.focus();  // keep the focus on the header just used
      }
    });
    th.appendChild(button);
    const card = (data.links || {})[h];
    if (card) {  // a dataset column: a link to its card next to the sort button
      th.appendChild(el("a", {
        href: card, target: "_blank", rel: "noopener", class: "card-link",
        title: `Card of ${h}`, "aria-label": `Card of ${h}`,
      }, "↗"));
    }
    head.appendChild(th);
  });
  table.appendChild(el("thead")).appendChild(head);
  const body = table.appendChild(el("tbody"));
  // the groups of models without a significant difference, while the rows are in the order of the rank
  const ties = data.ties && (!active || active === "Rank" || active === data.ties)
    ? data.headers.indexOf(data.ties) : -1;
  rows.forEach((r, n) => {
    const tr = body.appendChild(el("tr", { style: `--row: ${Math.min(n, 20)}` }));
    if (ties >= 0) {
      if (r[ties].value === 1) tr.setAttribute("class", "leaders");
      else if (n && r[ties].text !== rows[n - 1][ties].text) tr.setAttribute("class", "next-group");
    }
    r.forEach((cell, i) => {
      if (!used[i]) return;
      const number = cell.value !== undefined && cell.value !== null;
      tr.appendChild(cellNode(cell, data.headers[i], columnClass(data, i, number)));
    });
  });
  const none = rows.length ? [] : [noMatch()];
  container.replaceChildren(table, ...none);
}

/** The titles and values of a card as a list. */
function factsNode(facts) {
  const list = el("dl", { class: "facts" });
  for (const [title, cell] of facts) {
    const fact = list.appendChild(el("div"));
    fact.appendChild(el("dt", {}, title));
    const value = fact.appendChild(el("dd"));
    if (cell.href) value.appendChild(el("a", { href: cell.href, target: "_blank", rel: "noopener" }, cell.text));
    else value.textContent = cell.text;
  }
  return list;
}

/** The card of a model (B.modelCards): what its row of the table has, without a wide table. */
function modelCard(card, n) {
  const node = el("article", {
    class: `model-card ${typeClass(card.type)}${card.leads ? " leads" : ""}`, style: `--row: ${Math.min(n, 20)}`,
  });
  node.appendChild(el("span", { class: "card-rank" }, card.rank.value === undefined ? card.rank.text : `#${card.rank.text}`));
  const name = node.appendChild(el("h3"));
  name.appendChild(el("a", { href: card.name.href, target: "_blank", rel: "noopener" }, card.name.text));
  node.appendChild(el("span", { class: `chip ${typeClass(card.type)}` }, card.typeTitle));
  const score = node.appendChild(el("p", { class: "card-score" }));
  score.appendChild(el("strong", {}, card.score.text));
  score.appendChild(el("span", {}, card.scoreTitle));
  if (card.score.bar) node.appendChild(barNode(card.score.bar));
  const notes = [card.interval && `${card.intervalTitle}: ${card.interval}`, card.gap].filter(Boolean);
  for (const note of notes) node.appendChild(el("p", { class: "card-note" }, note));
  node.appendChild(factsNode(card.facts));
  if (card.more.length) {
    const more = node.appendChild(el("details"));
    more.appendChild(el("summary", {}, "Paper, license and training"));
    more.appendChild(factsNode(card.more));
  }
  return node;
}

function drawLeaderboard() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  $("caption").textContent = B.lead(state.board, shown(), state.edition);
  $("reading").textContent = B.reading(state.board, shown());
  const data = B.table(state.board, shown(), state.every, state.rows);
  drawTable($("board-table"), data);
  const cards = B.modelCards(state.board, state.rows, shown(), state.every);
  $("board-cards").replaceChildren(...(cards.length ? cards.map(modelCard) : [noMatch()]));
  $("board-table").hidden = state.view === "cards";
  $("board-cards").hidden = state.view !== "cards";
  // the note of a mark (dagger, double dagger) is shown when a row has the mark
  for (const note of document.querySelectorAll("[data-mark]")) {
    note.hidden = !data.rows.some((r) => r.some((c) => c.text.includes(note.dataset.mark)));
  }
}

/** The test sets of the board, each as {column title: cell} (B.datasetsTable). */
const SET_FACTS = [
  "Samples", "Split", "Year", "Averaged", "License", "Redistribution", "Commercial use", "Source", "Paper",
];

/** What the card of a test set says, the name first with a link to the card itself. */
function setCard(set, heading, titles = SET_FACTS) {
  const node = el("article", { class: "set-card" });
  const name = set["Test set"];
  node.appendChild(el(heading)).appendChild(el("a", { href: name.href, target: "_blank", rel: "noopener" }, name.text));
  if (set.Title.text) node.appendChild(el("p", { class: "set-title" }, set.Title.text));
  node.appendChild(factsNode(titles.filter((t) => set[t].text).map((t) => [t, set[t]])));
  return node;
}

function drawDataset() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  const select = $("dataset");
  const names = B.datasetOrder(state.board, state.rows);
  const current = names.includes(select.value) ? select.value : names[0];
  select.replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  select.value = current;
  const set = B.testSets(state.board).find((s) => s["Test set"].text === current);
  const card = B.datasetLinks(state.board)[current];
  const link = $("dataset-card");
  link.hidden = !card || Boolean(set);  // the name in the facts below links to the card already
  if (card) link.setAttribute("href", card);
  $("dataset-facts").replaceChildren(...(set ? [setCard(set, "h3")] : []));
  drawTable($("dataset-table"), B.datasetTable(shown(), current, state.rows, set && set.Samples.value));
  drawGroups(current);
  drawCurves(current);
}

/** The MAE by group of a test set, on pages that have the view (age): not looked up with $. */
function drawGroups(dataset) {
  const body = document.getElementById("groups-body");
  if (!body) return;
  const names = B.groupings(shown(), dataset);
  body.hidden = !names.length;
  if (!names.length) return;
  const select = document.getElementById("groups-by");
  const current = names.includes(select.value) ? select.value : names[0];
  const title = (n) => {
    if (n === B.AGE_GROUPS) return "Age group";
    const layer = n.slice("layer:".length);
    return layer[0].toUpperCase() + layer.slice(1);
  };
  select.replaceChildren(...names.map((n) => el("option", { value: n }, title(n))));
  select.value = current;
  drawTable(document.getElementById("groups-table"), B.shaded(B.groupTable(shown(), dataset, current)));
}

/** The error against the share of the samples answered (#965), on the pages of single-label
 * boards: not looked up with $. The legend gives the values at the share under the pointer. */
function drawCurves(dataset) {
  const body = document.getElementById("curves-body");
  if (!body) return;
  const curves = B.errorCurves(state.rows, shown(), dataset);
  body.hidden = !curves.length;
  if (!curves.length) return;
  const W = chartWidth(), H = 400, L = 60, R = 20, T = 20, Bm = 50;
  const { svg, add } = drawing("Error against the share of the samples answered", W, H);
  const max = Math.max(...curves.flatMap((c) => c.points.map((p) => p.y)));
  const step = B.tickStep(max);
  const top = Math.max(1, Math.ceil(max / step)) * step;
  const sx = (v) => L + (v / 100) * (W - L - R);
  const sy = (v) => H - Bm - (v / top) * (H - T - Bm);
  for (let v = 0; v <= top; v += step) {
    add("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "grid" });
    add("text", { x: L - 8, y: sy(v) + 4, class: "tick", "text-anchor": "end" }, String(v));
  }
  for (let v = 0; v <= 100; v += 20) {
    add("text", { x: sx(v), y: H - Bm + 18, class: "tick", "text-anchor": "middle" }, String(v));
  }
  add("text", { x: (L + W - R) / 2, y: H - 10, class: "axis", "text-anchor": "middle" }, "Samples answered, the surest first (%)");
  add("text", { x: 16, y: (T + H - Bm) / 2, class: "axis", "text-anchor": "middle", transform: `rotate(-90 16 ${(T + H - Bm) / 2})` }, "Error on them (%)");
  // the grey curves first, so that they are under the colored ones
  for (const c of [...curves].sort((a, b) => (a.slot ? 1 : 0) - (b.slot ? 1 : 0))) {
    const d = c.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x)} ${sy(p.y)}`).join(" ");
    const path = add("path", { d, class: `curve curve-${c.slot}` });
    path.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "title")).textContent = c.model;
  }
  const { points } = curves[0];
  const mark = add("line", { y1: T, y2: H - Bm, class: "pointer" });
  const legend = document.getElementById("curves-legend");
  const showAt = (i) => {
    mark.setAttribute("x1", sx(points[i].x));
    mark.setAttribute("x2", sx(points[i].x));
    document.getElementById("curves-at").textContent = `Error on the surest ${points[i].x}% of the samples (%):`;
    legend.replaceChildren(...curves.map((c) => el("span", { class: `key key-${c.slot}` }, `${c.model}: ${c.points[i].y.toFixed(2)}`)));
  };
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    const at = (((e.clientX - box.left) * W) / box.width - L) / (W - L - R);
    showAt(Math.min(points.length - 1, Math.max(0, Math.round(at * points.length) - 1)));
  });
  svg.addEventListener("pointerleave", () => showAt(points.length - 1));
  showAt(points.length - 1);
  document.getElementById("curves-plot").replaceChildren(svg);
  drawTable(document.getElementById("curves-table"), B.curveTable(curves));
}

// the parts of the Samples tab, only on pages that have one (#423): not looked up with $
const part = (id) => document.getElementById(id === "tab" ? "tab-samples" : `samples-${id}`);

/** How many samples each number of models is right on, as a chart of columns with a summary. */
function drawDistribution(samples, dataset) {
  const { models, bars, facts } = B.distribution(samples, dataset);
  part("summary").replaceChildren(...facts.map(({ title, value, note }) => {
    const fact = el("div");
    fact.appendChild(el("dt", {}, title));
    fact.appendChild(el("dd", {}, value));
    fact.appendChild(el("dd", { class: "note" }, note));
    return fact;
  }));
  const W = chartWidth(), H = 300, L = 56, R = 10, T = 24, Bm = 48;
  const { svg, add } = drawing("Samples by the number of models that are right on them", W, H);
  const most = Math.max(...bars.map((b) => b.count));
  const step = B.countStep(most);
  const top = Math.max(1, Math.ceil(most / step)) * step;
  const sy = (v) => H - Bm - (v / top) * (H - T - Bm);
  for (let v = 0; v <= top; v += step) {
    add("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "grid" });
    add("text", { x: L - 8, y: sy(v) + 4, class: "tick", "text-anchor": "end" }, String(v));
  }
  const slot = (W - L - R) / bars.length;
  const wide = Math.min(72, slot * 0.78);
  const every = Math.ceil(24 / slot);  // as many numbers below the axis as there is room for
  for (const { right, count, share } of bars) {
    const x = L + slot * (right + 0.5);
    if (right % every === 0) add("text", { x, y: H - Bm + 18, class: "tick", "text-anchor": "middle" }, String(right));
    if (!count) continue;
    const text = `${right} of ${models} models: ${count} ${count === 1 ? "sample" : "samples"} (${share.toFixed(2)}%)`;
    add("rect", { x: x - wide / 2, width: wide, y: sy(count), height: sy(0) - sy(count), rx: Math.min(4, wide / 4), class: "column" });
    if (slot >= 34) add("text", { x, y: sy(count) - 6, class: "value", "text-anchor": "middle" }, String(count));
    // the whole slot answers to the pointer: a short column is hard to hit
    const hit = add("rect", { x: x - slot / 2, width: slot, y: T, height: H - Bm - T, class: "hit" });
    hit.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "title")).textContent = text;
  }
  add("text", { x: (L + W - R) / 2, y: H - 8, class: "axis", "text-anchor": "middle" }, `Models that are right (of ${models})`);
  add("text", { x: 14, y: (T + H - Bm) / 2, class: "axis", "text-anchor": "middle", transform: `rotate(-90 14 ${(T + H - Bm) / 2})` }, "Samples");
  part("distribution").replaceChildren(svg);
}

/** The Samples tab, on pages that have it and editions that publish samples.json. */
function drawSamples() {
  if (!part("tab")) return;
  const samples = state.samples;
  part("none").hidden = Boolean(samples);
  part("body").hidden = !samples;
  if (!state.board || !samples) return;
  const select = part("dataset");
  const names = B.datasetOrder(state.board, state.rows).filter((n) => n in samples.datasets);
  if (!names.length) {  // views of other test sets than the board's
    part("none").hidden = false;
    part("body").hidden = true;
    return;
  }
  const current = names.includes(select.value) ? select.value : names[0];
  select.replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  select.value = current;
  drawDistribution(samples, current);
  drawTable(part("read-by"), B.readByTable(samples, current));
  const pick = part("sample");
  const ids = samples.datasets[current].hardest.map((h) => h.sample_id);
  const id = ids.includes(pick.value) ? pick.value : ids[0];
  pick.replaceChildren(...ids.map((i) => el("option", { value: i }, i)));
  pick.value = id;
  pick.disabled = !ids.length;
  if (ids.length) {
    drawTable(part("hardest"), B.hardestTable(samples, current));
    drawTable(part("sample-table"), B.sampleTable(samples, current, id, shown()));
  } else {  // none that could be listed without giving its label away
    part("hardest").replaceChildren(el("p", { class: "empty" }, "No sample is listed for this test set."));
    part("sample-table").replaceChildren(el("p", { class: "empty" }, "No sample to choose."));
  }
  drawTable(part("errors"), B.errorsTable(samples, shown()));
  // the confusion of a single-label board, on the pages that have its part
  const model = document.getElementById("samples-model");
  const confusion = document.getElementById("samples-confusion");
  if (!model || !confusion) return;
  const keys = shown().map((r) => `${r.model}@${r.version}`).filter((k) => samples.models.includes(k));
  const key = keys.includes(model.value) ? model.value : keys[0];
  model.replaceChildren(...keys.map((k) => el("option", { value: k }, k)));
  model.value = key;
  drawTable(confusion, B.confusionTable(samples, current, key));
}

/** The filters of the test sets, for a board with several. Returns the test sets they leave. */
function drawSetFilters(sets) {
  $("sets-filters").hidden = sets.length < 2;
  const choices = B.setChoices(sets);
  for (const [key, all] of [
    ["group", "All groups"], ["license", "Any license"], ["commercial", "Any"], ["size", "Any size"],
  ]) setChoice(`sets-${key}`, key, all, choices[key], state.sets, NO_SET_FILTER);
  $("sets-search").value = state.sets.query;
  $("sets-order").value = state.sets.order;
  const left = B.filterSets(sets, state.sets);  // after the choices that this board does not offer are off
  const count = `${sets.length} test sets`;
  $("sets-count").textContent = left.length === sets.length ? count : `${left.length} of ${count}`;
  $("sets-reset").hidden = !Object.keys(NO_SET_FILTER).some((k) => k !== "order" && state.sets[k]);
  return left;
}

function drawDatasets() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  const sets = B.testSets(state.board);
  const left = drawSetFilters(sets);
  if (!left.length) {
    const none = sets.length ? "No test set matches these filters." : "This edition has no dataset details.";
    $("datasets-table").replaceChildren(el("p", { class: "empty" }, none));
    return;
  }
  // a card per test set, under the name of its group when the board has several. Another order
  // than that of the board is one list, with the group on each card
  const several = new Set(sets.map((s) => s.Group.text)).size > 1;
  const inGroups = several && !state.sets.order;
  const groups = inGroups ? [...new Set(left.map((s) => s.Group.text))] : [null];
  $("datasets-table").replaceChildren(...groups.map((group) => {
    const own = inGroups ? left.filter((s) => s.Group.text === group) : left;
    const node = el("div", { class: "set-group" });
    if (inGroups) node.appendChild(el("h3", {}, `${group || "Other"} (${own.length})`));
    const grid = node.appendChild(el("div", { class: "sets" }));
    const titles = several && !inGroups ? ["Group", ...SET_FACTS] : SET_FACTS;
    for (const set of own) grid.appendChild(setCard(set, "h4", titles));
    return node;
  }));
}

/** The width of a chart: that of its panel, so its text has the same size on a phone. */
function chartWidth() {
  const page = globalThis.innerWidth || 1028;
  return Math.min(1314, Math.max(300, page - (page > 600 ? 101 : 58)));  // the inside of a panel
}

/** An empty SVG drawing with a name, and a function that adds an element to it. */
function drawing(label, width, height) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label);
  const add = (tag, attrs, text) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    svg.appendChild(n);
    return n;
  };
  return { svg, add };
}

/** A scatter plot in SVG. A point has its name beside it where there is room; the name of any
 * other point is shown when the pointer is on it. */
function drawPlot() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  const x = $("x-axis").value;
  const y = $("y-axis").value;
  // row by row, so that a point has the type of its own model: two models can share a name
  const pts = shown().flatMap((r) => B.points([r], x, y).map((p) => ({ ...p, type: B.typeOf(r) })));
  const better = B.space().lowerIsBetter ? "Lower" : "Higher";
  $("plot-hint").textContent = `Each point is a model. ${better} is better, and `
    + `${x === "Year" ? "older" : "cheaper"} models are on the left.`;
  const W = chartWidth(), H = 440, L = 60, R = 20, T = 20, Bm = 50;
  const { svg, add } = drawing(`${y} against ${x}`, W, H);
  if (!pts.length) {
    $("plot").replaceChildren(el("p", {}, "No model has this value."));
    return;
  }
  const across = B.axis(pts.map((p) => p.x), B.X_AXES[x][2]);
  const up = B.axis(pts.map((p) => p.y));
  const sx = (v) => L + across.at(v) * (W - L - R);
  const sy = (v) => H - Bm - up.at(v) * (H - T - Bm);
  for (const v of across.ticks) {
    add("line", { x1: sx(v), x2: sx(v), y1: T, y2: H - Bm, class: "grid" });
    add("text", { x: sx(v), y: H - Bm + 18, class: "tick", "text-anchor": "middle" }, B.tickText(v, x === "Year"));
  }
  for (const v of up.ticks) {
    add("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "grid" });
    add("text", { x: L - 8, y: sy(v) + 4, class: "tick", "text-anchor": "end" }, B.tickText(v));
  }
  add("text", { x: (L + W - R) / 2, y: H - 10, class: "axis", "text-anchor": "middle" }, across.logs ? `${x}, log scale` : x);
  add("text", { x: 16, y: (T + H - Bm) / 2, class: "axis", "text-anchor": "middle", transform: `rotate(-90 16 ${(T + H - Bm) / 2})` }, B.axisTitle(y));
  const places = pts.map((p) => ({ x: sx(p.x), y: sy(p.y), width: 6.2 * p.model.length }));
  const sides = B.labelSides(places, { left: L, right: W - R, top: T, bottom: H - Bm });
  pts.forEach((p, i) => {
    const { x: cx, y: cy } = places[i];
    const dot = add("circle", { cx, cy, r: 6, class: `dot ${typeClass(p.type)}` });
    dot.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "title")).textContent = `${p.model}: ${p.y} (${x} ${p.x})`;
    // next to its point in the drawing: the style shows a hidden name while the pointer is on it
    const left = sides[i] === "left" || (!sides[i] && cx > (L + W - R) / 2);
    const middle = sides[i] === "above" || sides[i] === "below";
    add("text", {
      x: cx + (middle ? 0 : left ? -10 : 10), y: cy + 4 + ({ above: -14, below: 14 }[sides[i]] || 0),
      "text-anchor": middle ? "middle" : left ? "end" : "start", class: sides[i] ? "label" : "label label-hidden",
    }, p.model);
  });
  const present = B.types(shown());
  const key = el("p", { class: "type-key" });
  for (const t of present) key.appendChild(el("span", { class: `chip ${typeClass(t)}` }, B.typeTitle(t)));
  $("plot").replaceChildren(...(present.length > 1 ? [key] : []), svg);
}

function setYAxes() {
  const select = $("y-axis");
  const names = B.yAxes(state.rows);
  const current = names.includes(select.value) ? select.value : names[0];
  select.replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  select.value = current;
}

/** The model type selector: shown only when the board has more than one type. */
function setTypes() {
  const select = $("type");
  const names = B.types(state.rows);
  if (!names.includes(state.type)) state.type = B.ALL;
  select.replaceChildren(
    el("option", { value: B.ALL }, "All models"),
    ...names.map((t) => el("option", { value: t }, B.typeTitle(t))),
  );
  select.value = state.type;
  $("type-control").hidden = names.length < 2;
}

/** The prediction family selector (CTC, attention, ...): shown when the rows have families. */
function setFamilies() {
  const select = $("family");
  const names = B.families(state.rows);
  // a hidden filter must not hide rows
  if (!names.includes(state.family) || names.length < 2) state.family = B.ALL;
  select.replaceChildren(
    el("option", { value: B.ALL }, "All families"),
    ...names.map((f) => el("option", { value: f }, f.replaceAll("_", " "))),
  );
  select.value = state.family;
  $("family-control").hidden = names.length < 2;
}

/** The training regime selector: shown when the board specification names regimes. */
function setRegimes() {
  const select = $("regime");
  const names = B.regimes(state.rows);
  if (!names.includes(state.regime) || names.length < 2) state.regime = B.ALL;
  select.replaceChildren(
    el("option", { value: B.ALL }, "All"),
    ...names.map((g) => el("option", { value: g }, g)),
  );
  select.value = state.regime;
  $("regime-control").hidden = names.length < 2;
}

/** A selector of the advanced filters: shown when it has a choice; a choice that the rows do not
 * offer is dropped, so a hidden filter does not hide rows. */
function setChoice(id, key, all, options, chosen = state, none = NO_FILTER) {
  if (!options.some(([value]) => value === chosen[key])) chosen[key] = none[key];
  $(id).replaceChildren(
    el("option", { value: String(none[key]) }, all),
    ...options.map(([value, text]) => el("option", { value: String(value) }, text)),
  );
  $(id).value = String(chosen[key]);
  $(`${id}-control`).hidden = !options.length;
}

const sizeText = (n) => (n >= 1e9 ? `${n / 1e9} B` : `${n / 1e6} M`);

function setChoices() {
  const { licenses, sizes, years } = B.choices(state.rows);
  setChoice("license", "license", "Any license", licenses.map((l) => [l, l]));
  setChoice("params", "maxParams", "Any size", sizes.map((s) => [s, `Up to ${sizeText(s)}`]));
  setChoice("since", "since", "Any year", years.map((y) => [y, `${y} or later`]));
  const grouped = state.rows.some((r) => r.rank_group > 1);
  if (!grouped) state.leaders = false;
  $("leaders-control").hidden = !grouped;
  $("leaders").checked = state.leaders;
  $("search").value = state.query;
}

/** Draw again after a filter changed: nothing is drawn from zero again, so typing is calm. */
function refilter() {
  for (const id of ["board-table", "board-cards"]) $(id).dataset.sorted = "1";
  drawAll();
}

/** How many models the filters leave, and how to clear them. */
function drawFilterState() {
  const used = Object.keys(NO_FILTER).filter((k) => state[k] !== NO_FILTER[k]);
  const hidden = used.filter((k) => k !== "query" && k !== "type").length;  // behind "More filters"
  $("count").textContent = used.length ? `${shown().length} of ${state.rows.length} models` : "";
  $("active-count").textContent = hidden ? `(${hidden})` : "";
  $("reset").hidden = !used.length;
}

/** The numbers at the top of the page: of the whole board, whatever the filters. */
function drawStats() {
  $("stats").replaceChildren(...B.headline(state.board, state.rows).map((stat) => {
    const node = el("div");
    node.appendChild(el("dt", {}, stat.title));
    const value = node.appendChild(el("dd", {}, stat.value));
    if (stat.note) value.appendChild(el("small", {}, stat.note));
    return node;
  }));
}

function drawAll() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  setTypes();
  setFamilies();
  setRegimes();
  setChoices();
  drawFilterState();
  drawStats();
  setYAxes();
  drawLeaderboard();
  drawDataset();
  drawDatasets();
  drawPlot();
  drawSamples();
}

const TIMEOUT_MS = 30000;

async function fetchOk(url, read) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(url, { signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await read(response);
  } catch (error) {
    throw controller.signal.aborted ? new Error(`no reply in ${TIMEOUT_MS / 1000} s`) : error;
  } finally {
    clearTimeout(timer);
  }
}

/** Load an edition of the board in use. Only the latest selection changes the page, and it is
 * checked after every reply: the URLs read globalThis.SPACE, which a board change replaces. A
 * failed edition of the board shown keeps the edition shown before; a failed new board shows
 * no rows, with the selector left on it. */
/** Take the rows, tables, dataset choices and card of the board shown off the page. */
function clearBoard() {
  Object.assign(state, { board: null, rows: [], space: null, samples: null });
  for (const id of ["caption", "reading", "count", "active-count"]) $(id).textContent = "";
  $("plot-hint").textContent = "";
  for (const id of ["stats", "board-table", "board-cards", "dataset-facts", "dataset-table", "datasets-table", "plot", "dataset"]) $(id).replaceChildren();
  $("dataset-card").hidden = true;
  for (const id of ["groups-body", "curves-body"]) {
    const body = document.getElementById(id);
    if (body) body.hidden = true;
  }
  for (const note of document.querySelectorAll("[data-mark]")) note.hidden = true;
  drawSamples();  // hides the views of the earlier board
}

/** Whether results are on their way: an empty table then shows that it is loading. */
function busy(on) {
  $("board-table").setAttribute("aria-busy", String(on));
}

async function load(edition, request = ++state.request, note = "") {
  $("status").textContent = "Loading...";
  busy(true);
  try {
    const { sha } = await fetchOk(B.revisionUrl(edition), (r) => r.json());
    if (!latest(request)) return;
    // samples.json is optional: an edition without it shows no Samples tab content
    const [board, results, samples] = await Promise.all([
      fetchOk(B.fileUrl(sha, "board.json"), (r) => r.json()),
      fetchOk(B.fileUrl(sha, "results.jsonl"), (r) => r.text()),
      part("tab") ? fetchOk(B.fileUrl(sha, "samples.json"), (r) => r.json()).catch(() => null) : null,
    ]);
    if (!latest(request)) return;
    Object.assign(state, { edition, board, rows: B.parseJsonl(results), space: B.space(), samples });
    $("status").textContent = note;
    busy(false);
    for (const id of ["board-table", "board-cards"]) delete $(id).dataset.sorted;
    drawAll();
    remember();
  } catch (error) {
    if (!latest(request)) return;
    busy(false);
    if (state.space === B.space()) {
      $("edition").value = state.edition;
      $("status").textContent = `${edition} could not be loaded (${error.message}); showing ${state.edition}.`;
      return;
    }
    clearBoard();
    $("status").textContent = `The board ${B.space().title} could not be loaded (${error.message}).`;
  }
}

/** The editions of the board of the Space settings in use, then its live edition. The edition
 * selector is off until the list of this board is in, so no edition of another board is
 * chosen; only a later board change replaces this request, and it turns the selector on. */
async function loadEditions() {
  const request = ++state.request;
  let names = [B.LIVE];
  let note = "";
  $("edition").disabled = true;
  $("status").textContent = "Loading...";
  busy(true);
  try {
    const refs = await fetchOk(B.refsUrl(), (r) => r.json());
    names = B.editions((refs.tags || []).map((t) => t.name));
  } catch (error) {
    note = `The list of editions could not be loaded (${error.message}); showing ${B.LIVE} only.`;
  }
  if (!latest(request)) return;
  $("edition").replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  $("edition").disabled = false;
  const first = names.includes(linked.edition) ? linked.edition : B.LIVE;
  linked.edition = null;
  $("edition").value = first;
  await load(first, request, note);
}

/** A Space with several boards (config.js sets globalThis.SPACES): the selector swaps the
 * settings in use (globalThis.SPACE) and loads the chosen board. */
function setBoards() {
  const boards = globalThis.SPACES || [];
  if (boards.length < 2) return;
  $("board").replaceChildren(...boards.map((b, i) => el("option", { value: String(i) }, b.title)));
  $("board-control").hidden = false;
  const at = boards.findIndex((b) => b.title === linked.board);
  if (at > 0) {
    globalThis.SPACE = boards[at];
    $("board").value = String(at);
  }
  $("board").addEventListener("change", async (e) => {
    globalThis.SPACE = boards[Number(e.target.value)];
    clearBoard();  // nothing of the earlier board stays under the new selection
    Object.assign(state, NO_FILTER, { sort: null, sets: { ...NO_SET_FILTER } });
    await loadEditions();
  });
}

async function start() {
  for (const name of Object.keys(B.X_AXES)) $("x-axis").appendChild(el("option", { value: name }, name));
  setBoards();
  $("edition").addEventListener("change", (e) => {
    if (!$("edition").disabled) load(e.target.value);  // off while the list of a board loads
  });
  $("type").addEventListener("change", (e) => {
    state.type = e.target.value;
    refilter();
  });
  $("family").addEventListener("change", (e) => {
    state.family = e.target.value;
    refilter();
  });
  $("regime").addEventListener("change", (e) => {
    state.regime = e.target.value;
    refilter();
  });
  $("search").addEventListener("input", () => {
    state.query = $("search").value;
    refilter();
  });
  for (const [id, key, read] of [
    ["license", "license", (t) => t.value], ["params", "maxParams", (t) => Number(t.value)],
    ["since", "since", (t) => Number(t.value)], ["leaders", "leaders", (t) => t.checked],
  ]) {
    $(id).addEventListener("change", (e) => {
      state[key] = read(e.target);
      refilter();
    });
  }
  $("reset").addEventListener("click", () => {
    Object.assign(state, NO_FILTER);
    refilter();
  });
  $("sets-search").addEventListener("input", () => {
    state.sets.query = $("sets-search").value;
    drawDatasets();
  });
  for (const key of ["group", "license", "commercial", "size", "order"]) {
    $(`sets-${key}`).addEventListener("change", () => {
      state.sets[key] = $(`sets-${key}`).value;
      drawDatasets();
    });
  }
  $("sets-reset").addEventListener("click", () => {
    state.sets = { ...NO_SET_FILTER, order: state.sets.order };  // the order hides nothing
    drawDatasets();
  });
  $("every").addEventListener("change", (e) => {
    state.every = e.target.checked;
    drawLeaderboard();
  });
  for (const choice of document.querySelectorAll("[name=view]")) {
    choice.addEventListener("change", () => {
      state.view = choice.value;
      drawLeaderboard();
    });
  }
  $("dataset").addEventListener("change", drawDataset);
  const groupsBy = document.getElementById("groups-by");
  if (groupsBy) groupsBy.addEventListener("change", drawDataset);
  $("x-axis").addEventListener("change", drawPlot);
  if (part("tab")) {
    part("dataset").addEventListener("change", drawSamples);
    part("sample").addEventListener("change", drawSamples);
    const model = document.getElementById("samples-model");
    if (model) model.addEventListener("change", drawSamples);
  }
  $("y-axis").addEventListener("change", drawPlot);
  for (const tab of document.querySelectorAll("[role=tab]")) {
    tab.addEventListener("click", () => {
      for (const t of document.querySelectorAll("[role=tab]")) {
        const on = t === tab;
        t.setAttribute("aria-selected", String(on));
        $(t.getAttribute("aria-controls")).hidden = !on;
      }
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });  // the row of tabs scrolls on a phone
    });
  }
  // a phone that is turned, or another size of the window: the charts are drawn again
  let width = chartWidth();
  globalThis.addEventListener?.("resize", () => {
    if (width === chartWidth() || !state.board) return;
    width = chartWidth();
    drawPlot();
    drawDataset();
    drawSamples();
  });
  await loadEditions();
}

if (typeof module !== "undefined") module.exports = { state, start };
else start();
