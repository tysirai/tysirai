// A leaderboard page: fetches the published results and draws the tabs (config.js names them).
// Every value from the results is written as text (textContent), never as HTML.

"use strict";

const B = globalThis.Board || require("./board.js");  // require: the tests run it in Node
const state = {
  edition: B.LIVE, board: null, rows: [], type: B.ALL, family: B.ALL, regime: B.ALL, every: false, sort: null,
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
/** The rows of the selected model type, prediction family and training regime. */
const shown = () => B.filterRows(state.rows, state.type, state.family, state.regime);
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, text = "") {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text) node.textContent = text;
  return node;
}

function cellNode(cell, header) {
  const td = el("td");
  if (cell.value !== undefined && cell.value !== null) td.className = "num";
  if (cell.href) {
    const a = el("a", { href: cell.href, target: "_blank", rel: "noopener" }, cell.text);
    td.appendChild(a);
  } else {
    td.textContent = cell.text;
  }
  td.dataset.header = header;
  return td;
}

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
  const table = el("table");
  const head = el("tr");
  const active = sort && sort.container === container.id ? sort.header : null;
  for (const h of data.headers) {
    const th = el("th", { scope: "col" });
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
      drawTable(container, data);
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
  }
  table.appendChild(el("thead")).appendChild(head);
  const body = table.appendChild(el("tbody"));
  for (const r of rows) {
    const tr = body.appendChild(el("tr"));
    r.forEach((cell, i) => tr.appendChild(cellNode(cell, data.headers[i])));
  }
  container.replaceChildren(table);
}

function drawLeaderboard() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  $("caption").textContent = B.summary(state.board, shown(), state.edition);
  drawTable($("board-table"), B.table(state.board, shown(), state.every));
}

function drawDataset() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  const select = $("dataset");
  const names = B.datasetOrder(state.board, state.rows);
  const current = names.includes(select.value) ? select.value : names[0];
  select.replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  select.value = current;
  const card = B.datasetLinks(state.board)[current];
  const link = $("dataset-card");
  link.hidden = !card;
  if (card) link.setAttribute("href", card);
  drawTable($("dataset-table"), B.datasetTable(shown(), current));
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
  drawTable(document.getElementById("groups-table"), B.groupTable(shown(), dataset, current));
}

/** The error against the share of the samples answered (#965), on the pages of single-label
 * boards: not looked up with $. The legend gives the values at the share under the pointer. */
function drawCurves(dataset) {
  const body = document.getElementById("curves-body");
  if (!body) return;
  const curves = B.errorCurves(state.rows, shown(), dataset);
  body.hidden = !curves.length;
  if (!curves.length) return;
  const W = 980, H = 400, L = 60, R = 20, T = 20, Bm = 50;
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
  drawTable(part("read-by"), B.readByTable(samples, current));
  drawTable(part("hardest"), B.hardestTable(samples, current));
  const pick = part("sample");
  const ids = samples.datasets[current].hardest.map((h) => h.sample_id);
  const id = ids.includes(pick.value) ? pick.value : ids[0];
  pick.replaceChildren(...ids.map((i) => el("option", { value: i }, i)));
  pick.value = id;
  drawTable(part("sample-table"), B.sampleTable(samples, current, id, shown()));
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

function drawDatasets() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  const data = B.datasetsTable(state.board);
  if (!data.rows.length) {
    $("datasets-table").replaceChildren(el("p", {}, "This edition has no dataset details."));
    return;
  }
  drawTable($("datasets-table"), data);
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

/** A scatter plot in SVG, with a label per point. */
function drawPlot() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  const x = $("x-axis").value;
  const y = $("y-axis").value;
  const pts = B.points(shown(), x, y);
  const W = 980, H = 440, L = 60, R = 170, T = 20, Bm = 50;
  const { svg, add } = drawing(`${y} against ${x}`, W, H);
  if (!pts.length) {
    $("plot").replaceChildren(el("p", {}, "No model has this value."));
    return;
  }
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  const pad = (lo, hi) => (hi - lo || Math.abs(hi) || 1) * 0.08;
  const [x0, x1] = [Math.min(...xs) - pad(Math.min(...xs), Math.max(...xs)), Math.max(...xs) + pad(Math.min(...xs), Math.max(...xs))];
  const [y0, y1] = [Math.min(...ys) - pad(Math.min(...ys), Math.max(...ys)), Math.max(...ys) + pad(Math.min(...ys), Math.max(...ys))];
  const sx = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
  const sy = (v) => H - Bm - ((v - y0) / (y1 - y0)) * (H - T - Bm);
  for (let i = 0; i <= 5; i++) {
    const vx = x0 + ((x1 - x0) * i) / 5;
    const vy = y0 + ((y1 - y0) * i) / 5;
    add("line", { x1: sx(vx), x2: sx(vx), y1: T, y2: H - Bm, class: "grid" });
    add("line", { x1: L, x2: W - R, y1: sy(vy), y2: sy(vy), class: "grid" });
    add("text", { x: sx(vx), y: H - Bm + 18, class: "tick", "text-anchor": "middle" }, x === "Year" ? vx.toFixed(0) : vx.toFixed(1));
    add("text", { x: L - 8, y: sy(vy) + 4, class: "tick", "text-anchor": "end" }, vy.toFixed(1));
  }
  add("text", { x: (L + W - R) / 2, y: H - 10, class: "axis", "text-anchor": "middle" }, x);
  add("text", { x: 16, y: (T + H - Bm) / 2, class: "axis", "text-anchor": "middle", transform: `rotate(-90 16 ${(T + H - Bm) / 2})` }, `${y}${B.space().yUnit === undefined ? " (%)" : B.space().yUnit}`);
  for (const p of pts) {
    const dot = add("circle", { cx: sx(p.x), cy: sy(p.y), r: 6, class: "dot" });
    dot.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "title")).textContent = `${p.model}: ${p.y} (${x} ${p.x})`;
    add("text", { x: sx(p.x) + 9, y: sy(p.y) + 4, class: "label" }, p.model);
  }
  $("plot").replaceChildren(svg);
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

function drawAll() {
  if (!state.board) return;  // no board loaded: the controls change nothing
  setTypes();
  setFamilies();
  setRegimes();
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
  $("caption").textContent = "";
  for (const id of ["board-table", "dataset-table", "datasets-table", "plot", "dataset"]) $(id).replaceChildren();
  $("dataset-card").hidden = true;
  for (const id of ["groups-body", "curves-body"]) {
    const body = document.getElementById(id);
    if (body) body.hidden = true;
  }
  drawSamples();  // hides the views of the earlier board
}

async function load(edition, request = ++state.request, note = "") {
  $("status").textContent = "Loading...";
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
    drawAll();
    remember();
  } catch (error) {
    if (!latest(request)) return;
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
    Object.assign(state, { type: B.ALL, family: B.ALL, regime: B.ALL, sort: null });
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
    drawAll();
  });
  $("family").addEventListener("change", (e) => {
    state.family = e.target.value;
    drawAll();
  });
  $("regime").addEventListener("change", (e) => {
    state.regime = e.target.value;
    drawAll();
  });
  $("every").addEventListener("change", (e) => {
    state.every = e.target.checked;
    drawLeaderboard();
  });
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
    });
  }
  await loadEditions();
}

if (typeof module !== "undefined") module.exports = { state, start };
else start();
