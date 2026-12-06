// Data logic of the STR Leaderboard page: no DOM here, so it is tested with Node.
//
// The board is the dataset tysirai/STR-Leaderboard-results, written by
// `tysirai leaderboard build`: board.json and results.jsonl. The live board is its main
// branch; a snapshot is a tag such as 2026.1. The page only reads these files.

"use strict";

const RESULTS_REPO = "tysirai/STR-Leaderboard-results";
const HUB = "https://huggingface.co";
const LIVE = "live";
const GROUP_TITLES = {
  classic: "Classic", harder: "Harder", u14m: "Union14M", u14m_extra: "Union14M (not averaged)",
};
const SNAPSHOT = /^\d{4}\.\d+$/;
const TYPE_TITLES = {
  classical: "Classical", specialized: "Specialized", foundation: "Foundation", vlm: "VLM",
  llm: "LLM", generalist: "Generalist", hybrid: "Hybrid",
};
const ALL = "all";

/** The live board, then the snapshot tags, newest first; other tags are ignored. */
function editions(tags) {
  const key = (t) => t.split(".").map(Number);
  const snapshots = tags.filter((t) => SNAPSHOT.test(t));
  snapshots.sort((a, b) => {
    const [ya, na] = key(a);
    const [yb, nb] = key(b);
    return yb - ya || nb - na;
  });
  return [LIVE, ...snapshots];
}

function revision(edition) {
  return edition === LIVE ? "main" : edition;
}

/** A file of the results at one revision (a commit SHA, or a snapshot tag). */
function fileUrl(rev, name) {
  return `${HUB}/datasets/${RESULTS_REPO}/resolve/${encodeURIComponent(rev)}/${name}`;
}

/** The commit of an edition, so both files of a load come from the same commit. */
function revisionUrl(edition) {
  return `${HUB}/api/datasets/${RESULTS_REPO}/revision/${encodeURIComponent(revision(edition))}`;
}

function refsUrl() {
  return `${HUB}/api/datasets/${RESULTS_REPO}/refs`;
}

function parseJsonl(text) {
  const rows = text
    .split("\n")
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line));
  return rows.sort((a, b) => a.rank - b.rank);
}

function pct(value) {
  return value === null || value === undefined ? null : Math.round(10000 * value) / 100;
}

function scaled(value, unit) {
  return value === null || value === undefined ? null : Math.round((100 * value) / unit) / 100;
}

/** Groups of the rows: the known groups first (classic, harder, u14m), then the others. */
function groupOrder(rows) {
  const present = rows.length ? Object.keys(rows[0].groups) : [];
  const known = Object.keys(GROUP_TITLES).filter((g) => present.includes(g));
  return [...known, ...present.filter((g) => !(g in GROUP_TITLES)).sort()];
}

/** Datasets in protocol order: the averaged ones as board.json lists them, then the others. */
function datasetOrder(board, rows) {
  const present = rows.length ? Object.keys(rows[0].datasets) : [];
  const averaged = (board.averaged || []).filter((d) => present.includes(d));
  return [...averaged, ...present.filter((d) => !averaged.includes(d)).sort()];
}

function groupTitle(group) {
  return GROUP_TITLES[group] || group;
}

function modelCell(row) {
  return { text: row.model.split("/").pop(), href: `${HUB}/${row.model}` };
}

function paperCell(row) {
  if (row.arxiv) return { text: `arXiv:${row.arxiv}`, href: `https://arxiv.org/abs/${row.arxiv}` };
  const paper = row.paper || "";
  return { text: paper.startsWith("[CITATION NEEDED]") ? "" : paper };
}

/** The card of each dataset of the board, by name: board.json lists them from
 * board-results/2 builds that have dataset details; older editions give an empty map. */
function datasetCards(board) {
  return Object.fromEntries((board.datasets || []).map((d) => [d.name, d]));
}

/** The page of a dataset card on the Hub (the card is pinned, `org/name@v1`). */
function cardUrl(entry) {
  return `${HUB}/datasets/${entry.card.split("@")[0]}`;
}

/** Links from dataset names to their cards. */
function datasetLinks(board) {
  return Object.fromEntries((board.datasets || []).map((d) => [d.name, cardUrl(d)]));
}

const TERMS = { allowed: "allowed", forbidden: "not allowed", unstated: "not stated" };

/** A link to an http(s) source, shown by its host; any other value, or a URL that does not
 * parse, gives an empty cell (a card value must not stop the page). */
function linkCell(url) {
  if (!/^https?:\/\//.test(url || "")) return { text: "" };
  try {
    return { text: new URL(url).hostname, href: url };
  } catch {
    return { text: "" };
  }
}

/** The test sets of the protocol with the details of their cards. */
function datasetsTable(board) {
  const headers = [
    "Test set", "Title", "Group", "Split", "Samples", "Averaged", "Paper", "Year", "Source",
    "License", "Redistribution", "Commercial use",
  ];
  const cells = (board.datasets || []).map((d) => [
    { text: d.name, href: cardUrl(d) },
    { text: d.title },
    { text: groupTitle(d.group) },
    { text: d.split },
    { text: d.samples === null ? "" : String(d.samples), value: d.samples },
    { text: d.averaged ? "yes" : "no" },
    paperCell(d),
    { text: d.year ? String(d.year) : "", value: d.year },
    linkCell(d.source),
    { text: d.license },
    { text: TERMS[d.redistribution] || d.redistribution },
    { text: TERMS[d.commercial] || d.commercial },
  ]);
  return { headers, rows: cells };
}

function num(value) {
  return { text: value === null ? "" : value.toFixed(2), value };
}

function typeOf(row) {
  return row.type || "specialized";
}

/** Model types present in the rows, the known ones first. */
function types(rows) {
  const present = [...new Set(rows.map(typeOf))];
  const known = Object.keys(TYPE_TITLES).filter((t) => present.includes(t));
  return [...known, ...present.filter((t) => !(t in TYPE_TITLES)).sort()];
}

function typeTitle(type) {
  return TYPE_TITLES[type] || type;
}

/** The prediction families of a row (from its taxonomy record); none for older boards. */
function familiesOf(row) {
  return ((row.families || {}).prediction) || [];
}

/** The prediction families present on the board, sorted. */
function families(rows) {
  return [...new Set(rows.flatMap(familiesOf))].sort();
}

/** The rows of one model type and one prediction family (or all); ranks stay those of the
 * whole board. */
function filterRows(rows, type, family = ALL) {
  return rows.filter((r) => (type === ALL || typeOf(r) === type)
    && (family === ALL || familiesOf(r).includes(family)));
}

/** Header of the interval column, for example "95% CI"; null for boards without intervals
 * (board-results/1). */
function ciHeader(board, rows) {
  if (!rows.some((r) => Array.isArray(r.ci))) return null;
  const confidence = (board.statistics || {}).confidence;
  return confidence ? `${Math.round(100 * confidence)}% CI` : "CI";
}

function ciCell(row) {
  if (!Array.isArray(row.ci)) return { text: "" };
  const [low, high] = row.ci.map(pct);
  return { text: `${low.toFixed(2)} to ${high.toFixed(2)}`, value: low };
}

/** The leaderboard: headers and rows of cells ({text, href?, value?}); accuracies in percent.
 * Boards with statistics (board-results/2) add the rank group and the interval of the average. */
function table(board, rows, everyDataset) {
  const groups = groupOrder(rows);
  const datasets = everyDataset ? datasetOrder(board, rows) : [];
  const ci = ciHeader(board, rows);
  const typed = rows.some((r) => r.type !== undefined);
  const headers = [
    "Rank", ...(ci ? ["Group"] : []), "Model", ...(typed ? ["Type"] : []), "Average",
    ...(ci ? [ci] : []),
    ...groups.map(groupTitle), ...datasets,
    "1 - NED", "Parameters (M)", "GFLOPs", "Size (MB)", "Year", "Paper", "License",
  ];
  const cells = rows.map((r) => {
    const c = r.complexity || {};
    const group = r.rank_group ?? null;
    return [
      { text: String(r.rank), value: r.rank },
      ...(ci ? [{ text: group === null ? "" : String(group), value: group ?? undefined }] : []),
      modelCell(r),
      ...(typed ? [{ text: typeTitle(typeOf(r)) }] : []),
      num(pct(r.primary)),
      ...(ci ? [ciCell(r)] : []),
      ...groups.map((g) => num(pct(r.groups[g].word_accuracy))),
      ...datasets.map((d) => num(pct(r.datasets[d].word_accuracy))),
      num(pct(r.average.one_minus_ned)),
      num(scaled(c.parameters, 1e6)),
      num(scaled(c.flops, 1e9)),
      num(scaled(c.weights_bytes, 2 ** 20)),
      { text: r.year ? String(r.year) : "", value: r.year },
      paperCell(r),
      { text: (r.licenses || {}).weights || "" },
    ];
  });
  return { headers, rows: cells, links: datasetLinks(board) };
}

/** The models ranked on one dataset. */
function datasetTable(rows, dataset) {
  const ranked = [...rows].sort(
    (a, b) =>
      b.datasets[dataset].word_accuracy - a.datasets[dataset].word_accuracy ||
      a.model.localeCompare(b.model),
  );
  const headers = ["Rank", "Model", "Word accuracy", "1 - NED", "Samples", "Board rank"];
  const cells = ranked.map((r, i) => {
    const d = r.datasets[dataset];
    return [
      { text: String(i + 1), value: i + 1 },
      modelCell(r),
      num(pct(d.word_accuracy)),
      num(pct(d.one_minus_ned)),
      { text: String(d.n), value: d.n },
      { text: String(r.rank), value: r.rank },
    ];
  });
  return { headers, rows: cells };
}

const X_AXES = {
  "Parameters (M)": ["parameters", 1e6],
  GFLOPs: ["flops", 1e9],
  "Size (MB)": ["weights_bytes", 2 ** 20],
  Year: ["year", 1],
};

function yAxes(rows) {
  return ["Average", ...groupOrder(rows).map(groupTitle)];
}

/** One point per model with a known x value: {model, x, y} (accuracy in percent). */
function points(rows, x, y) {
  const [key, unit] = X_AXES[x];
  const byTitle = Object.fromEntries(groupOrder(rows).map((g) => [groupTitle(g), g]));
  const out = [];
  for (const r of rows) {
    const raw = key === "year" ? r.year : (r.complexity || {})[key];
    if (raw === null || raw === undefined) continue;
    const value = y === "Average" ? r.primary : r.groups[byTitle[y]].word_accuracy;
    out.push({ model: r.model.split("/").pop(), x: scaled(raw, unit), y: pct(value) });
  }
  return out;
}

function summary(board, rows, edition) {
  const where = edition === LIVE ? "live board" : `snapshot ${edition}`;
  const groups = ciHeader(board, rows)
    ? " Rows in one group do not differ significantly from the first row of the group (paired bootstrap)."
    : "";
  return (
    `${rows.length} models on ${board.protocol.ref}, ranked by the mean word accuracy ` +
    `over ${board.averaged.length} datasets (${where}).${groups}`
  );
}

/** Headers whose ascending order comes first when clicked: ranks, groups and text. */
const ASCENDING = ["Rank", "Group", "Board rank"];

const Board = {
  RESULTS_REPO, LIVE, ALL, GROUP_TITLES, X_AXES, ASCENDING, editions, revision, fileUrl,
  revisionUrl, refsUrl, parseJsonl, groupOrder, datasetOrder, ciHeader, types, typeTitle,
  families, filterRows, table, datasetTable, yAxes, points, summary, datasetCards, cardUrl, datasetLinks,
  datasetsTable,
};

if (typeof module !== "undefined") module.exports = Board;
else globalThis.Board = Board;
