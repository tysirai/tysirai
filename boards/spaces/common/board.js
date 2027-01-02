// Data logic of the leaderboard pages: no DOM here, so it is tested with Node.
//
// The board of a Space is a results dataset (its config.js names it), written by
// `tysirai leaderboard build`: board.json and results.jsonl. The live board is its main
// branch; a snapshot is a tag such as 2026.1. The page only reads these files.
//
// What differs between boards (the results dataset, the metrics shown and their titles, the
// group titles) comes from globalThis.SPACE, set by the config.js of the Space.

"use strict";

/** The settings of the Space (config.js), read when used. */
function space() {
  if (!globalThis.SPACE) throw new Error("config.js of the Space is not loaded");
  return globalThis.SPACE;
}
const HUB = "https://huggingface.co";
const LIVE = "live";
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
  return `${HUB}/datasets/${space().resultsRepo}/resolve/${encodeURIComponent(rev)}/${name}`;
}

/** The commit of an edition, so both files of a load come from the same commit. */
function revisionUrl(edition) {
  return `${HUB}/api/datasets/${space().resultsRepo}/revision/${encodeURIComponent(revision(edition))}`;
}

function refsUrl() {
  return `${HUB}/api/datasets/${space().resultsRepo}/refs`;
}

function parseJsonl(text) {
  const rows = text
    .split("\n")
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line));
  // a row that is not ranked (`ranked` of the build) is shown after the ranked rows
  const order = (r) => (r.rank === null || r.rank === undefined ? Infinity : r.rank);
  return rows.sort((a, b) => (order(a) === order(b) ? 0 : order(a) < order(b) ? -1 : 1));
}

/** The rank of a row, or "unranked": too few samples answered, or trained on test images. */
function rankCell(r) {
  return r.rank === null || r.rank === undefined
    ? { text: "unranked", value: undefined }
    : { text: String(r.rank), value: r.rank };
}

function pct(value) {
  return value === null || value === undefined ? null : Math.round(10000 * value) / 100;
}

/** A value as shown: in percent (fractions such as accuracies, the default of a Space), or as
 * it is (an error in years, `percent: false` in the Space settings or on a column). */
function asShown(value, percent = space().percent !== false) {
  if (value === null || value === undefined) return null;
  return percent ? pct(value) : Math.round(100 * value) / 100;
}

/** Whether a column of the settings is in percent (its own `percent`, else the Space's). */
function percentOf(column) {
  return column.percent === undefined ? space().percent !== false : column.percent;
}

function scaled(value, unit) {
  return value === null || value === undefined ? null : Math.round((100 * value) / unit) / 100;
}

/** Groups of the rows shown as columns: the known groups first (in the order of the Space
 * settings), then the others; none when the Space hides the groups. */
function groupOrder(rows) {
  const titles = space().groupTitles || {};
  if (space().showGroups === false) return [];
  const present = rows.length ? Object.keys(rows[0].groups) : [];
  const known = Object.keys(titles).filter((g) => present.includes(g));
  return [...known, ...present.filter((g) => !(g in titles)).sort()];
}

/** Datasets in protocol order: the averaged ones as board.json lists them, then the others. */
function datasetOrder(board, rows) {
  const present = rows.length ? Object.keys(rows[0].datasets) : [];
  const averaged = (board.averaged || []).filter((d) => present.includes(d));
  return [...averaged, ...present.filter((d) => !averaged.includes(d)).sort()];
}

function groupTitle(group) {
  return (space().groupTitles || {})[group] || group;
}

/** The median probability that the counted answers of a VLM hold, per dataset (`answer_mass`);
 * null: the run did not record it. */
function masses(row) {
  return Object.values(row.answer_mass || {}).map((m) => (m ? m.median : null));
}

function lowMass(row) {
  return masses(row).some((m) => m !== null && m < 0.5);
}

function massCell(row) {
  const known = masses(row).filter((m) => m !== null);
  if (!known.length) return { text: row.answer_mass ? "not recorded" : "" };
  const low = Math.min(...known);  // of several datasets, the lowest
  return { text: low < 0.001 ? "< 0.1" : (100 * low).toFixed(1), value: low };
}

function modelCell(row) {
  const mark = (row.test_overlap ? " \u2020" : "")  // dagger: may be trained on test images
    + (lowMass(row) ? " \u2021" : "");  // double dagger: seldom starts with a counted answer
  const name = row.model.split("/").pop() + mark;
  // a model of another library has no version and no card of ours: its link is its commit
  return row.outside ? { text: name, href: `${HUB}/${row.model}/tree/${row.version}` }
    : { text: name, href: `${HUB}/${row.model}` };
}

/** What the encoder of a row sees of an image (`input`, read from its graph). */
function inputCell(row) {
  if (!row.input) return { text: "" };
  return { text: `${row.input.pixels} px, ${row.input.view}`, value: row.input.pixels };
}

/** The training datasets of a row (`training` of board rows built since #318), and that TysirAI
 * trained it with one seed only (`seeds`): its interval does not hold the noise of the training. */
function trainingCell(row) {
  if (row.outside) return { text: "model of another library, training data unknown" };
  if (row.training === null) return { text: "undisclosed" };
  const names = (row.training || []).map((n) => n.split("/").pop()).join(", ");
  return { text: names + (row.test_overlap ? " (may include test images)" : "")
    + ((row.seeds || []).length === 1 ? "; one seed" : "") };
}

/** The values of one field of `made_with`; null: a run that does not record it. */
function madeValues(values) {
  return (values || []).map((v) => v ?? "not recorded").join(" and ");
}

/** What the runs of a row were made with; the link is the commit, when there is one. */
function madeWithCell(row) {
  const m = row.made_with;
  if (!m) return { text: "" };
  const commits = m.commit.filter(Boolean);
  const text = [
    `TysirAI ${madeValues(m.tysirai)}${commits.length ? ` (${commits.map((c) => c.slice(0, 7)).join(", ")})` : ""}`,
    `PyTorch ${madeValues(m.torch)}`, `device ${madeValues(m.device)}`,
    `precision ${madeValues(m.precision)}`,
  ].join("; ");
  return commits.length === 1
    ? { text, href: `https://github.com/tysirai/tysirai/commit/${commits[0]}` } : { text };
}

const MADE_TITLES = {
  tysirai: "TysirAI versions", torch: "PyTorch versions", device: "devices", precision: "precisions",
};

/** A note when the rows of the board were not all made with the same versions and settings. */
function madeWithNote(board) {
  const mixed = Object.entries(board.made_with || {});
  if (!mixed.length) return "";
  return ` The rows were made with different ${mixed
    .map(([k, v]) => `${MADE_TITLES[k] || k} (${madeValues(v)})`).join(", ")}.`;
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

/** The page of a dataset card (the card is pinned, `org/name@v1`): on the Hub, or where the
 * Space settings say (`cardUrl`, with `{name}` for the name without the organization). */
function cardUrl(entry) {
  const card = entry.card.split("@")[0];
  const where = space().cardUrl;
  return where ? where.replace("{name}", card.split("/").pop()) : `${HUB}/datasets/${card}`;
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

/** The test sets of the protocol, each with its cells by header. */
function testSets(board) {
  const { headers, rows } = datasetsTable(board);
  return rows.map((cells) => Object.fromEntries(headers.map((h, i) => [h, cells[i]])));
}

/** The sizes of a test set that the filter offers: each from its first number to the next one. */
const SET_SIZES = [
  [0, "Below 1,000"], [1000, "1,000 to 9,999"], [10000, "10,000 to 99,999"], [100000, "100,000 or more"],
];

/** The size of a test set as the filter names it; "" when its number of samples is not known. */
function sizeOf(set) {
  const n = set.Samples.value;
  if (!Number.isFinite(n)) return "";
  return String(SET_SIZES.map(([from]) => from).filter((from) => n >= from).pop());
}

/** What each filter of the test sets compares; "" when a card does not say. */
const SET_FILTERS = {
  group: (s) => s.Group.text || "",
  license: (s) => s.License.text || "",
  commercial: (s) => s["Commercial use"].text || "",
  size: sizeOf,
};

const byName = (a, b) => a["Test set"].text.localeCompare(b["Test set"].text, "en", { sensitivity: "base" });

/** An order by a number, what has none last. */
const byNumber = (header, sign) => (a, b) => {
  const [x, y] = [a, b].map((s) => (Number.isFinite(s[header].value) ? sign * s[header].value : Infinity));
  return x === y ? byName(a, b) : x - y;
};

const SET_ORDERS = {
  most: byNumber("Samples", -1), fewest: byNumber("Samples", 1), newest: byNumber("Year", -1), name: byName,
};

/** The test sets (of `testSets`) that pass: every word of `query` is in the name, the title or the
 * paper, and the `group`, `license`, `commercial` use and `size` are those chosen. `order` is one of
 * SET_ORDERS, or that of the board. */
function filterSets(sets, filter) {
  const words = (filter.query || "").toLowerCase().split(/\s+/).filter(Boolean);
  const text = (s) => [s["Test set"], s.Title, s.Paper].map((c) => c.text || "").join(" ").toLowerCase();
  const left = sets.filter((s) => words.every((w) => text(s).includes(w))
    && Object.entries(SET_FILTERS).every(([key, of]) => !filter[key] || of(s) === filter[key]));
  return SET_ORDERS[filter.order] ? left.sort(SET_ORDERS[filter.order]) : left;
}

/** The values that each filter of the test sets offers, with how many test sets have them; none
 * when all have the same. */
function setChoices(sets) {
  return Object.fromEntries(Object.entries(SET_FILTERS).map(([key, of]) => {
    const found = sets.map(of);
    const values = [...new Set(found)].filter(Boolean);
    if (new Set(found).size < 2) return [key, []];
    if (key === "size") values.sort((a, b) => a - b);
    else if (key !== "group") values.sort();  // the groups stay in the order of the board
    const title = (v) => (key === "size" ? SET_SIZES.find(([from]) => String(from) === v)[1] : v);
    return [key, values.map((v) => [v, `${title(v)} (${found.filter((f) => f === v).length})`])];
  }));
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

/** What a row was trained on, as the board specification says (`regimes`). */
function regimeOf(row) {
  return row.regime || "unknown";
}

/** The training regimes present on the board, sorted, unknown last; none for boards whose
 * specification names no regime. */
function regimes(rows) {
  if (!rows.some((r) => r.regime)) return [];
  const present = [...new Set(rows.map(regimeOf))];
  return [...present.filter((g) => g !== "unknown").sort(),
    ...present.filter((g) => g === "unknown")];
}

const nameOf = (row) => row.model.split("/").pop();
const licenseOf = (row) => (row.licenses || {}).weights;
const paramsOf = (row) => (row.complexity || {}).parameters;

/** The rows of one model type, one prediction family and one training regime (or all); ranks
 * stay those of the whole board. `more` narrows them further: a part of the name (`query`), a
 * `license`, at most `maxParams` parameters, a year `since`, only the first group (`leaders`). A
 * row without the value asked for is not shown. */
function filterRows(rows, type, family = ALL, regime = ALL, more = {}) {
  const { license, maxParams, since, leaders } = more;
  const query = (more.query || "").trim().toLowerCase();
  return rows.filter((r) => (type === ALL || typeOf(r) === type)
    && (family === ALL || familiesOf(r).includes(family))
    && (regime === ALL || regimeOf(r) === regime)
    && (!query || nameOf(r).toLowerCase().includes(query))
    && (!license || licenseOf(r) === license)
    && (!maxParams || (Number.isFinite(paramsOf(r)) && paramsOf(r) <= maxParams))
    && (!since || r.year >= since)
    && (!leaders || r.rank_group === 1));
}

/** Limits of the size filter, in parameters. */
const SIZES = [1e7, 1e8, 1e9, 1e10];

/** What the advanced filters can offer on these rows: the licenses, the size limits that at least
 * one model passes and that leave a model out, and the years after the first one. */
function choices(rows) {
  const sizes = rows.map(paramsOf).filter((v) => v !== null && v !== undefined);
  const years = [...new Set(rows.map((r) => r.year).filter(Boolean))].sort((a, b) => a - b);
  return {
    licenses: [...new Set(rows.map(licenseOf).filter(Boolean))].sort(),
    sizes: SIZES.filter((s) => sizes.some((v) => v <= s) && sizes.some((v) => v > s)),
    years: years.slice(1),
  };
}

/** The numbers at the top of a page: the models, the test sets and the best score, as
 * {title, value, note}. */
function headline(board, rows) {
  const first = rows.find((r) => r.rank === 1);
  const best = first ? [{
    title: `Best ${space().primaryTitle}`, value: asShown(first.primary).toFixed(2), note: nameOf(first),
  }] : [];
  return [
    { title: "Models", value: String(rows.length), note: "" },
    { title: "Test sets", value: String((board.protocols || datasetOrder(board, rows)).length), note: "" },
    ...best,
  ];
}

/** Header of the interval column, for example "95% CI"; null for boards without intervals
 * (board-results/1). */
function ciHeader(board, rows) {
  if (!rows.some((r) => r.ci !== undefined)) return null;
  const confidence = (board.statistics || {}).confidence;
  return confidence ? `${Math.round(100 * confidence)}% CI` : "CI";
}

function ciCell(row) {
  // null: every resample gives the same value, so the bootstrap has no interval
  if (row.ci === null) return { text: row.primary === 1 ? "no error seen" : "no interval" };
  if (!Array.isArray(row.ci)) return { text: "" };
  const [low, high] = row.ci.map((v) => asShown(v));
  return { text: `${low.toFixed(2)} to ${high.toFixed(2)}`, value: low };
}

/** A scale for bars, from 0 to 1: full at the best of `values`, so a column whose best value is
 * 55% still shows the differences. The bar starts at zero; where lower is better (an error in
 * years), its length is the best value divided by the value, so longer is better too. Nothing can
 * be divided by a best error of zero: then the bar is the distance to the worst value. */
function barScale(values, lower = space().lowerIsBetter) {
  const known = values.filter((v) => v !== null && v !== undefined);
  const best = lower ? Math.min(...known) : Math.max(...known);
  if (lower && best === 0) {
    const worst = Math.max(...known);
    return (v) => (worst ? 1 - v / worst : 1);
  }
  return (v) => Math.min(1, Math.max(0, (lower ? best / v : v / best) || 0));
}
const valueBar = (at) => ({ low: at, high: at, at });

/** The bar of a score: where the score (`at`) and the ends of its interval are on the scale of
 * the whole board (`all`). */
function barOf(row, all) {
  if (row.primary === null || row.primary === undefined) return undefined;
  const ends = (r) => (Array.isArray(r.ci) ? [...r.ci, r.primary] : [r.primary]);
  const part = barScale(all.flatMap(ends));
  const [least, most] = Array.isArray(row.ci) ? row.ci : [row.primary, row.primary];
  const [low, high] = space().lowerIsBetter ? [part(most), part(least)] : [part(least), part(most)];
  return { low, high, at: part(row.primary) };
}

/** The leaderboard: headers and rows of cells ({text, href?, value?}); fractions in percent.
 * Boards with statistics (board-results/2) add the rank group and the interval of the average.
 * `score` names the column that ranks the board, `ties` the one of the groups (null: none). */
function table(board, rows, everyDataset, all = rows) {
  const groups = groupOrder(rows);
  const datasets = everyDataset ? datasetOrder(board, rows) : [];
  const ci = ciHeader(board, rows);
  const typed = rows.some((r) => r.type !== undefined);
  const trained = rows.some((r) => r.training !== undefined);
  const made = rows.some((r) => r.made_with !== undefined);
  const asked = rows.some((r) => r.answer_mass !== undefined);
  const { metric, primaryTitle, averageColumns, showInput } = space();
  const sized = showInput && rows.some((r) => r.input);
  const headers = [
    "Rank", ...(ci ? ["Group"] : []), "Model", primaryTitle, ...(ci ? [ci] : []),
    ...(typed ? ["Type"] : []), ...(sized ? ["Input"] : []),
    ...groups.map(groupTitle), ...datasets,
    ...averageColumns.map((c) => c.title), "Parameters (M)", "GFLOPs", "Size (MB)", "Year",
    "Paper", "License", ...(trained ? ["Training data"] : []),
    ...(asked ? ["Counted answers (%)"] : []), ...(made ? ["Made with"] : []),
  ];
  const cells = rows.map((r) => {
    const c = r.complexity || {};
    const group = r.rank_group ?? null;
    return [
      rankCell(r),
      ...(ci ? [{ text: group === null ? "" : String(group), value: group ?? undefined }] : []),
      modelCell(r),
      { ...num(asShown(r.primary)), bar: barOf(r, all) },
      ...(ci ? [ciCell(r)] : []),
      ...(typed ? [{ text: typeTitle(typeOf(r)), type: typeOf(r) }] : []),
      ...(sized ? [inputCell(r)] : []),
      ...groups.map((g) => num(asShown((r.groups[g] || {})[metric]))),
      ...datasets.map((d) => num(asShown(r.datasets[d][metric]))),
      ...averageColumns.map((c) => num(asShown(r.average[c.key], percentOf(c)))),
      num(scaled(c.parameters, 1e6)),
      num(scaled(c.flops, 1e9)),
      num(scaled(c.weights_bytes, 2 ** 20)),
      { text: r.year ? String(r.year) : "", value: r.year },
      paperCell(r),
      { text: (r.licenses || {}).weights || "" },
      ...(trained ? [trainingCell(r)] : []),
      ...(asked ? [massCell(r)] : []),
      ...(made ? [madeWithCell(r)] : []),
    ];
  });
  return {
    headers, rows: cells, links: datasetLinks(board), score: primaryTitle, ties: ci ? "Group" : null,
  };
}

/** How far a row is from the first one of the board `all`, as text; "" for the first row and for a
 * row without a rank. The rows of the first group do not differ significantly from the first. */
function gapOf(row, all) {
  const first = all.find((r) => r.rank === 1);
  if (!first || row.rank === null || row.rank === undefined || row.rank === 1) return "";
  const gap = asShown(Math.abs(first.primary - row.primary));
  return `${gap.toFixed(2)} behind the first${row.rank_group === 1 ? ", not significant" : ""}`;
}

/** The columns that a card shows at its top, and those in the part that opens. */
const CARD_TOP = ["Rank", "Model", "Type"];
const CARD_MORE = ["Input", "Paper", "License", "Training data", "Counted answers (%)", "Made with"];

/** A card per row, with the values of its table row: the name, the rank, the score with its bar and
 * interval, how far it is from the first row of the board `all`, then the other values (`facts`)
 * and the details (`more`) as [title, cell]; an empty value is left out. */
function modelCards(board, all, rows, everyDataset) {
  const { headers, rows: cells, score } = table(board, rows, everyDataset, all);
  const ci = ciHeader(board, rows);
  return cells.map((own, i) => {
    const row = rows[i];
    const cell = (title) => own[headers.indexOf(title)];
    const named = headers.map((title, k) => [title, own[k]]).filter(([title, c]) => c.text
      && ![...CARD_TOP, score, ci].includes(title));
    return {
      name: cell("Model"), rank: cell("Rank"), score: cell(score), scoreTitle: score,
      interval: ci ? cell(ci).text : "", intervalTitle: ci, type: typeOf(row),
      typeTitle: typeTitle(typeOf(row)), leads: row.rank_group === 1, gap: gapOf(row, all),
      facts: named.filter(([title]) => !CARD_MORE.includes(title)),
      more: named.filter(([title]) => CARD_MORE.includes(title)),
    };
  });
}

/** The models ranked on one dataset (lowest first for an error, `lowerIsBetter`). */
function datasetTable(rows, dataset, all = rows, total = undefined) {
  const { metric, datasetColumns, samplesTitle } = space();
  const sign = space().lowerIsBetter ? -1 : 1;
  const missing = (v) => v === null || v === undefined;
  const ranked = [...rows].sort((a, b) => {
    const off = (a.rank === null) - (b.rank === null); // unranked rows after the ranked ones
    if (off) return off;
    const x = a.datasets[dataset][metric];
    const y = b.datasets[dataset][metric];
    if (missing(x) || missing(y)) return missing(x) - missing(y) || a.model.localeCompare(b.model);
    return sign * (y - x) || a.model.localeCompare(b.model);
  });
  const headers = ["Rank", "Model", ...datasetColumns.map((c) => c.title), samplesTitle, "Board rank"];
  // the column of the ranking value has a bar, on the scale of all rows
  const main = datasetColumns.find((c) => c.key === metric);
  const part = barScale(all.map((r) => (r.datasets[dataset] || {})[metric]));
  const valueCell = (column, d) => {
    const cell = num(asShown(d[column.key], percentOf(column)));
    return column === main && Number.isFinite(cell.value) ? { ...cell, bar: valueBar(part(d[metric])) } : cell;
  };
  const cells = ranked.map((r, i) => {
    const d = r.datasets[dataset];
    return [
      { text: String(i + 1), value: i + 1 },
      modelCell(r),
      ...datasetColumns.map((c) => valueCell(c, d)),
      { text: String(d.n), value: d.n },
      rankCell(r),
    ];
  });
  // as a rule every row has all the samples of the test set (`total`): then it is no column. A row
  // with fewer (an image without a prediction is not scored) keeps it
  const same = ranked.every((r) => r.datasets[dataset].n === total);
  return { headers, rows: cells, score: main && main.title, hide: same ? samplesTitle : undefined };
}

/** The grouping of the age groups of the protocol (`mae_by_group`); a layer of
 * `mae_by_layer` is named `layer:<name>`, so a layer named `age` is another grouping. */
const AGE_GROUPS = "age-groups";

/** The groupings of a dataset that its rows report: the age groups, then each layer of
 * `mae_by_layer` (gender, race, ...) that has a value. */
function groupings(rows, dataset) {
  let age = false;
  const layers = new Set();
  for (const r of rows) {
    const d = r.datasets[dataset] || {};
    if (d.mae_by_group && Object.keys(d.mae_by_group).length) age = true;
    for (const [layer, values] of Object.entries(d.mae_by_layer || {})) {
      if (Object.keys(values).length) layers.add(`layer:${layer}`);
    }
  }
  return [...(age ? [AGE_GROUPS] : []), ...[...layers].sort()];
}

/** The MAE of each row on each group of a grouping of a dataset; a cell is the MAE and, in
 * brackets, the images scored in the group. */
function groupTable(rows, dataset, grouping) {
  const of = (r) => {
    const d = r.datasets[dataset] || {};
    const groups = grouping === AGE_GROUPS
      ? d.mae_by_group : (d.mae_by_layer || {})[grouping.slice("layer:".length)];
    return groups && Object.keys(groups).length ? groups : null;
  };
  const shownRows = rows.filter(of);
  const names = [];
  for (const r of shownRows) for (const g of Object.keys(of(r))) if (!names.includes(g)) names.push(g);
  const cells = shownRows.map((r) => [
    modelCell(r),
    ...names.map((g) => {
      const v = of(r)[g];
      if (!v || v.mae === null || v.mae === undefined) return { text: v ? `(${v.n})` : "" };
      return { text: `${v.mae.toFixed(2)} (${v.n})`, value: v.mae };
    }),
  ]);
  // a layer whose values are codes (UTKFace race 0 to 4) is shown with the names of the card
  const layer = grouping === AGE_GROUPS ? null : grouping.slice("layer:".length);
  const shown = (space().layerValueNames || {})[layer] || {};
  return { headers: ["Model", ...names.map((g) => shown[g] || g)], rows: cells };
}

/** The table with each value shaded against the largest one: where the errors are. */
function shaded(data) {
  const most = Math.max(...data.rows.flatMap((r) => r.map((c) => (Number.isFinite(c.value) ? c.value : 0))));
  const shade = (c) => (Number.isFinite(c.value) && most > 0 ? { ...c, heat: c.value / most } : c);
  return { ...data, rows: data.rows.map((r) => r.map(shade)) };
}

/** The title of the y axis: the unit of the board, once. */
function axisTitle(name) {
  const unit = space().yUnit === undefined ? " (%)" : space().yUnit;
  return name.endsWith(unit) ? name : `${name}${unit}`;
}

/** The colors of the error curves (style.css): more could not be told apart. */
const CURVE_COLORS = 8;

/** The error of the models on the 5%, 10%, ... 100% of a test set that they are surest of
 * (`error_at_coverage`, #965), in percent, for the `rows` that have it. `slot` is the color: 1 to
 * 8 for the first rows of `all`, the whole board, so a filter changes no color; 0 for the rest. */
function errorCurves(all, rows, dataset) {
  const errors = (r) => (r.datasets[dataset] || {}).error_at_coverage || [];
  const colored = all.filter((r) => errors(r).length).slice(0, CURVE_COLORS);
  return rows.filter((r) => errors(r).length).map((r) => ({
    model: modelCell(r).text,
    cell: modelCell(r),
    slot: colored.indexOf(r) + 1,
    points: errors(r).map((e, i, own) => ({ x: Math.round((100 * (i + 1)) / own.length), y: pct(e) })),
  }));
}

/** Every second value of the curves (10%, 20%, ...), a row per model. */
function curveTable(curves) {
  const kept = (c) => c.points.filter((_, i) => i % 2 === 1);
  return {
    headers: ["Model", ...(curves.length ? kept(curves[0]).map((p) => `${p.x}%`) : [])],
    rows: curves.map((c) => [c.cell, ...kept(c).map((p) => num(p.y))]),
  };
}

/** The step of an axis from 0 to `max` percent with at most five steps. */
function tickStep(max) {
  return [1, 2, 5, 10].find((s) => max / s <= 5) || 20;
}

/** The step of an axis of counts from 0 to `max`: 1, 2 or 5 times a power of ten, about five. */
function countStep(max) {
  const rough = Math.max(1, max / 6);
  const ten = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 5, 10].find((m) => m * ten >= rough) * ten;
}

/** Round values from `low` to `high`, about five; no fractions between whole numbers. */
function roundTicks(low, high, whole) {
  const rough = (high - low) / 5;
  const ten = 10 ** Math.floor(Math.log10(rough));
  const step = Math.max([1, 2, 5, 10].find((m) => m * ten >= rough) * ten, whole ? 1 : 0);
  const first = Math.ceil(low / step);
  const count = Math.floor(high / step) - first + 1;
  return Array.from({ length: Math.max(0, count) }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}

/** An axis over the values, with some space at its ends: `lo` and `hi`, the ticks, and `at`, the
 * place of a value (0 to 1). `log`: each step multiplies, for sizes from 2 to 33,000 million; an
 * axis with a zero stays linear. */
function axis(values, log = false) {
  const logs = log && Math.min(...values) > 0;
  const on = logs ? Math.log10 : (v) => v;
  const back = logs ? (v) => 10 ** v : (v) => v;
  const [low, high] = [on(Math.min(...values)), on(Math.max(...values))];
  const pad = (high - low || Math.abs(high) || 1) * 0.08;
  const start = !logs && low >= 0 ? Math.max(0, low - pad) : low - pad;
  const end = high + pad;
  const [lo, hi] = [back(start), back(end)];
  let ticks = [];
  if (logs) {
    const steps = end - start < 2.5 ? [1, 2, 5] : [1];
    for (let k = Math.floor(start); k <= Math.ceil(end); k++) {
      ticks.push(...steps.map((m) => Number((m * 10 ** k).toPrecision(12))));
    }
    ticks = ticks.filter((v) => v >= lo && v <= hi);
  }
  if (ticks.length < 2) ticks = roundTicks(lo, hi, values.every(Number.isInteger));
  return { lo, hi, ticks, logs, at: (v) => (on(v) - start) / (end - start) };
}

/** A tick as text: 10,000 and not 10000; a year has no comma (`plain`). */
function tickText(value, plain = false) {
  return plain ? String(value) : value.toLocaleString("en-US", { maximumFractionDigits: 6 });
}

/** The side of each point (`x`, `y`, the `width` of its name) where the name covers no other
 * name or point and stays in the box; null where there is none. The first points choose first. */
function labelSides(points, box) {
  const taken = points.map((p) => ({ x0: p.x - 6, x1: p.x + 6, y0: p.y - 6, y1: p.y + 6 }));
  const sides = {
    right: (p) => [p.x + 10, p.y], left: (p) => [p.x - 10 - p.width, p.y],
    above: (p) => [p.x - p.width / 2, p.y - 14], below: (p) => [p.x - p.width / 2, p.y + 14],
  };
  return points.map((p) => {
    for (const [side, place] of Object.entries(sides)) {
      const [x, y] = place(p);
      const own = { x0: x, x1: x + p.width, y0: y - 6, y1: y + 6 };
      const free = own.x0 >= box.left && own.x1 <= box.right && own.y0 >= box.top
        && own.y1 <= box.bottom && taken.every(
        (t) => own.x1 <= t.x0 || own.x0 >= t.x1 || own.y1 <= t.y0 || own.y0 >= t.y1);
      if (free) {
        taken.push(own);
        return side;
      }
    }
    return null;
  });
}

/** What the plot can show on its x axis: the field, its unit, and whether the scale is a log. */
const X_AXES = {
  "Parameters (M)": ["parameters", 1e6, true],
  GFLOPs: ["flops", 1e9, true],
  "Size (MB)": ["weights_bytes", 2 ** 20, true],
  Year: ["year", 1, false],
};

function yAxes(rows) {
  return [space().primaryTitle, ...groupOrder(rows).map(groupTitle)];
}

/** One point per model with a known x value: {model, x, y} (y as the board shows it). */
function points(rows, x, y) {
  const [key, unit] = X_AXES[x];
  const byTitle = Object.fromEntries(groupOrder(rows).map((g) => [groupTitle(g), g]));
  const out = [];
  for (const r of rows) {
    const raw = key === "year" ? r.year : (r.complexity || {})[key];
    if (raw === null || raw === undefined) continue;
    const value = y === space().primaryTitle ? r.primary : (r.groups[byTitle[y]] || {})[space().metric];
    if (value === null || value === undefined) continue;  // no value: no point (not 0)
    out.push({ model: r.model.split("/").pop(), x: scaled(raw, unit), y: asShown(value) });
  }
  return out;
}

/** The protocols of a board: one (`protocol`), or several (`protocols`). */
function protocolRefs(board) {
  return board.protocols ? board.protocols.map((p) => p.ref) : [board.protocol.ref];
}

/** What the leaderboard shows, in one sentence. */
function lead(board, rows, edition) {
  const where = edition === LIVE ? "live board" : `snapshot ${edition}`;
  return `${rows.length} models on ${protocolRefs(board).join(", ")}, ranked by ` +
    `${space().ranking.replace("{n}", String(board.averaged.length))} (${where}).`;
}

/** How to read the groups and the bars, and with what the rows were made. */
function reading(board, rows) {
  const groups = ciHeader(board, rows)
    ? "Rows in one group do not differ significantly from the first row of the group (paired bootstrap): "
      + "a line separates the groups, and the first one is in blue. "
      + "A full bar is the best score of the board, and its light end is the interval."
      + (space().lowerIsBetter ? " A lower value gives a longer bar." : "")
    : "";
  return `${groups}${madeWithNote(board)}`.trim();
}

const summary = (board, rows, edition) =>
  [lead(board, rows, edition), reading(board, rows)].filter(Boolean).join(" ");

// Per-sample views (samples.json; #423): written by scripts/sample_views.py for a text board, by
// the board build for a VQA or single-label board. No label and no image, only counts and the
// published predictions; `types` and `titles` of samples.json replace the text defaults.
const ERROR_TYPES = [
  ["empty", "Empty"], ["one_character", "One character"], ["shorter", "Shorter"],
  ["longer", "Longer"], ["other", "Other"],
];
const keyOf = (row) => `${row.model}@${row.version}`;
const titleOf = (samples, name, text) => (samples.titles || {})[name] || text;

/** How many samples of a dataset each number of ranked models reads right. */
function readByTable(samples, dataset) {
  const d = samples.datasets[dataset];
  const m = samples.models.length;
  const headers = [titleOf(samples, "right", "Read right by"), "Samples", "Share"];
  const part = barScale(d.right, false);  // the largest share has a full bar
  const rows = d.right.map((count, k) => [
    { text: `${k} of ${m}`, value: k },
    { text: String(count), value: count },
    { ...num(asShown(count / d.n, true)), bar: valueBar(part(count)) },
  ]).reverse();
  return { headers, rows };
}

/** The samples of a dataset by the number of models that are right on them, for the chart:
 * {models, bars: [{right, count, share}], facts: [{title, value, note}]}. */
function distribution(samples, dataset) {
  const { n, right } = samples.datasets[dataset];
  const models = samples.models.length;
  const bars = right.map((count, k) => ({ right: k, count, share: asShown(count / n, true) }));
  const size = (count) => `${count} ${count === 1 ? "sample" : "samples"}`;
  const fact = (title, bar) => ({ title, value: `${bar.share.toFixed(2)}%`, note: size(bar.count) });
  let seen = 0;
  const middle = bars.find((b) => (seen += b.count) >= n / 2);
  return { models, bars, facts: [
    fact("All models right", bars[models]), fact("No model right", bars[0]),
    { title: "Typical sample", value: `${middle.right} of ${models}`, note: "models right (median)" },
  ] };
}

/** The samples of a dataset that the fewest models read right, with the most common reading. */
function hardestTable(samples, dataset) {
  const headers = [
    "Sample", titleOf(samples, "right", "Read right by"),
    titleOf(samples, "answer", "Most common reading"), "Models",
  ];
  const rows = samples.datasets[dataset].hardest.map((h) => {
    const counts = new Map();  // a Map: a reading such as "__proto__" is a plain key
    for (const text of Object.values(h.predictions)) counts.set(text, (counts.get(text) || 0) + 1);
    const [text, n] = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0];
    return [
      { text: h.sample_id },
      { text: String(h.right), value: h.right },
      { text: text === "" ? "(nothing)" : text },
      { text: String(n), value: n },
    ];
  });
  return { headers, rows };
}

/** The reading of each shown model for one of the hardest samples, in board rank order. */
function sampleTable(samples, dataset, sampleId, rows) {
  const h = samples.datasets[dataset].hardest.find((x) => x.sample_id === sampleId);
  const headers = ["Board rank", "Model", titleOf(samples, "one", "Reading")];
  if (!h) return { headers, rows: [] };
  const cells = rows.filter((r) => keyOf(r) in h.predictions).map((r) => {
    const text = h.predictions[keyOf(r)];
    return [rankCell(r), modelCell(r), { text: text === "" ? "(nothing)" : text }];
  });
  return { headers, rows: cells };
}

/** The errors of each shown model over every dataset, by type. */
function errorsTable(samples, rows) {
  const types = samples.types || ERROR_TYPES;
  const headers = ["Board rank", "Model", "Errors", ...types.map(([, t]) => t)];
  const known = rows.filter((r) => keyOf(r) in samples.errors);
  // a shade says how the errors split between the types: nothing to say when there is one type
  const split = types.filter(([k]) => known.some((r) => samples.errors[keyOf(r)][k])).length > 1;
  const cells = known.map((r) => {
    const e = samples.errors[keyOf(r)];
    const total = types.reduce((n, [k]) => n + e[k], 0);
    return [
      rankCell(r), modelCell(r), { text: String(total), value: total },
      ...types.map(([k]) => ({ text: String(e[k]), value: e[k], ...(split && { heat: total ? e[k] / total : 0 }) })),
    ];
  });
  return { headers, rows: cells };
}

/** The confusion of one model on a dataset of a single-label board: a row per label, the
 * count of each predicted class, then the samples without an answer. */
function confusionTable(samples, dataset, key) {
  const classes = samples.classes || [];
  const headers = ["Label", ...classes, "No answer"];
  const matrix = ((samples.datasets[dataset] || {}).confusion || {})[key];
  if (!matrix) return { headers, rows: [] };
  const cells = matrix.map((counts, i) => {
    const total = counts.reduce((a, b) => a + b, 0);  // the shade is the share of the label
    return [
      { text: classes[i] },
      ...counts.map((n) => ({ text: String(n), value: n, heat: total ? n / total : 0 })),
    ];
  });
  return { headers, rows: cells };
}

/** Headers whose ascending order comes first when clicked: ranks, groups and text. */
const ASCENDING = ["Rank", "Group", "Board rank", "Read right by", "Answered right by"];

const Board = {
  space, LIVE, ALL, X_AXES, AGE_GROUPS, ASCENDING, editions, revision, fileUrl,
  revisionUrl, refsUrl, parseJsonl, groupOrder, datasetOrder, ciHeader, types, typeTitle,
  families, regimes, filterRows, choices, headline, lead, reading, table, datasetTable, groupings, groupTable, shaded, axisTitle,
  errorCurves, curveTable, tickStep, countStep, axis, tickText, labelSides, modelCards, typeOf, yAxes, points, summary, datasetCards, cardUrl, datasetLinks,
  datasetsTable, testSets, filterSets, setChoices, protocolRefs, asShown, readByTable, distribution, hardestTable, sampleTable, errorsTable, confusionTable,
};

if (typeof module !== "undefined") module.exports = Board;
else globalThis.Board = Board;
