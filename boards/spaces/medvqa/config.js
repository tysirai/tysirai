// Settings of the Medical VQA Leaderboard Space, read by board.js and app.js.
// The Space shows two boards; the "Board" selector swaps globalThis.SPACE between them.
"use strict";

const COLUMNS = [
  { key: "exact_match", title: "Exact match (%)" },
  { key: "exact_match_closed", title: "Closed (%)" },
  { key: "exact_match_open", title: "Open (%)" },
  { key: "token_recall", title: "Token recall (%)" },
];

const COMMON = {
  groupTitles: { test: "Test set" },
  showGroups: false,
  samplesTitle: "Questions",
  metric: "exact_match",
  primaryTitle: "Exact match (%)",
  averageColumns: COLUMNS.slice(1),
  datasetColumns: COLUMNS,
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};

globalThis.SPACES = [
  {
    ...COMMON,
    title: "VQA-RAD",
    resultsRepo: "tysirai/Medical-VQA-RAD-Leaderboard-results",
    ranking: "the exact match (%) of the answers on the official test split of VQA-RAD",
  },
  {
    ...COMMON,
    title: "SLAKE (English)",
    resultsRepo: "tysirai/Medical-VQA-SLAKE-Leaderboard-results",
    ranking: "the exact match (%) of the answers on the English test questions of SLAKE",
  },
];
globalThis.SPACE = globalThis.SPACES[0];
