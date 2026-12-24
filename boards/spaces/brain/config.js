// Settings of the Brain Tumor Leaderboard Space, read by board.js and app.js.
"use strict";

const COLUMNS = [
  { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
  { key: "accuracy", title: "Accuracy (%)" },
  { key: "f1_macro", title: "Macro F1 (%)" },
];

globalThis.SPACE = {
  title: "Figshare, brain tumor type",
  resultsRepo: "tysirai/Brain-Figshare-Leaderboard-results",
  metric: "balanced_accuracy",
  primaryTitle: "Balanced accuracy (%)",
  averageColumns: COLUMNS.slice(1),
  datasetColumns: COLUMNS,
  ranking: "the balanced accuracy (%) of the tumor type on fold 1 of Figshare",
  groupTitles: { test: "Test set" },
  showGroups: false,
  samplesTitle: "Slices",
  // The card is in the catalog; Figshare is not mirrored on the Hub.
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};
