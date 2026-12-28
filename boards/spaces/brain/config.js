// Settings of the Brain Tumor Leaderboard Space, read by board.js and app.js.
// The Space shows three boards; the "Board" selector swaps globalThis.SPACE between them.
"use strict";

const COLUMNS = [
  { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
  { key: "accuracy", title: "Accuracy (%)" },
  { key: "f1_macro", title: "Macro F1 (%)" },
];
const COMMON = {
  metric: "balanced_accuracy",
  primaryTitle: "Balanced accuracy (%)",
  averageColumns: COLUMNS.slice(1),
  datasetColumns: COLUMNS,
  groupTitles: { test: "Test set" },
  showGroups: false,
  // The cards are in the catalog; Figshare and BDNeuro-MRI are not mirrored on the Hub.
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};

globalThis.SPACES = [
  {
    ...COMMON,
    title: "Figshare, brain tumor type",
    resultsRepo: "tysirai/Brain-Figshare-Leaderboard-results",
    ranking: "the balanced accuracy (%) of the tumor type on fold 1 of Figshare",
    samplesTitle: "Slices",
  },
  {
    ...COMMON,
    title: "Figshare, five folds",
    resultsRepo: "tysirai/Brain-Figshare-5fold-Leaderboard-results",
    // one column per fold: its balanced accuracy
    groupTitles: {
      "brain/figshare": "Fold 1", "brain/figshare-fold2": "Fold 2",
      "brain/figshare-fold3": "Fold 3", "brain/figshare-fold4": "Fold 4",
      "brain/figshare-fold5": "Fold 5",
    },
    showGroups: true,
    ranking: "the mean of the balanced accuracy (%) of the tumor type over the five folds of Figshare",
    samplesTitle: "Slices",
  },
  {
    ...COMMON,
    title: "BDNeuro-MRI without Figshare, external test",
    resultsRepo: "tysirai/Brain-BDNeuro-Leaderboard-results",
    ranking: "the balanced accuracy (%) of the tumor type on the 412 BDNeuro-MRI images that are no Figshare slice",
    samplesTitle: "Images",
  },
];
globalThis.SPACE = globalThis.SPACES[0];
