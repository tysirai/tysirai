// Settings of the Histopathology Classification Leaderboard Space, read by board.js and app.js.
// The Space shows two boards; the "Board" selector swaps globalThis.SPACE between them.
"use strict";

const COMMON = {
  groupTitles: { test: "Test set" },
  showGroups: false,
  samplesTitle: "Patches",
  // The cards are in the catalog; NCT-CRC-HE is not mirrored on the Hub.
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};

globalThis.SPACES = [
  {
    ...COMMON,
    title: "Colorectal tissue (CRC-VAL-HE-7K)",
    resultsRepo: "tysirai/Histopathology-CRC-Leaderboard-results",
    metric: "balanced_accuracy",
    primaryTitle: "Balanced accuracy (%)",
    averageColumns: [
      { key: "accuracy", title: "Accuracy (%)" },
      { key: "f1_macro", title: "Macro F1 (%)" },
    ],
    datasetColumns: [
      { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
      { key: "accuracy", title: "Accuracy (%)" },
      { key: "f1_macro", title: "Macro F1 (%)" },
    ],
    ranking: "the balanced accuracy (%) over the nine tissue classes of CRC-VAL-HE-7K",
  },
  {
    ...COMMON,
    title: "Lymph node metastasis (PatchCamelyon)",
    resultsRepo: "tysirai/Histopathology-PCam-Leaderboard-results",
    metric: "accuracy",
    primaryTitle: "Accuracy (%)",
    averageColumns: [
      { key: "auroc", title: "AUROC (%)" },
      { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
    ],
    datasetColumns: [
      { key: "accuracy", title: "Accuracy (%)" },
      { key: "auroc", title: "AUROC (%)" },
      { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
      { key: "f1_macro", title: "Macro F1 (%)" },
    ],
    ranking: "the accuracy (%) on the official test split of PatchCamelyon",
  },
];
globalThis.SPACE = globalThis.SPACES[0];
