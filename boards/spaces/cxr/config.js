// Settings of the Chest X-ray Classification Leaderboard Space, read by board.js (globalThis.SPACE).
"use strict";

// the 14 findings of cxr/nih14@v1, in the order of the protocol (the NIH README)
const FINDINGS = [
  ["atelectasis", "Atelectasis"], ["cardiomegaly", "Cardiomegaly"], ["effusion", "Effusion"],
  ["infiltration", "Infiltration"], ["mass", "Mass"], ["nodule", "Nodule"],
  ["pneumonia", "Pneumonia"], ["pneumothorax", "Pneumothorax"],
  ["consolidation", "Consolidation"], ["edema", "Edema"], ["emphysema", "Emphysema"],
  ["fibrosis", "Fibrosis"], ["pleural_thickening", "Pleural thickening"], ["hernia", "Hernia"],
].map(([key, title]) => ({ key: `auroc_${key}`, title }));

globalThis.SPACE = {
  resultsRepo: "tysirai/Chest-X-ray-Leaderboard-results",
  groupTitles: { test: "Test set" },
  showGroups: false,
  metric: "auroc_mean",
  primaryTitle: "Mean AUROC (%)",
  averageColumns: FINDINGS,
  datasetColumns: [{ key: "auroc_mean", title: "Mean AUROC (%)" }, ...FINDINGS],
  samplesTitle: "Images",
  ranking: "the mean AUROC (%) over the 14 findings of the official NIH ChestX-ray14 test split",
  // The NIH card is in the catalog only: the images are not mirrored on the Hub.
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};
