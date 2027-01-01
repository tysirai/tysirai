// Settings of the Retina Classification Leaderboard Space, read by board.js and app.js.
// The Space shows four boards; the "Board" selector swaps globalThis.SPACE between them.
"use strict";

const COMMON = {
  groupTitles: { test: "Test set" },
  showGroups: false,
  showInput: true,  // the encoders do not see the same image (#789)
  samplesTitle: "Images",
  // The cards are in the catalog; IDRiD and RFMiD are not mirrored on the Hub.
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};
const GRADES = [
  { key: "quadratic_kappa", title: "Quadratic kappa (%)" },
  { key: "accuracy", title: "Accuracy (%)" },
  { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
  { key: "f1_macro", title: "Macro F1 (%)" },
];
// the 28 labels of retina/rfmid@v1, in the order of the protocol
const LABELS = [
  "DR", "ARMD", "MH", "DN", "MYA", "BRVO", "TSLN", "ERM", "LS", "MS", "CSR", "ODC", "CRVO", "TV",
  "AH", "ODP", "ODE", "ST", "AION", "PT", "RT", "RS", "CRS", "EDN", "RPEC", "MHL", "RP", "OTHER",
].map((label) => ({ key: `auroc_${label.toLowerCase()}`, title: label }));

globalThis.SPACES = [
  {
    ...COMMON,
    title: "IDRiD, diabetic retinopathy grade",
    resultsRepo: "tysirai/Retina-IDRiD-DR-Leaderboard-results",
    metric: "quadratic_kappa",
    primaryTitle: "Quadratic kappa (%)",
    averageColumns: GRADES.slice(1),
    datasetColumns: GRADES,
    ranking: "Cohen's kappa with quadratic weights (%) of the retinopathy grade on the IDRiD test set",
  },
  {
    ...COMMON,
    title: "IDRiD, risk of macular edema",
    resultsRepo: "tysirai/Retina-IDRiD-DME-Leaderboard-results",
    metric: "quadratic_kappa",
    primaryTitle: "Quadratic kappa (%)",
    averageColumns: GRADES.slice(1),
    datasetColumns: GRADES,
    ranking: "Cohen's kappa with quadratic weights (%) of the macular edema grade on the IDRiD test set",
  },
  {
    ...COMMON,
    title: "RFMiD, 28 disease labels",
    resultsRepo: "tysirai/Retina-RFMiD-Leaderboard-results",
    metric: "auroc_mean",
    primaryTitle: "Mean AUROC (%)",
    averageColumns: LABELS,
    datasetColumns: [{ key: "auroc_mean", title: "Mean AUROC (%)" }, ...LABELS],
    ranking: "the mean AUROC (%) over the 28 disease labels of the RFMiD test set",
  },
  {
    ...COMMON,
    title: "RFMiD, disease risk",
    resultsRepo: "tysirai/Retina-RFMiD-Risk-Leaderboard-results",
    metric: "auroc",
    primaryTitle: "AUROC (%)",
    averageColumns: [
      { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
      { key: "accuracy", title: "Accuracy (%)" },
    ],
    datasetColumns: [
      { key: "auroc", title: "AUROC (%)" },
      { key: "balanced_accuracy", title: "Balanced accuracy (%)" },
      { key: "accuracy", title: "Accuracy (%)" },
      { key: "f1_macro", title: "Macro F1 (%)" },
    ],
    ranking: "the AUROC (%) of the disease risk on the RFMiD test set",
  },
];
globalThis.SPACE = globalThis.SPACES[0];
