// Settings of the Face Detection Leaderboard Space, read by board.js (globalThis.SPACE).
"use strict";

globalThis.SPACE = {
  resultsRepo: "tysirai/Face-Detection-Leaderboard-results",
  groupTitles: { val: "Validation" },
  showGroups: false,
  metric: "ap@hard",
  primaryTitle: "AP Hard",
  averageColumns: [{ key: "ap@easy", title: "AP Easy" }, { key: "ap@medium", title: "AP Medium" }],
  datasetColumns: [
    { key: "ap@easy", title: "AP Easy" }, { key: "ap@medium", title: "AP Medium" },
    { key: "ap@hard", title: "AP Hard" },
  ],
  samplesTitle: "Images",
  ranking: "AP on the Hard subset of WIDER FACE val",
  // The WIDER FACE card is in the catalog only: the data is not mirrored on the Hub.
  cardUrl: "https://github.com/tysirai/catalog/blob/main/datasets/{name}/card.yaml",
};
