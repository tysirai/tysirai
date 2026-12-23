// Settings of the Facial Age Estimation Leaderboard Space, read by board.js (globalThis.SPACE).
"use strict";

globalThis.SPACE = {
  resultsRepo: "tysirai/Facial-Age-Estimation-Leaderboard-results",
  // one column per protocol: the mean MAE over its test sets
  groupTitles: {
    "age/fg-net": "FG-NET", "age/utkface": "UTKFace", "age/cacd": "CACD",
    "age/appa-real": "APPA-REAL (apparent, not averaged)",
  },
  metric: "mae",
  percent: false,
  lowerIsBetter: true,
  primaryTitle: "MAE",
  averageColumns: [{ key: "cs@5", title: "CS@5 (%)", percent: true }],
  datasetColumns: [{ key: "mae", title: "MAE" }, { key: "cs@5", title: "CS@5 (%)", percent: true }],
  samplesTitle: "Scored images",
  ranking: "the mean MAE (years, lowest first) over FG-NET, UTKFace and CACD",
  yUnit: " (years)",
  // UTKFace codes its race in the file name (the scheme of the card)
  layerValueNames: { race: { 0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others" } },
};
