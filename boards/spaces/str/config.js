// Settings of the Scene Text Recognition Leaderboard Space, read by board.js (globalThis.SPACE).
"use strict";

globalThis.SPACE = {
  resultsRepo: "tysirai/STR-Leaderboard-results",
  groupTitles: {
    classic: "Classic", harder: "Harder", u14m: "Union14M", u14m_extra: "Union14M (not averaged)",
  },
  metric: "word_accuracy",
  primaryTitle: "Average",
  averageColumns: [{ key: "one_minus_ned", title: "1 - NED" }],
  datasetColumns: [
    { key: "word_accuracy", title: "Word accuracy" }, { key: "one_minus_ned", title: "1 - NED" },
  ],
  samplesTitle: "Samples",
  ranking: "the mean word accuracy over {n} datasets",
};
