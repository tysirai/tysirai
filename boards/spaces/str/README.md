---
title: Scene Text Recognition Leaderboard
emoji: 🔤
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Scene text recognition models evaluated by TysirAI
tags:
  - leaderboard
  - scene-text-recognition
datasets:
  - tysirai/STR-Leaderboard-results
---

# Scene Text Recognition Leaderboard

Scene text recognition models of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on `str/benchmark@v1`. It is a static page: the
browser reads the published results,
[tysirai/STR-Leaderboard-results](https://huggingface.co/datasets/tysirai/STR-Leaderboard-results);
no model and no server code run here.

The code of this Space is in the TysirAI repository: `boards/spaces/str/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published by
`scripts/publish_space.py`.
