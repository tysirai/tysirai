---
title: STR Leaderboard
emoji: 🔤
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: true
license: apache-2.0
short_description: Scene text recognition models evaluated by TysirAI
tags:
  - leaderboard
  - scene-text-recognition
datasets:
  - tysirai/STR-Leaderboard-results
---

# STR Leaderboard

Scene text recognition models of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on `str/benchmark@v1`. The Space reads the
published results, [tysirai/STR-Leaderboard-results](https://huggingface.co/datasets/tysirai/STR-Leaderboard-results);
it runs no model.

The code of this Space is in the TysirAI repository, `boards/spaces/str/`, and is published by
`scripts/publish_space.py`.
