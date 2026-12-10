---
title: Facial Age Estimation Leaderboard
emoji: 🎂
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Facial age estimation models on official releases
tags:
  - leaderboard
  - age-estimation
datasets:
  - tysirai/Facial-Age-Estimation-Leaderboard-results
---

# Facial Age Estimation Leaderboard

Facial age estimation models of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on the official releases of FG-NET, UTKFace and
CACD (real age) and APPA-REAL (apparent age). It is a static page: the browser reads the
published results,
[tysirai/Facial-Age-Estimation-Leaderboard-results](https://huggingface.co/datasets/tysirai/Facial-Age-Estimation-Leaderboard-results);
no model and no server code run here.

The code of this Space is in the TysirAI repository: `boards/spaces/age/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published
by `scripts/publish_space.py`.
