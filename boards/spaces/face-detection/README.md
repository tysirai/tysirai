---
title: Face Detection Leaderboard
emoji: 🙂
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Face detectors evaluated by TysirAI on WIDER FACE val
tags:
  - leaderboard
  - face-detection
datasets:
  - tysirai/Face-Detection-Leaderboard-results
---

# Face Detection Leaderboard

Face detectors of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on `face/wider@v1`, the validation set of WIDER
FACE. It is a static page: the browser reads the published results,
[tysirai/Face-Detection-Leaderboard-results](https://huggingface.co/datasets/tysirai/Face-Detection-Leaderboard-results);
no model and no server code run here.

The code of this Space is in the TysirAI repository: `boards/spaces/face-detection/` holds its
settings and page, `boards/spaces/common/` the code shared with the other boards. Both are
published by `scripts/publish_space.py`.
