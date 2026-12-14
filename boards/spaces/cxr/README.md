---
title: Chest X-ray Classification Leaderboard
emoji: 🩻
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Multi-label chest X-ray models on the official NIH test split
tags:
  - leaderboard
  - medical-imaging
  - chest-x-ray
  - multi-label-classification
datasets:
  - tysirai/Chest-X-ray-Leaderboard-results
---

# Chest X-ray Classification Leaderboard

Multi-label chest X-ray classifiers of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on the official test split of NIH ChestX-ray14:
the AUROC of each of the 14 findings and their mean. It is a static page: the browser reads the
published results,
[tysirai/Chest-X-ray-Leaderboard-results](https://huggingface.co/datasets/tysirai/Chest-X-ray-Leaderboard-results);
no model and no server code run here.

The models are research models. They are not medical devices and must not be used for
diagnosis.

The code of this Space is in the TysirAI repository: `boards/spaces/cxr/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published
by `scripts/publish_space.py`.
