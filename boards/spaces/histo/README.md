---
title: Histopathology Classification Leaderboard
emoji: 🔬
colorFrom: pink
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Histopathology patch classifiers on NCT-CRC-HE and PCam
tags:
  - leaderboard
  - medical-imaging
  - histopathology
  - image-classification
datasets:
  - tysirai/Histopathology-CRC-Leaderboard-results
  - tysirai/Histopathology-PCam-Leaderboard-results
  - tysirai/PatchCamelyon
---

# Histopathology Classification Leaderboard

Histopathology patch classifiers of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on two boards:

1. Colorectal tissue: `histo/crc@v1`, the official test set CRC-VAL-HE-7K of NCT-CRC-HE (nine
   tissue classes), ranked by balanced accuracy. Results:
   [tysirai/Histopathology-CRC-Leaderboard-results](https://huggingface.co/datasets/tysirai/Histopathology-CRC-Leaderboard-results).
2. Lymph node metastasis: `histo/pcam@v1`, the official test split of PatchCamelyon, ranked by
   accuracy. Results:
   [tysirai/Histopathology-PCam-Leaderboard-results](https://huggingface.co/datasets/tysirai/Histopathology-PCam-Leaderboard-results).

It is a static page: the browser reads the published results; no model and no server code run
here.

The models are research models. They are not medical devices and must not be used for
diagnosis.

The code of this Space is in the TysirAI repository: `boards/spaces/histo/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published
by `scripts/publish_space.py`.
