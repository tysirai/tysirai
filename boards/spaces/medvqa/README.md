---
title: Medical VQA Leaderboard
emoji: 🩻
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Vision-language models on VQA-RAD and SLAKE medical questions
tags:
  - leaderboard
  - medical-imaging
  - visual-question-answering
datasets:
  - tysirai/Medical-VQA-RAD-Leaderboard-results
  - tysirai/Medical-VQA-SLAKE-Leaderboard-results
---

# Medical VQA Leaderboard

Vision-language models of the `tysirai` organization, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on two boards:

1. VQA-RAD: `medvqa/vqa-rad@v1`, the official test split of VQA-RAD (451 questions on radiology
   images), ranked by exact match. Results:
   [tysirai/Medical-VQA-RAD-Leaderboard-results](https://huggingface.co/datasets/tysirai/Medical-VQA-RAD-Leaderboard-results).
2. SLAKE: `medvqa/slake@v1`, the English test questions of SLAKE (1,061 questions on CT, MRI and
   X-ray images), ranked by exact match. Results:
   [tysirai/Medical-VQA-SLAKE-Leaderboard-results](https://huggingface.co/datasets/tysirai/Medical-VQA-SLAKE-Leaderboard-results).

It is a static page: the browser reads the published results; no model and no server code run
here.

The models are research models. They are not medical devices and must not be used for
diagnosis.

The code of this Space is in the TysirAI repository: `boards/spaces/medvqa/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published
by `scripts/publish_space.py`.
