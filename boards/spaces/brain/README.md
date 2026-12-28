---
title: Brain Tumor Leaderboard
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Brain tumor type on MRI slices, Figshare and BDNeuro
tags:
  - leaderboard
  - medical-imaging
  - radiology
  - mri
  - image-classification
datasets:
  - tysirai/Brain-Figshare-Leaderboard-results
  - tysirai/Brain-Figshare-5fold-Leaderboard-results
  - tysirai/Brain-BDNeuro-Leaderboard-results
---

# Brain Tumor Leaderboard

Brain tumor type (meningioma, glioma, pituitary tumor) on 2D MRI slices, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on `brain/figshare@v1`, fold 1 of the Figshare
dataset (542 slices of 45 patients), on its five folds (3,064 slices of 233 patients), and on
`brain/bdneuro@v1`, an external test on the 412 BDNeuro-MRI images that are no Figshare slice,
all ranked by balanced accuracy. Results:
[tysirai/Brain-Figshare-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-Figshare-Leaderboard-results),
[tysirai/Brain-Figshare-5fold-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-Figshare-5fold-Leaderboard-results)
and [tysirai/Brain-BDNeuro-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-BDNeuro-Leaderboard-results).

It is a static page: the browser reads the published results; no model and no server code run
here.

The models are research models. They are not medical devices and must not be used for
diagnosis.

The code of this Space is in the TysirAI repository: `boards/spaces/brain/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published
by `scripts/publish_space.py`.
