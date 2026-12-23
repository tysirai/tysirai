---
title: Retina Classification Leaderboard
emoji: 👁️
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Linear probes of retina encoders on IDRiD and RFMiD
tags:
  - leaderboard
  - medical-imaging
  - ophthalmology
  - image-classification
datasets:
  - tysirai/Retina-IDRiD-DR-Leaderboard-results
  - tysirai/Retina-IDRiD-DME-Leaderboard-results
  - tysirai/Retina-RFMiD-Leaderboard-results
  - tysirai/Retina-RFMiD-Risk-Leaderboard-results
---

# Retina Classification Leaderboard

Linear probes of retina encoders on color fundus photographs, evaluated by
[TysirAI](https://github.com/tysirai/tysirai) on four boards:

1. IDRiD, diabetic retinopathy grade: `retina/idrid-dr@v1`, ranked by quadratic weighted kappa.
   Results: [tysirai/Retina-IDRiD-DR-Leaderboard-results](https://huggingface.co/datasets/tysirai/Retina-IDRiD-DR-Leaderboard-results).
2. IDRiD, risk of macular edema: `retina/idrid-dme@v1`, ranked by quadratic weighted kappa.
   Results: [tysirai/Retina-IDRiD-DME-Leaderboard-results](https://huggingface.co/datasets/tysirai/Retina-IDRiD-DME-Leaderboard-results).
3. RFMiD, 28 disease labels: `retina/rfmid@v1`, ranked by the mean AUROC. Results:
   [tysirai/Retina-RFMiD-Leaderboard-results](https://huggingface.co/datasets/tysirai/Retina-RFMiD-Leaderboard-results).
4. RFMiD, disease risk: `retina/rfmid-risk@v1`, ranked by AUROC. Results:
   [tysirai/Retina-RFMiD-Risk-Leaderboard-results](https://huggingface.co/datasets/tysirai/Retina-RFMiD-Risk-Leaderboard-results).

It is a static page: the browser reads the published results; no model and no server code run
here.

The models are research models. They are not medical devices and must not be used for
diagnosis. The RETFound weights are under CC BY-NC 4.0 (non-commercial).

The code of this Space is in the TysirAI repository: `boards/spaces/retina/` holds its settings
and page, `boards/spaces/common/` the code shared with the other boards. Both are published
by `scripts/publish_space.py`.
