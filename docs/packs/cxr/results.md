# Chest X-ray results

The board `cxr` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) ranks the chest X-ray models ([chest X-ray](index.md)) on `cxr/nih14@v1`, the official test split of NIH ChestX-ray14 (25,596 images). The Space [tysirai/Chest-X-ray-Leaderboard](https://huggingface.co/spaces/tysirai/Chest-X-ray-Leaderboard) shows it, from the results in [tysirai/Chest-X-ray-Leaderboard-results](https://huggingface.co/datasets/tysirai/Chest-X-ray-Leaderboard-results). The table gives snapshot `2026.3`: the mean AUROC over the 14 findings, in percent, with its 95% bootstrap interval, which resamples whole patients (the `cluster` of the card, [leaderboards](../../reference/leaderboards.md), Section 4, item 12). Snapshot `2026.1` had the first six models; `2026.2` adds `RAD-DINO-NIH-CXR@v2`; `2026.3` resamples patients in place of single images, which makes the intervals 1.35 to 1.97 times wider and leaves the ranks and the rank groups as they were.

| Rank | Model | Mean AUROC (%) | 95% interval | Test images possibly seen in training |
|---|---|---|---|---|
| 1 | CheXNet DenseNet-121 | 85.05 | 84.58 to 85.47 | yes |
| 2 | TorchXRayVision ResNet-50 (all) | 81.72 | 81.08 to 82.23 | yes |
| 3 | RAD-DINO, linear probe | 80.91 | 80.20 to 81.53 | yes |
| 4 | TorchXRayVision DenseNet-121 (all) | 71.66 | 70.75 to 72.46 | yes |
| 5 | CheXzero ensemble, zero-shot | 69.57 | 68.56 to 70.45 | unknown |
| 6 | TorchXRayVision DenseNet-121 (NIH) | 67.18 | 66.11 to 68.18 | yes |
| 7 | BiomedCLIP, zero-shot | 60.54 | 59.23 to 61.68 | unknown |

1. Every rank is its own rank group: the paired bootstrap of the difference with the row above excludes 0 for each pair ([leaderboards](../../reference/leaderboards.md), Section 4).
2. The last column is `test_overlap` of the board, marked with a dagger on the Space. CheXNet and the three TorchXRayVision models were trained on random splits of all the NIH images, not on the official split ([chest X-ray](index.md), sections 3 and 4). RAD-DINO was pretrained without labels on all 112,120 NIH images; its probe was fitted on the official train_val split only ([chest X-ray](index.md), section 8). Their scores are therefore not those of models that never saw the test images.
3. CheXzero and BiomedCLIP are zero-shot and were not trained on NIH ChestX-ray14: CheXzero on MIMIC-CXR, BiomedCLIP on PMC-15M. These datasets have other names than the test set, so `test_overlap` is unknown for them from snapshot `2026.3` (the rule of [leaderboards](../../reference/leaderboards.md), Section 3); up to `2026.2` it was false.
4. The VLMs of [chest X-ray](index.md), section 7, are not on the board; their mean AUROC is at most 0.675.
