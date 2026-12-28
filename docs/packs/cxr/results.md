# Chest X-ray results

The board `cxr` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) ranks the chest X-ray models ([chest X-ray](index.md)) on `cxr/nih14@v1`, the official test split of NIH ChestX-ray14 (25,596 images). The Space [tysirai/Chest-X-ray-Leaderboard](https://huggingface.co/spaces/tysirai/Chest-X-ray-Leaderboard) shows it, from the results in [tysirai/Chest-X-ray-Leaderboard-results](https://huggingface.co/datasets/tysirai/Chest-X-ray-Leaderboard-results). The table gives snapshot `2026.4`: the mean AUROC over the 14 findings, in percent, with its 95% bootstrap interval, which resamples whole patients (the `cluster` of the card, [leaderboards](../../reference/leaderboards.md), Section 4, item 12). Snapshot `2026.1` had the first six models; `2026.2` adds `RAD-DINO-NIH-CXR@v2`; `2026.3` resamples patients in place of single images, which makes the intervals 1.35 to 1.97 times wider; `2026.4` adds the three probes of [chest X-ray](index.md), section 9, and no longer ranks a model that may have seen the test images. The seven older models were run again for it, with the same scores.

| Rank | Group | Model | Mean AUROC (%) | 95% interval |
|---|---|---|---|---|
| 1 | 1 | BiomedCLIP, linear probe | 75.23 | 74.39 to 75.96 |
| 2 | 1 | DINOv2 ViT-L, linear probe | 75.14 | 74.41 to 75.79 |
| 3 | 1 | ViT-L (ImageNet), linear probe | 74.64 | 73.87 to 75.27 |
| 4 | 2 | CheXzero ensemble, zero-shot | 69.57 | 68.56 to 70.45 |
| 5 | 3 | BiomedCLIP, zero-shot | 60.54 | 59.23 to 61.68 |
| unranked |  | CheXNet DenseNet-121 &dagger; | 85.05 | 84.58 to 85.47 |
| unranked |  | TorchXRayVision ResNet-50 (all) &dagger; | 81.72 | 81.08 to 82.23 |
| unranked |  | RAD-DINO, linear probe &dagger; | 80.91 | 80.20 to 81.53 |
| unranked |  | TorchXRayVision DenseNet-121 (all) &dagger; | 71.66 | 70.75 to 72.46 |
| unranked |  | TorchXRayVision DenseNet-121 (NIH) &dagger; | 67.18 | 66.11 to 68.18 |

1. Rows of one group do not differ significantly (one paired bootstrap test over all pairs of rows, [leaderboards](../../reference/leaderboards.md), Section 4). The three probes fitted on the official train_val split form the first group: the board finds no difference between the medical encoder and the two encoders of natural images. They are above the two zero-shot models.
2. &dagger; is `test_overlap` of the board: such a row is shown and not ranked. CheXNet and the three TorchXRayVision models were trained on random splits of all the NIH images, not on the official split ([chest X-ray](index.md), sections 3 and 4). RAD-DINO was pretrained without labels on all 112,120 NIH images; its probe was fitted on the official train_val split only ([chest X-ray](index.md), section 8). Their scores are therefore not those of models that never saw the test images, and the higher values of three of them do not show that they are better.
3. For the five ranked rows, the overlap is unknown: their training data have other names than the test set, or are the official train_val split (the rule of [leaderboards](../../reference/leaderboards.md), Section 3). CheXzero was trained on MIMIC-CXR, BiomedCLIP on PMC-15M, DINOv2 on LVD-142M and the ViT-L on ImageNet. Three images of the official test split have pixel-identical copies in train_val, on which the probes were fitted.
4. The VLMs of [chest X-ray](index.md), section 7, are not on the board; their mean AUROC is at most 0.675.
5. The ten rows were run with the main branch of 2026-12-28, after v0.1.7. The board shows TysirAI 0.1.6, the version of the package installed on the machine.
