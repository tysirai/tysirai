# Brain MRI results

## 1. Figshare

The board `brain-figshare` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) ranks the nine brain models ([brain MRI](index.md), sections 4 and 5) on `brain/figshare@v1`, fold 1 of Figshare (542 slices of 45 patients). The Space [tysirai/Brain-Leaderboard](https://huggingface.co/spaces/tysirai/Brain-Leaderboard) shows it, and the collection [TysirAI brain](https://huggingface.co/collections/tysirai/tysirai-brain-6b2d7ba950d3a314fea1bd3d) lists the Space, the results, the encoders and the models. The table gives snapshot `2026.4`: balanced accuracy in percent, with its 95% bootstrap interval, from the runs of the models read from the Hub. The results are in [Brain-Figshare-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-Figshare-Leaderboard-results).

| Rank | Group | Model | Balanced accuracy |
|---|---|---|---|
| 1 | 1 | MedSigLIP-448 probe | 96.14 (93.10 to 98.36) |
| 2 | 1 | ViT-L-IN21k probe | 93.47 (87.94 to 97.21) |
| 3 | 1 | BiomedCLIP probe | 92.86 (88.11 to 96.46) |
| 4 | 1 | RAD-DINO probe | 89.97 (84.62 to 94.10) |
| 5 | 2 | RadImageNet-ResNet50 probe | 89.65 (85.26 to 93.22) |
| 6 | 2 | DINOv2-ViT-L probe | 89.10 (82.13 to 93.99) |
| 7 | 3 | BiomedCLIP zero-shot | 59.93 (54.21 to 64.36) |
| 8 | 3 | MedSigLIP zero-shot | 54.28 (50.54 to 57.21) |
| 9 | 4 | MedGemma 4B zero-shot | 46.04 (40.24 to 52.17) |

1. The intervals resample whole patients (1,000 resamples, seed 0), since the slices of a patient are not independent; they are wider than those of `tysirai evaluate` in [brain MRI](index.md), sections 4 and 5, which resamples slices.
2. Rank groups, from the test over all pairs of rows ([leaderboards](../../reference/leaderboards.md), Section 4, item 13). The six probes are in two groups, the zero-shot CLIP models form the third and MedGemma 4B the fourth. Snapshot `2026.3`, made with the earlier rule, had two groups: the probes and the zero-shot models.
3. MedGemma 4B is scored by its option letters (`vlm.ChoiceScore@1`). Over the six orders of the options its balanced accuracy goes from 0.400 to 0.522, with a mean of 0.470 ([brain MRI](index.md), section 5), so the interval of the row does not cover the choice of the order; the row keeps the protocol order.
4. `test_overlap` is unknown for every row: the encoders name their pretraining data in words. No patient of fold 1 is in the training folds of the probes.
5. Snapshots: `2026.1` (five rows), `2026.2` (eight: MedSigLIP and RadImageNet added), `2026.3` (nine: MedGemma 4B added), `2026.4` (the same rows and scores, new rank groups).

## 2. Figshare, five folds

The board [`brain-figshare-5fold`](https://github.com/tysirai/catalog/blob/main/boards/brain-figshare-5fold.yaml) ranks the same nine models by the mean of the balanced accuracy over the five folds of Figshare: 3,064 slices of 233 patients ([#785](https://github.com/tysirai/tysirai/issues/785)). The row of a probe is five models, `<encoder>-Figshare` for fold 1 and `<encoder>-Figshare-fold<k>` for folds 2 to 5, each trained on the four other folds. A zero-shot model is the same on every fold. The Space shows it as its second board. The table gives snapshot `2026.1`; the results are in [Brain-Figshare-5fold-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-Figshare-5fold-Leaderboard-results).

| Rank | Group | Model | Mean of the five folds | Fold 1 |
|---|---|---|---|---|
| 1 | 1 | MedSigLIP-448 probe | 94.52 (92.35 to 96.28) | 96.14 |
| 2 | 2 | BiomedCLIP probe | 90.77 (88.29 to 92.80) | 92.86 |
| 3 | 2 | ViT-L-IN21k probe | 90.72 (88.01 to 92.90) | 93.47 |
| 4 | 2 | DINOv2-ViT-L probe | 89.22 (86.45 to 91.32) | 89.10 |
| 5 | 3 | RadImageNet-ResNet50 probe | 87.02 (84.81 to 89.02) | 89.65 |
| 6 | 3 | RAD-DINO probe | 87.01 (84.11 to 89.13) | 89.97 |
| 7 | 4 | MedSigLIP zero-shot | 54.19 (52.00 to 56.15) | 54.28 |
| 8 | 4 | BiomedCLIP zero-shot | 53.76 (50.35 to 56.97) | 59.93 |
| 9 | 5 | MedGemma 4B zero-shot | 42.60 (40.12 to 45.20) | 46.04 |

1. Fold 1 is the easiest fold for five of the six probes, and the order changes: RAD-DINO is fourth on fold 1 and last of the probes on five folds.
2. The intervals resample the patients of each fold (1,000 resamples, seed 0). They cover the choice of the test patients, not the variation between trainings: the training sets of the folds share patients.
3. Rank groups. The groups use the test over all pairs of rows ([leaderboards](../../reference/leaderboards.md), Section 4, item 13), as those of fold 1 from snapshot `2026.4` (section 1).
4. The file of the board has rows of several models, which TysirAI reads after v0.1.7.

## 3. BDNeuro-MRI, external test

The board `brain-bdneuro` ranks the same nine models on `brain/bdneuro@v1`, the 412 tumor images of BDNeuro-MRI that are no Figshare slice ([brain MRI](index.md), sections 2 and 7). No model was trained or tuned on BDNeuro. The Space shows it as its third board. The table gives snapshot `2026.2`; the results are in [Brain-BDNeuro-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-BDNeuro-Leaderboard-results).

| Rank | Group | Model | Balanced accuracy |
|---|---|---|---|
| 1 | 1 | BiomedCLIP probe | 72.69 (68.13 to 76.97) |
| 2 | 1 | BiomedCLIP zero-shot | 66.89 (62.27 to 71.33) |
| 3 | 1 | MedSigLIP-448 probe | 66.58 (62.56 to 70.67) |
| 4 | 2 | MedSigLIP zero-shot | 63.10 (60.13 to 66.20) |
| 5 | 3 | ViT-L-IN21k probe | 52.67 (48.19 to 57.12) |
| 6 | 3 | RadImageNet-ResNet50 probe | 49.90 (46.42 to 53.41) |
| 7 | 3 | RAD-DINO probe | 46.47 (42.85 to 50.33) |
| 8 | 4 | DINOv2-ViT-L probe | 44.44 (41.10 to 47.66) |
| 9 | 4 | MedGemma 4B zero-shot | 39.46 (36.57 to 42.66) |

1. The release has no patient ids, so the intervals resample images (1,000 resamples, seed 0); several images may be of one patient, and the intervals may be too narrow.
2. Rank groups. Four groups: the BiomedCLIP probe, BiomedCLIP zero-shot and the MedSigLIP probe are not ranked apart, and the four probes of encoders pretrained on images alone fall below both zero-shot CLIP models. Snapshot `2026.1`, made with the earlier rule, had five groups.
3. The kept images are those whose four matching scores stay below 0.93 of the highest score of a `no_tumor` image; copies with heavier changes may remain.
