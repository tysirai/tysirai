# Brain MRI results

The board `brain-figshare` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) ranks the nine brain models ([brain MRI](index.md), sections 4 and 5) on `brain/figshare@v1`, fold 1 of Figshare (542 slices of 45 patients). The Space [tysirai/Brain-Leaderboard](https://huggingface.co/spaces/tysirai/Brain-Leaderboard) shows it, and the collection [TysirAI brain](https://huggingface.co/collections/tysirai/tysirai-brain-6b2d7ba950d3a314fea1bd3d) lists the Space, the results, the encoders and the models. The table gives snapshot `2026.3`: balanced accuracy in percent, with its 95% bootstrap interval, from the runs of the models read from the Hub. The results are in [Brain-Figshare-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-Figshare-Leaderboard-results).

| Rank | Group | Model | Balanced accuracy |
|---|---|---|---|
| 1 | 1 | MedSigLIP-448 probe | 96.14 (93.10 to 98.36) |
| 2 | 1 | ViT-L-IN21k probe | 93.47 (87.94 to 97.21) |
| 3 | 1 | BiomedCLIP probe | 92.86 (88.11 to 96.46) |
| 4 | 1 | RAD-DINO probe | 89.97 (84.62 to 94.10) |
| 5 | 1 | RadImageNet-ResNet50 probe | 89.65 (85.26 to 93.22) |
| 6 | 1 | DINOv2-ViT-L probe | 89.10 (82.13 to 93.99) |
| 7 | 2 | BiomedCLIP zero-shot | 59.93 (54.21 to 64.36) |
| 8 | 2 | MedSigLIP zero-shot | 54.28 (50.54 to 57.21) |
| 9 | 2 | MedGemma 4B zero-shot | 46.04 (40.24 to 52.17) |

1. The intervals resample whole patients (1,000 resamples, seed 0), since the slices of a patient are not independent; they are wider than those of `tysirai evaluate` in [brain MRI](index.md), sections 4 and 5, which resamples slices.
2. Rank groups. The six probes form the first group and the three zero-shot models the second. Snapshot `2026.1` had five rows in three groups.
3. MedGemma 4B is scored by its option letters (`vlm.ChoiceScore@1`). With the options in two other orders its balanced accuracy is 0.522 and 0.512 instead of 0.460, and it answers glioma for 330 to 344 of the 542 slices in all three ([brain MRI](index.md), section 5); the row keeps the protocol order.
4. `test_overlap` is unknown for every row: the encoders name their pretraining data in words. No patient of fold 1 is in the training folds of the probes.
5. Snapshots: `2026.1` (five rows), `2026.2` (eight: MedSigLIP and RadImageNet added), `2026.3` (nine: MedGemma 4B added).
