# Retina results

The boards `retina-idrid`, `retina-idrid-dme`, `retina-rfmid-risk` and `retina-rfmid` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) rank the linear probes of the retina encoders ([retina models](index.md), section 4), one protocol each. The Space [tysirai/Retina-Leaderboard](https://huggingface.co/spaces/tysirai/Retina-Leaderboard) shows them, and the collection [TysirAI retina](https://huggingface.co/collections/tysirai/tysirai-retina-6b2c03995fb7ec60a6f6959e) lists the Space, the results, the encoders and the probes. The table gives snapshot `2026.2` of `retina-idrid`, `retina-rfmid-risk` and `retina-rfmid`, and `2026.1` of `retina-idrid-dme`: the primary metric in percent, with its 95% bootstrap interval, from the runs of the probes read from the Hub. The results are in [Retina-IDRiD-DR](https://huggingface.co/datasets/tysirai/Retina-IDRiD-DR-Leaderboard-results), [Retina-IDRiD-DME](https://huggingface.co/datasets/tysirai/Retina-IDRiD-DME-Leaderboard-results), [Retina-RFMiD-Risk](https://huggingface.co/datasets/tysirai/Retina-RFMiD-Risk-Leaderboard-results) and [Retina-RFMiD](https://huggingface.co/datasets/tysirai/Retina-RFMiD-Leaderboard-results) (`-Leaderboard-results`).

| Model | `retina/idrid-dr@v1`, quadratic kappa | `retina/idrid-dme@v1`, quadratic kappa | `retina/rfmid-risk@v1`, AUROC | `retina/rfmid@v1`, mean AUROC |
|---|---|---|---|---|
| FLAIR probe | 77.39 (65.46 to 86.44) | 75.28 (63.19 to 86.28) | 97.98 (96.98 to 98.81) &dagger; | 89.61 (87.15 to 91.97) &dagger; |
| UrFound probe | 66.91 (52.26 to 79.63) | 75.05 (62.21 to 86.37) | 98.28 (97.40 to 98.99) &dagger; | 91.89 (89.42 to 94.62) &dagger; |
| RETFound-DINOv2-MEH probe | 67.05 (52.25 to 79.09) | 77.34 (65.16 to 88.18) | 96.00 (94.59 to 97.35) | 88.74 (86.07 to 91.23) |
| RETFound-MAE-CFP probe | 54.99 (37.83 to 68.16) | 59.49 (43.07 to 73.71) | 96.95 (95.73 to 97.97) | 85.31 (82.06 to 88.79) |
| DINOv2-ViT-L probe | 59.25 (43.37 to 71.50) | 73.61 (60.48 to 85.13) | 97.13 (95.88 to 98.16) | 86.73 (83.94 to 89.30) |
| ViT-L-IN21k probe | 53.63 (37.41 to 65.53) | 68.51 (55.18 to 80.32) | 96.98 (95.87 to 98.05) | 88.01 (85.56 to 90.79) |

1. &dagger; is `test_overlap` of the board: FLAIR and UrFound were pretrained on the RFMiD images, test split included, and their probe cards name `tysirai/RFMiD-Cls` among the training data ([retina models](index.md), section 4, item 1). Their RFMiD scores are not those of models that never saw the test images, so from snapshot `2026.2` the two rows are shown and not ranked. The other rows show the overlap as unknown, since their cards name some pretraining data in words.
2. The intervals are those of the boards (1,000 bootstrap resamples, seed 0); they differ slightly from those of `tysirai evaluate` in [retina models](index.md), section 4, which resamples on its own.
3. Rank groups. On `retina-rfmid` and on `retina-rfmid-risk` the four ranked probes share one group. On `retina-idrid` only the ViT-L-IN21k probe is below the first group, and on `retina-idrid-dme` the RETFound-MAE-CFP probe is below the other five. Snapshot `2026.2` uses the test over all pairs of rows ([leaderboards](../../reference/leaderboards.md), section 4, item 13).
4. On the IDRiD boards the RETFound-MAE-CFP probe scores below the DINOv2-ViT-L baseline, which saw no retina image; the test set has 103 images, so the intervals overlap.
5. The notes of each probe card give the chosen C and the test scores.
