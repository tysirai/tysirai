# Retina results

The boards `retina-idrid`, `retina-idrid-dme`, `retina-rfmid-risk` and `retina-rfmid` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) rank the linear probes of the retina encoders ([retina models](index.md), section 4), one protocol each. The Space [tysirai/Retina-Leaderboard](https://huggingface.co/spaces/tysirai/Retina-Leaderboard) shows them, and the collection [TysirAI retina](https://huggingface.co/collections/tysirai/tysirai-retina-6b2c03995fb7ec60a6f6959e) lists the Space, the results, the encoders and the probes. The table gives snapshot `2026.3` of `retina-idrid`, `retina-rfmid-risk` and `retina-rfmid`, and `2026.2` of `retina-idrid-dme`, which have the scores and ranks of the snapshots before them and add the input size of each encoder: the primary metric in percent, with its 95% bootstrap interval, from the runs of the probes read from the Hub. The results are in [Retina-IDRiD-DR](https://huggingface.co/datasets/tysirai/Retina-IDRiD-DR-Leaderboard-results), [Retina-IDRiD-DME](https://huggingface.co/datasets/tysirai/Retina-IDRiD-DME-Leaderboard-results), [Retina-RFMiD-Risk](https://huggingface.co/datasets/tysirai/Retina-RFMiD-Risk-Leaderboard-results) and [Retina-RFMiD](https://huggingface.co/datasets/tysirai/Retina-RFMiD-Leaderboard-results) (`-Leaderboard-results`).

| Model | Input | `retina/idrid-dr@v1`, quadratic kappa | `retina/idrid-dme@v1`, quadratic kappa | `retina/rfmid-risk@v1`, AUROC | `retina/rfmid@v1`, mean AUROC |
|---|---|---|---|---|---|
| FLAIR probe | 512, full frame | 77.39 (65.46 to 86.44) | 75.28 (63.19 to 86.28) | 97.98 (96.98 to 98.81) &dagger; | 89.61 (87.15 to 91.97) &dagger; |
| UrFound probe | 224, center crop | 66.91 (52.26 to 79.63) | 75.05 (62.21 to 86.37) | 98.28 (97.40 to 98.99) &dagger; | 91.89 (89.42 to 94.62) &dagger; |
| RETFound-DINOv2-MEH probe | 224, center crop | 67.05 (52.25 to 79.09) | 77.34 (65.16 to 88.18) | 96.00 (94.59 to 97.35) | 88.74 (86.07 to 91.23) |
| RETFound-MAE-CFP probe | 224, center crop | 54.99 (37.83 to 68.16) | 59.49 (43.07 to 73.71) | 96.95 (95.73 to 97.97) | 85.31 (82.06 to 88.79) |
| DINOv2-ViT-L probe | 224, center crop | 59.25 (43.37 to 71.50) | 73.61 (60.48 to 85.13) | 97.13 (95.88 to 98.16) | 86.73 (83.94 to 89.30) |
| ViT-L-IN21k probe | 224, center crop | 53.63 (37.41 to 65.53) | 68.51 (55.18 to 80.32) | 96.98 (95.87 to 98.05) | 88.01 (85.56 to 90.79) |

1. &dagger; is `test_overlap` of the board: FLAIR and UrFound were pretrained on the RFMiD images, test split included, and their probe cards name `tysirai/RFMiD` among the training data ([retina models](index.md), section 4, item 1). Their RFMiD scores are not those of models that never saw the test images, so from snapshot `2026.2` the two rows are shown and not ranked. The other rows show the overlap as unknown, since their cards name some pretraining data in words.
2. The intervals are those of the boards (1,000 bootstrap resamples, seed 0); they differ slightly from those of `tysirai evaluate` in [retina models](index.md), section 4, which resamples on its own.
3. Rank groups. On `retina-rfmid` and on `retina-rfmid-risk` the four ranked probes share one group. On `retina-idrid` only the ViT-L-IN21k probe is below the first group, and on `retina-idrid-dme` the RETFound-MAE-CFP probe is below the other five. The snapshots from `2026.2` use the test over all pairs of rows ([leaderboards](../../reference/leaderboards.md), section 4, item 13).
4. On the IDRiD boards the RETFound-MAE-CFP probe scores below the DINOv2-ViT-L baseline, which saw no retina image; the test set has 103 images, so the intervals overlap.
5. The notes of each probe card give the chosen C and the test scores.

## Input size

FLAIR reads the full frame at 512 x 512 pixels. The other five encoders read a center crop of 224 x 224 after a resize to 256. To see what this difference does, the probes were fitted again with other inputs (#789), with the same recipes, on an NVIDIA L4. The table gives the score in percent and, in brackets, the 95% interval of the difference from the first row of the same encoder (paired bootstrap over the test images).

| Encoder | Input | IDRiD DR, quadratic kappa | IDRiD DME, quadratic kappa | RFMiD risk, AUROC | RFMiD 28 labels, mean AUROC |
|---|---|---|---|---|---|
| FLAIR | 512, full frame (board) | 77.39 | 75.28 | 97.98 | 89.61 |
| FLAIR | 512, center crop | 68.16 (-23.44 to +4.34) | 73.68 (-8.87 to +6.26) | 96.51 (-2.70 to -0.46) | 86.84 (-5.21 to -0.06) |
| FLAIR | 224, full frame | 50.53 (-46.29 to -6.05) | 56.08 (-32.76 to -6.81) | 94.99 (-4.69 to -1.47) | 79.45 (-12.75 to -7.36) |
| FLAIR | 224, center crop | 43.42 (-52.21 to -17.01) | 68.39 (-15.78 to +0.93) | 96.51 (-2.67 to -0.40) | 86.28 (-5.45 to -0.77) |
| DINOv2-ViT-L | 224, center crop (board) | 59.25 | 73.61 | 97.13 | 86.73 |
| DINOv2-ViT-L | 448, center crop | 62.97 (-5.55 to +13.29) | 78.59 (-5.36 to +15.89) | 97.16 (-0.57 to +0.63) | 86.06 (-2.89 to +1.11) |

1. FLAIR scores lower with every smaller or cropped input. With the full frame at 224 the interval excludes zero on the four protocols. It was made for 512 pixels, so a part of the loss may come from an input size it does not know.
2. The crop alone (512) gives a small loss on RFMiD, whose intervals exclude zero, and none that the 103 images of IDRiD can show.
3. Four times the pixels give DINOv2-ViT-L no gain that these test sets can show. The other four encoders were not tested with a larger input.
4. FLAIR was pretrained on the RFMiD images, test split included (note 1 above), so its RFMiD rows are not those of a model that never saw the test images.
5. These runs are a control. They are not on the boards, and the encoders keep the input of their authors.
