# Brain MRI results

The board `brain-figshare` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) ranks the five brain models ([brain MRI](index.md), sections 4 and 5) on `brain/figshare@v1`, fold 1 of Figshare (542 slices of 45 patients). The Space [tysirai/Brain-Leaderboard](https://huggingface.co/spaces/tysirai/Brain-Leaderboard) shows it, and the collection [TysirAI brain](https://huggingface.co/collections/tysirai/tysirai-brain-6b2d7ba950d3a314fea1bd3d) lists the Space, the results, the encoder and the models. The table gives snapshot `2026.1`: balanced accuracy in percent, with its 95% bootstrap interval, from the runs of the models read from the Hub. The results are in [Brain-Figshare-Leaderboard-results](https://huggingface.co/datasets/tysirai/Brain-Figshare-Leaderboard-results).

| Rank | Group | Model | Balanced accuracy |
|---|---|---|---|
| 1 | 1 | ViT-L-IN21k probe | 93.47 (87.94 to 97.21) |
| 2 | 1 | BiomedCLIP probe | 92.86 (88.11 to 96.46) |
| 3 | 2 | RAD-DINO probe | 89.97 (84.62 to 94.10) |
| 4 | 2 | DINOv2-ViT-L probe | 89.10 (82.13 to 93.99) |
| 5 | 3 | BiomedCLIP zero-shot | 59.93 (54.21 to 64.36) |

1. The intervals resample whole patients (1,000 resamples, seed 0), since the slices of a patient are not independent; they are wider than those of `tysirai evaluate` in [brain MRI](index.md), sections 4 and 5, which resamples slices.
2. Rank groups. The ViT-L-IN21k and BiomedCLIP probes form the first group, the RAD-DINO and DINOv2-ViT-L probes the second, the zero-shot model the third.
3. The best probe is a baseline pretrained on natural images (ImageNet-21k), not one of the two encoders pretrained on medical images; the first group holds one of each.
4. `test_overlap` is unknown for every row: the encoders name their pretraining data in words. No patient of fold 1 is in the training folds of the probes.
