# Histopathology results

The boards `histo-crc` and `histo-pcam` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) rank the histopathology models ([histopathology](index.md)), and the Space [tysirai/Histopathology-Leaderboard](https://huggingface.co/spaces/tysirai/Histopathology-Leaderboard) shows them. The table gives snapshot `2026.2` of the CRC board and `2026.3` of the PCam board, ordered by the CRC board: the primary metric in percent, with its 95% bootstrap interval. Snapshot `2026.1` had the four models without gated weights only.

| Model | `histo/crc@v1`, balanced accuracy | `histo/pcam@v1`, accuracy |
|---|---|---|
| Virchow probe | 95.94 (95.43 to 96.45) | 93.02 (89.83 to 95.70) |
| Prov-GigaPath probe | 95.75 (95.20 to 96.26) | 93.58 (90.57 to 95.94) |
| Midnight-12k probe | 95.20 (94.65 to 95.79) | 92.89 (89.31 to 95.66) |
| H-optimus-0 probe | 95.01 (94.47 to 95.57) | 94.19 (91.17 to 96.50) |
| Hibou-B probe | 93.69 (93.02 to 94.33) | 93.46 (90.87 to 95.69) |
| Hibou-L probe | 92.69 (92.02 to 93.36) | 94.56 (91.93 to 96.66) |
| TIAToolbox ResNet-18 | 76.80 (76.04 to 77.60) | 85.65 (80.60 to 89.89) |
| TIAToolbox ResNet-50 | 75.73 (74.93 to 76.48) | 86.47 (82.24 to 90.21) |
| QuiltNet-B-32, zero-shot | 50.74 (49.73 to 51.70) | 64.60 (60.89 to 67.85) |

1. The Midnight README reports 0.967 on CRC and 0.931 on PCam, without stating the metric or the probe.
2. On CRC the TIAToolbox models are tested on stain-normalized patches they were not trained on ([histopathology](index.md), section 4, item 3).
3. On CRC, the intervals of Virchow, Prov-GigaPath, H-optimus-0 and Midnight-12k overlap. On PCam, Hibou-L and H-optimus-0 score highest, and the point estimates of all five gated probes are above Midnight-12k (their intervals overlap its interval).
4. On PCam the intervals resample whole slides from snapshot `2026.3`, since the patches of a slide are not independent. They are 7 to 13 times wider than those of `2026.2`, which resampled patches. The rows are in four groups: Hibou-L and H-optimus-0 (1), Prov-GigaPath, Hibou-B, Virchow and Midnight-12k (2), the two TIAToolbox models (3) and QuiltNet (4). `2026.3` takes the runs made with TysirAI 0.1.4 on one GPU type; four rows differ by one patch. The file names of CRC name no patient, so its intervals still resample patches.
5. The notes of each probe card give the chosen C and the test scores.
