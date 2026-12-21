# Histopathology results

The boards `histo-crc` and `histo-pcam` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) rank the histopathology models ([histopathology](index.md)), and the Space [tysirai/Histopathology-Leaderboard](https://huggingface.co/spaces/tysirai/Histopathology-Leaderboard) shows them. The table gives snapshot `2026.2`, ordered by the CRC board: the primary metric in percent, with its 95% bootstrap interval. Snapshot `2026.1` had the four models without gated weights only.

| Model | `histo/crc@v1`, balanced accuracy | `histo/pcam@v1`, accuracy |
|---|---|---|
| Virchow probe | 95.94 (95.43 to 96.45) | 93.02 (92.75 to 93.29) |
| Prov-GigaPath probe | 95.75 (95.20 to 96.26) | 93.58 (93.30 to 93.82) |
| Midnight-12k probe | 95.20 (94.65 to 95.79) | 92.89 (92.63 to 93.17) |
| H-optimus-0 probe | 95.01 (94.47 to 95.57) | 94.19 (93.95 to 94.45) |
| Hibou-B probe | 93.69 (93.02 to 94.33) | 93.46 (93.22 to 93.71) |
| Hibou-L probe | 92.69 (92.02 to 93.36) | 94.56 (94.31 to 94.81) |
| TIAToolbox ResNet-18 | 76.80 (76.04 to 77.60) | 85.66 (85.33 to 86.05) |
| TIAToolbox ResNet-50 | 75.73 (74.93 to 76.48) | 86.47 (86.12 to 86.84) |
| QuiltNet-B-32, zero-shot | 50.74 (49.73 to 51.70) | 64.61 (64.12 to 65.10) |

1. The Midnight README reports 0.967 on CRC and 0.931 on PCam, without stating the metric or the probe.
2. On CRC the TIAToolbox models are tested on stain-normalized patches they were not trained on ([histopathology](index.md), section 4, item 3).
3. On CRC, the intervals of Virchow, Prov-GigaPath, H-optimus-0 and Midnight-12k overlap. On PCam, Hibou-L and H-optimus-0 score highest, and the point estimates of all five gated probes are above Midnight-12k (the interval of Virchow overlaps it).
4. The notes of each probe card give the chosen C and the test scores.
