# Eye blink detection

The pack `blink` classifies short video clips of one eye as blink or no blink (task `video/blink/classification`).

## Nodes and graphs

The video nodes and the pack's own nodes (`blink.TDM@1`, `blink.TDM@2`, `blink.TemporalEncoder@1`) are described in [video nodes](../../guides/video.md), Sections 1 to 8. The pack holds nine graphs (`src/tysirai/packs/blink/graphs`): the VideoMAE baseline and its MLP head, the BlinkVideoMAE variants with the temporal difference module and the temporal encoder, and R3D-18. Its recipes train them on clips with validation and checkpoint selection ([training](../../guides/training.md)).

## Datasets and protocols

| Dataset card | Protocols |
|---|---|
| `HUST-LBEW-Blink` | `blink/hust-lbew-10@v1`, `blink/hust-lbew-13@v1`, and the same with AUC (`-auc`) |
| `Epan-EyeBlink2-Blink` | `blink/epan-eyeblink2-10@v1`, `blink/epan-eyeblink2-13@v1`, and the same with AUC (`-auc`) |

The numbers 10 and 13 are the frames per clip. The primary metric is the F1 of the blink class, with the other binary classification metrics ([protocols](../../reference/protocols.md), Section 11).

## Models and board

No blink model is published yet. The pack is parked ([stability](../../reference/stability.md), Section 5): HUST-LBEW is gated and for research only, and Epan-EyeBlink2 is under CC BY-NC 4.0 (#373).
