# Skin lesion segmentation

The pack `seg` scores binary segmentation masks of skin lesions on the ISIC releases of 2016, 2017 and 2018.

## Datasets, benchmarks and protocols

| Protocol | Dataset card | Benchmark |
|---|---|---|
| `seg/isic2016@v1` | `ISIC-2016-Seg` | `isic/isic2016-official@v1` |
| `seg/isic2017@v1` | `ISIC-2017-Seg` | `isic/isic2017-official@v1` |
| `seg/isic2018@v1` | `ISIC-2018-Seg` | `isic/isic2018-official@v1` |

The label reader `seg.isic` finds the ground-truth mask of each image, `<image name>_segmentation.png`, anywhere in the copy, and the evaluator checks each mask against the SHA-256 of the card. The benchmarks name the official parts of each release ([benchmarks](../../reference/benchmarks.md)); the metrics are those of [protocols](../../reference/protocols.md), Section 9.

## Models and board

No segmentation model is published yet. The pack is parked ([stability](../../reference/stability.md), Section 5): the models and the board wait for their authors.
