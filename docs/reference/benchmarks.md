# Benchmarks

A dataset can be split in many ways: the official parts of its authors, the split files of one
paper, or a rule such as leave-one-person-out. Each way is a **benchmark**: a versioned and
cited file of the catalog, `benchmarks/<domain>/<name>-<version>.yaml`, named
`<domain>/<name>@<version>`, separate from the dataset card. Anyone can add a benchmark without
changing the card.

```python
from tysirai.catalog.benchmarks import load_benchmark

benchmark = load_benchmark("isic/isic2016-split80@v1")
benchmark.part("test")  # an official split of the card: official='test'
benchmark.file_ids(
    benchmark.part("train")
)  # the sample ids of a file part, checked against its SHA-256
```

## 1. Fields (`benchmark/1`)

| Field | Content |
|---|---|
| `name`, `version` | `<domain>/<name>` and `v1`, `v2`, ...; changing a sample gives a new version. |
| `title` | Description, in one line. |
| `dataset` | The card, with a pinned version: `tysirai/ISIC-2018-Task1-2@v1`. |
| `defined_by` | Who defined the split: a citation, or `[CITATION NEEDED]`. |
| `kind` | `official` (every part is an official split of the card) or `file` (at least one part is a file of sample ids). |
| `folds` | One or more folds (one for a fixed split, 5 for a 5-fold split); each has `parts`. |
| `parts` | Named parts (`train`, `val`, `test`). A part is `official: <split of the card>` or `file: <path>` with its `sha256`, and its `size`. A file holds one sample id per line, relative to the folder of the benchmark file. |
| `notes` | Facts a reader should know, one line each. |

```yaml
benchmark: benchmark/1
name: isic/isic2016-split80
version: v1
title: ISIC 2016, 80/20 split of the training images, official test set
dataset: tysirai/ISIC-2016@v1
defined_by: '[CITATION NEEDED]'
kind: file
folds:
  - parts:
      train: {file: splits/isic2016-split80/train.txt, sha256: <sha256>, size: 720}
      val: {file: splits/isic2016-split80/val.txt, sha256: <sha256>, size: 180}
      test: {official: test, size: 379}
```

Rules that generate folds (`leave_one_subject_out`, `subject_exclusive` with a seed) come with
protocols that train one model per fold.

## 2. Protocols

A dataset entry of a protocol can name the benchmark that defines its scored samples
(`benchmark: isic/isic2018-official@v1`). The `test` part of its fold 0 must then be the
official split that the entry reads; `Protocol.check_datasets` reports it otherwise.

## 3. Training data of a model

A model card names the benchmark, part and fold it was trained on, in `lineage.training_data`:

```yaml
lineage:
  training_data:
    - {dataset: tysirai/ISIC-2018-Task1-2, version: v1, benchmark: isic/isic2018-official@v1, part: train}
```

The evaluator refuses a run in which a tested sample is in that part: for an official part,
when the protocol reads that split; for a file part, when a tested sample id is in the file.

The folds of a dataset card of the format 3 (`benchmark/2`, for example
`age/utkface-5splits@v2`) are named in the same way, with `fold: 1` for the second one. Their
samples are compared by the codes of the list of the card.
