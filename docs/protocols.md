# Protocols

A protocol fixes every choice that changes a number: the datasets and their splits, the labels,
the preprocessing, the normalization, the metrics and the averages. It is a versioned file of a
pack, `packs/<pack>/protocols/<name>-<version>.yaml`, named `<pack>/<name>@<version>`. A run
records the protocol it used, and any change of a choice is a new version.

```python
from tysirai.eval.protocol import load_protocol

protocol = load_protocol("str/benchmark@v1")
protocol.check_datasets()  # [] when every card, split, target and media exists
```

## 1. Fields (`protocol/1`)

| Field | Content |
|---|---|
| `name`, `version` | `<pack>/<name>` and `v1`, `v2`, ... |
| `title`, `task` | Description and task, for example `str/recognition`. |
| `inputs` | Model input to the media of the dataset that feeds it: `{images: image}`. |
| `target` | Layer of the dataset that holds the label: `text`. |
| `prediction` | Output of the model that is scored: `text:labels`. |
| `preprocessing` | What happens to the data before the model, in one line. |
| `normalization` | `lowercase` and `keep` (the characters kept, as a regular expression class), applied to predictions and labels. |
| `metrics`, `primary` | Metrics computed (`word_accuracy`, `one_minus_ned`) and the one used for ranking. |
| `groups` | Groups of datasets, in table order; `average: false` reports a group without an average. |
| `datasets` | In table order: `name` (column), `dataset` (card with a pinned version), `split`, `group`, and `label_map` (labels replaced before scoring). |
| `notes` | Facts a reader of the results should know, one line each. |

## 2. Metrics

Both metrics are computed on the normalized prediction and label.

1. **Word accuracy:** the share of samples whose normalized prediction equals the normalized
   label.
2. **1 - NED:** per sample, `1 - d / max(len(prediction), len(label))`, with `d` the
   Levenshtein distance (insertions, deletions and substitutions cost 1); two empty strings give
   1, one empty string gives 0. The score of a dataset is the mean over its samples.

The average of a group is the unweighted mean over its datasets, as in the DTR study;
`<metric>_weighted` gives the mean weighted by the number of samples. Both are fractions in
[0, 1].

The values are equal to those of the DTR study (`alnum` and `ned` of its `scripts/paper_data.py`)
on 48 fixed pairs, in `tests/fixtures/str/metrics.json`, made by `scripts/str_metrics_reference.py`.

## 3. `str/benchmark@v1`

The 18 test sets of the DTR study, with lowercase `[a-z0-9]` normalization:

| Group | Datasets (table order) | Average |
|---|---|---|
| Classic suite | IIIT5K, SVT, IC03, IC13, IC15, SVTP, CUTE80 | yes |
| Harder real-world sets | SVHN, COCO-Text-V2 (valid split), TextZoom | yes |
| Union14M-Benchmark | curve, multi-oriented, artistic, contextless, salient, multi-words, incomplete | yes |
| Union14M-Benchmark, repository split | incomplete-ori | no |

1. SVHN labels the digit 0 as "10"; `label_map` maps it to "0" before scoring.
2. The original labels are used for every dataset.
3. The images are given as stored, decoded as RGB; the processor node of each model converts and
   resizes them.
