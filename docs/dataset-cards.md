# Dataset cards

Every dataset of a catalog has a card, `card.yaml`. The project hosts no data: a card says
where the data comes from, under which terms, what a sample and its labels are, which splits
exist with their sizes, and which copies of the data are known (variants), with the SHA-256 of
every file. The data scanner recognizes a local copy from its variant.

A catalog is a folder with one sub-folder per dataset, named after the dataset:
`catalog/datasets/IIIT5K-STR/card.yaml` holds `tysirai/IIIT5K-STR`.

## 1. Fields

| Field | Content |
|---|---|
| `card` | Card schema version, `dataset-card/1`. |
| `name`, `version` | Logical name `org/name` and frozen version `v1`, `v2`, ... |
| `title` | Name of the dataset as its authors write it. |
| `tasks` | Tasks the dataset serves, for example `str/recognition`. |
| `lineage` | `paper`, `source` (official page) and `images` (origin of the images, when another collection provides them). `[CITATION NEEDED]` if not checked. |
| `license` | The terms of the data as the official source states them: `name`, `url` (where they were read), `redistribution` and `commercial` (`allowed`, `forbidden` or `unstated`), and `checked` (date). |
| `acquire` | How to obtain the data from its official source: `access` (`open`, `request_form`, `license_agreement`, `credentialed`), `source`, `instructions`. |
| `governance` | `status` (`active`, `deprecated`, `withdrawn`, `restricted`), `access` (`public`, `licensed`, `credentialed`, `local_only`), `allowed_uses` (for example `research`, `no_redistribution`), `personal_data`. |
| `samples` | `id`, the rule of the stable `sample_id` (for example `{split}/{row}`), and `media`, the media names and their data types. |
| `layers` | One entry per kind of label: `level` (`sample`, `instance`, ...), semantic `type` (for example `text.labels`), `scheme` (what was annotated and how), `coverage` (share of samples with the label), `sensitive`. |
| `splits` | One entry per split: `size` (number of samples), `official` (defined by the authors) and an optional `note`. |
| `variants` | Known copies of the data. Each has `host` (kind of host backend), `repo`, `revision`, `format`, `columns` (media and layers to columns), `splits` (the files of each split, in reading order) and `files` (SHA-256 of each file). |
| `notes` | Facts a user should know, such as a fix applied when reading, a quirk of a copy, or terms of the authors: one line each (optional). |

The checks report every problem with its field path. Besides the types and the closed values
above, they require that the name has no version, that each variant lists only splits of the
card and files it hashes, that each file path stays inside the variant, and that the columns of
each variant cover exactly the media and the layers.

`license.redistribution` is what the terms say, not what the hosts of the copies do. A card of
data whose terms do not allow redistribution says `no_redistribution` in
`governance.allowed_uses`, and such data is never copied to the hosts of the project.

## 2. Example

```yaml
card: dataset-card/1
name: tysirai/Toy-STR
version: v1
title: Toy words
tasks:
- str/recognition
lineage:
  paper: '[CITATION NEEDED]'
  source: https://example.org
license:
  name: CC-BY-4.0
  url: https://example.org/terms
  redistribution: allowed
  commercial: allowed
  checked: '2026-12-03'
acquire:
  access: open
  source: https://example.org
governance:
  status: active
  access: public
  allowed_uses:
  - research
samples:
  id: '{split}/{row}'
  media:
    image: image
layers:
  text:
    level: sample
    type: text.labels
    scheme: word transcription, case as written in the source
splits:
  test:
    size: 2
variants:
  hf-mirror:
    host: huggingface
    repo: org/toy
    revision: 0123456789abcdef0123456789abcdef01234567
    format: parquet
    columns:
      image: image
      text: text
    splits:
      test:
      - data/test-00000-of-00001.parquet
    files:
      data/test-00000-of-00001.parquet: '0000000000000000000000000000000000000000000000000000000000000000'
```

## 3. Python

```python
from tysirai.catalog.cards import DatasetCard, load_catalog

card = DatasetCard.load("catalog/datasets/IIIT5K-STR")
cards = load_catalog("catalog/datasets")  # every card, keyed by name; CardError lists all problems
```

## 4. The STR catalog

The cards of `catalog/datasets/` are built by `scripts/str_datasets.py` from
`configs/str/datasets.yaml` (the facts we checked: titles, papers, sources, terms) and from the
Hugging Face mirrors (revision, SHA-256 of every file, rows of every split, counted from the
parquet footers). The script compares each split size with the size the mirror declares and with
the size stated in the configuration; `--check` compares the cards in the catalog with a new
build.

The terms of each dataset are listed in [STR dataset licenses](str-dataset-licenses.md).
