# Dataset cards

Every dataset of a catalog has a card, `card.yaml`. The project hosts no data, but for PatchCamelyon (CC0): a card says
where the data comes from, under which terms, what a sample and its labels are, which splits
exist with their sizes, and which copies of the data are known (variants), with the SHA-256 of
every file. The data scanner recognizes a local copy from its variant.

A catalog is a folder with one sub-folder per dataset, named after the dataset:
`catalog/datasets/IIIT5K-STR/card.yaml` holds `tysirai/IIIT5K-STR`.

## 1. Fields

| Field | Content |
|---|---|
| `card` | Card schema version, `dataset-card/2`. A `dataset-card/1` card (without manifests) is read as `/2`. |
| `name`, `version` | Logical name `org/name` and frozen version `v1`, `v2`, ... |
| `title` | Name of the dataset as its authors write it. |
| `tasks` | Tasks the dataset serves, for example `str/recognition`. |
| `lineage` | `paper`, `source` (official page) and `images` (origin of the images, when another collection provides them). `[CITATION NEEDED]` if not checked. |
| `license` | The terms of the data as the official source states them: `name`, `url` (where they were read), `redistribution` and `commercial` (`allowed`, `forbidden` or `unstated`), and `checked` (date). |
| `acquire` | How to obtain the data from its official source: `access` (`open`, `request_form`, `license_agreement`, `credentialed`), `source`, `instructions`. |
| `governance` | `status` (`active`, `deprecated`, `withdrawn`, `restricted`), `access` (`public`, `licensed`, `credentialed`, `local_only`), `allowed_uses` (for example `research`, `no_redistribution`), `personal_data`. |
| `samples` | `id`, the rule of the stable `sample_id` (for example `{split}/{row}`), `media`, the media names and their data types, and an optional `cluster`: the `unit` whose samples are not independent (`patient`, `subject`, `slide`, `image`) and a `pattern`, a regular expression searched in the `sample_id` whose first group (or whole match) is the cluster id, for example `([0-9]+)_[0-9]+\.png$` for the patient of an NIH image; when the `sample_id` does not name the unit, the file `clusters.tsv` gives it (Section 8). Board intervals resample whole clusters ([leaderboards](leaderboards.md), Section 4). |
| `layers` | One entry per kind of label: `level` (`sample`, `instance`, ...), semantic `type` (for example `text.labels`), `scheme` (what was annotated and how), `coverage` (share of samples with the label), `sensitive`, and `stored` and `bits` for labels per point (Section 13). |
| `splits` | One entry per split: `size` (number of samples), `official` (defined by the authors) and an optional `note`. |
| `variants` | Known copies of the data. Each has `host` (kind of host backend), `repo`, `revision`, `format` (`parquet`, `image-folder`, `records`), `columns` (media and layers to columns), `splits` (the files of each split, in reading order) and `files` (SHA-256 of each file), or a `manifest` that lists them (Section 5). An optional `maker` writes these files from the official release (Section 9). An optional `without` lists the media and the layers that the copy does not have (Section 11). |
| `notes` | Facts a user should know, such as a fix applied when reading, a quirk of a copy, or terms of the authors: one line each (optional). |

The checks report every problem with its field path. Besides the types and the closed values
above, they require that the name has no version, that each variant lists only splits of the
card and files it hashes, that each file path stays inside the variant, and that the columns of
each variant cover exactly the media and the layers, but for those it is `without`.

`license.redistribution` is what the terms say, not what the hosts of the copies do. A card of
data whose terms do not allow redistribution says `no_redistribution` in
`governance.allowed_uses`, and such data is never copied to the hosts of the project.

## 2. Example

```yaml
card: dataset-card/2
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
`catalog/configs/str/datasets.yaml` (the facts we checked: titles, papers, sources, terms) and from the
Hugging Face mirrors (revision, SHA-256 of every file, rows of every split, counted from the
parquet footers). The script compares each split size with the size the mirror declares and with
the size stated in the configuration; `--check` compares the cards in the catalog with a new
build.

The terms of each dataset are listed in [STR dataset licenses](../packs/str/dataset-licenses.md).

## 5. Manifests

A variant with many files, such as a folder of images, lists them in a manifest next to the
card instead of in the card:

```yaml
variants:
  aligned:
    format: image-folder
    labels: age.utkface
    columns: {image: path, age: age}
    manifest:
      path: manifests/aligned.tsv
      sha256: <SHA-256 of the manifest>
```

The manifest is a TSV file with the header `split`, `path`, `sha256` and one row per file, in
reading order. A file of no split, such as an annotation file, has an empty split.
`DatasetCard.load` checks the manifest against its SHA-256 and reads it into the files and the
splits of the variant, so the scanner and the loaders see the same variant as with files listed
in the card. A manifest holds file names and SHA-256 only, never image content.

`scripts/make_manifest.py` writes the manifest of a local copy and prints its SHA-256. It needs
only the Python standard library, so it runs where the data is:

```bash
python scripts/make_manifest.py ROOT --out aligned.tsv --split all='UTKFace/*.jpg'
```

Run it on a copy of the official release. A copy cropped, resized or renamed by another pipeline
is a variant only when the card states how it was derived, in a note that names the variant;
results on such a variant are labelled with it and are not compared with results on the release.

The labels of a folder of images come from the label reader that the variant names (`labels`),
registered by a pack with `tysirai.data.loaders.register_labels`. The media column is `path`
(the image file); the layer columns are the fields of the reader.

A `records` variant is for data whose samples are not one per file, such as several questions
about one image (SLAKE). The records reader that the variant names (`labels`), registered by a
pack with `tysirai.data.loaders.register_records`, reads the files of a split and gives one row
per sample; a column of images, arrays or scans holds the path of a file of the split, so every
file is checked against the manifest. The number of rows must be the size of the split in
the card. The rule of the `sample_id` is `{split}/{row}`, or it names columns of the rows
(`{drive}/{frame}`); an id that is empty or given twice stops the run. The medical VQA pack gives `medvqa.slake`.

## 6. The age catalog

The age cards (`*-Age`) were written from the official sources read on 2026-12-05; the terms are
listed in [Age dataset licenses](../packs/age/dataset-licenses.md). Split sizes come from the authors or
from the official split files; a count from another source is said in the note of the split.

The age pack reads the labels and the splits from pinned public files (`tysirai.packs.age.labels`):
the split files of Paplham and Franc (CVPR 2024) for AgeDB, CACD, APPA-REAL, FG-NET and UTKFace,
and the CSV files of IMDB-Clean. AgeDB and UTKFace have their 10 folders as splits (`folder0` to
`folder9`), CACD their `train`, `valid` and `test` folders.

The split file of APPA-REAL has the apparent age only, rounded to a year, with the population
standard deviation of the votes. The real age comes from the copy: the files `gt_avg_<split>.csv`
of the release, and the extended annotations (gender, race, makeup, time, happiness) from the
files `allcategories_<split>.csv` of their separate archive, anywhere under the root of the copy.
Each file is checked against the SHA-256 of the official one. Without these files the real age is
empty. The apparent age stays that of the split file, so the
results of `age/appa-real@v1` do not change.

The split of each image of a copy is written by the pack, then given to the manifest script:

```bash
python -m tysirai.packs.age.labels AgeDB > agedb-splits.tsv
python scripts/make_manifest.py ROOT --out agedb.tsv --assign agedb-splits.tsv
```

A derived copy that only its owner holds is declared in a private catalog (a catalog folder of
the configuration, read before the core catalog): a copy of the card with the variant, its
manifest and its notes. The maintainer's results labelled `crops-2021` on AgeDB, CACD, FG-NET
and UTKFace were made this way, on face crops following the protocol of Bekhouche et al. (Expert
Systems with Applications 80, 297-310, 2017); the public cards say so in a note. The crops and
their manifests are not distributed.

## 7. Evidence of the terms

The page of a dataset can change or disappear. An optional `evidence.yaml` beside the card records
what was read:

```yaml
evidence: evidence/1
card: tysirai/PatchCamelyon@v1
licenses:
  - of: data                # data for a dataset; code, weights or training_data for a model
    kind: license_file      # license_file, web_page, agreement or email
    url: https://raw.githubusercontent.com/basveeling/pcam/521af5fc74c20cc6df83974f20abb1d394797612/README.md
    checked: 2026-12-27     # the date it was read
    sha256: ...             # of the saved copy
```

1. It is a separate file, since the hash of a card is in the id of every run: adding evidence changes
   no run id.
2. The copy is not published, because it can be under copyright or hold personal data. The
   maintainers keep it in a private folder, named by its SHA-256.
3. `python scripts/license_evidence.py save ADDRESS --to FOLDER --of data --kind web_page` saves the
   copy and prints the entry. It refuses a folder inside a git repository. A person reads the text
   and decides the license.
4. `python scripts/license_evidence.py verify` downloads the addresses again and says for each one
   whether it is the same, changed, missing or not reached. A changed page must be read again; it is an
   error only for a license file at a full commit SHA.

## 8. Clusters that the sample id does not name

The `sample_id` of a parquet or records copy is a row number (`test/17`), so no pattern finds the
slide or the image of the sample. An optional `clusters.tsv` beside the card lists it: a header with
`sample_id` and the unit, then one row per sample.

```text
sample_id	slide
test/0	camelyon16_test_032
test/1	camelyon16_test_029
```

1. It is a separate file, since the hash of a card is in the id of every run: runs made before and
   after it was added stay on one board.
2. It lists every sample of the splits that a board resamples; a build stops at a sample that is not
   listed. The other splits can be left out.
3. A card has `samples.cluster` or `clusters.tsv`, not both.

## 9. Makers

Some datasets are released in a form that the loaders do not read, for example an archive of raw
records. The variant then names a maker, which writes its files from the official release:

```yaml
variants:
  release:
    format: image-folder
    labels: cifar.name
    columns: {image: path, label: label}
    manifest: {path: manifests/release.tsv, sha256: <SHA-256 of the manifest>}
    maker:
      name: cifar.binary
      settings:
        archive: cifar-10-binary.tar.gz
        parts: [data_batch_1.bin, ..., test_batch.bin]   # in the order of the samples
      sources:
        cifar-10-binary.tar.gz: <SHA-256 of the official file>
```

1. It is optional. A dataset that loads in its official form has none.
2. The maker is a function that TysirAI or a pack registers with
   `tysirai.data.makers.register_maker`. A card names it and never carries code.
3. The user downloads the official files, under their terms. A maker downloads nothing. The files
   are checked against `sources` before they are read.
4. A maker writes the same bytes on every machine, so its files are checked against the SHA-256 of
   the variant like any other copy. It writes raw pixels or copies files; the output of a compressor
   changes with its version.
5. A `sample_id` names one sample, so the samples come in the same order as in the other variants of
   the card. A variant in another order belongs to a new version of the card.
6. It starts from the official release, not from a copy of another pipeline, and it does not crop
   faces, which is a node of the graph.

```bash
tysirai data make org/name@v1 --from downloads --out data/name
```

```python
from tysirai.data.makers import make_variant  # the same in Python

make_variant("org/name@v1", "release", source="downloads", out="data/name")
```

`--variant` names the variant when several have a maker. The folder `out` must be new. The copy is added to the local registry, and nothing is left in `out`
after an error. A card without a maker keeps the hash that it had before the field existed, so the
ids of its runs do not change.

## 10. Names

A card has the name of its dataset, without a task or a domain: `UTKFace`, not `UTKFace-Age`.

1. Same samples, same card. Each kind of label is a layer of the card (age, gender, ethnicity) and
   each sensor is a medium with its own name (`camera_front`, `lidar`). The protocol or the recipe
   chooses the layers and the media.
2. A dataset does not belong to one task: several protocols, of different tasks, can name the same
   card. `retina/rfmid@v1` (multi-label) and `retina/rfmid-risk@v1` (multiclass) both use
   `tysirai/RFMiD@v1`. The `tasks` of a card say what it is known to serve and limit nothing.
   `tysirai search RFMiD --kind dataset` gives the protocols of the dataset and the boards that rank
   on each. The list is made from the protocol files; a card does not name its protocols.
3. Other samples are another card, for example the word crops of a photo dataset.
4. A new kind of label is a new version of the card. The splits and the sample ids stay the same.

`names.yaml`, at the root of the catalog, keeps what the cards cannot say about each other:

```yaml
names: names/1
renamed:                             # old name: the name of the card
  org/Faces-Age: org/Faces
same_samples:                        # versions of a card that differ in their labels only
  org/Faces: [[v1, v2]]
derived_from:                        # other samples, made from those of these datasets
  org/Faces-Crops: [org/Faces]
```

An old name still finds its card, in the code, the command line and the recipes. A local copy that
was scanned under the old name is found too, and a run made under it stays on its boards. The file
is optional, and it is separate because the hash of a card is in the id of every run.

## 11. Copies with a part of the dataset

A card describes the whole dataset, but a large one is often downloaded in parts. A copy that has
only some of the sensors or labels says what it is `without`:

```yaml
variants:
  lidar-only:
    format: records
    labels: drive.scans
    columns: {lidar: lidar, boxes: boxes}
    without: [camera_left, camera_right]
    manifest: {path: manifests/lidar-only.tsv, sha256: <SHA-256 of the manifest>}
```

1. A field that has no column and is not in `without` is still an error, so a forgotten column is
   found. A copy has at least one of the media.
2. An evaluation or a training takes a local copy that has the media and the layers it reads. When
   there is none, it stops before the model runs and names the missing fields and the variants that
   have them.
3. Two partial copies are not joined.
4. A card without this field keeps the hash that it had, so the ids of its runs do not change.
   TysirAI 0.1.7 and older refuse a card that has it.

## 12. Numeric arrays

A medium of type `array` holds numbers that are not an 8-bit image: a depth map, a spectrogram, a
latent. `samples.arrays` describes it, so that every command reads the same values:

```yaml
samples:
  id: "{path}"
  media: {depth: array}
  arrays:
    depth: {shape: [1, null, null], stored: uint16, scale: 0.001, unit: m, missing: 0}
```

| Field | Content |
|---|---|
| `shape` | The size of each axis, `null` for an axis whose size differs between samples. |
| `stored` | The type of the stored values: `uint8` to `uint32`, `int8` to `int32`, `float16` to `float64`. |
| `scale` | Factor from a stored value to `unit` (default 1). |
| `unit` | Unit of the scaled values (optional). |
| `missing` | The stored value that means "no value", or `nan` (optional). |

1. A cell is an `.npy` file (an `image-folder` variant, one file per sample, opened
   memory-mapped), the nested list of a `parquet` column, or a file that a `records` reader names.
   A `.bin` file has the values only, little endian; at most one axis of its `shape` is `null`.
2. `tysirai train` and `tysirai evaluate` give the model the same float32 tensor: the stored
   shape, times `scale`. The input of the graph has the type `tensor`.
3. A missing cell keeps its stored value: it is not scaled and not filled. The graph decides what
   to do with it.
4. An array whose type or shape is not the one of the card, or with a value that is not finite and
   not declared missing, stops the run and is named.
5. `tysirai train` writes the unit and the missing value of its data into `training.json`
   (`arrays`). An evaluation on a card with another unit or another missing value is refused, and
   so is a probe on such a model. `stored` and `scale` may differ. When one of the two cards does
   not say it, or the model has no such record, the evaluation runs and says so.
6. A unit is compared as it is written, so use one spelling: `m`, `mm`, `cm`, `m/s`, `deg`,
   `rad`, `dB`, `Hz`, `s`.
7. TysirAI 0.1.8 and older refuse a card with `arrays`.

## 13. Lidar scans

A medium of type `point-cloud` is an array with one row per point. `fields` names the values of a
point in order, each with its unit or `null`:

```yaml
samples:
  id: "{drive}/{frame}"
  media: {velodyne: point-cloud}
  arrays:
    velodyne: {shape: [null, 4], stored: float32, fields: {x: m, y: m, z: m, reflectance: null}}
layers:
  semantic: {level: point, type: seg.mask, scheme: class of each point, stored: uint32}
```

1. The number of fields is the last size of `shape`. The entry in `arrays` is required when a
   variant has a column for the scans.
2. A scan is a `.bin` file, as in KITTI (4 values per point) and nuScenes (5 values), or an `.npy`
   file. A file whose size is not a whole number of points stops the run and is named.
3. The model gets a float32 tensor `(N, F)` per scan. Scans of different sizes are given as a list,
   without padding, to a node that declares the port in `ragged`. Range images and voxels are nodes.
4. A run that reads the scans of a split in which some samples have none stops and gives their
   number. It does not leave them out, since the score would be of another set.
5. `stored` in a layer of the level `point` is the type of the labels in a file beside the scan
   (`.label`, `.bin` or `.npy`), one label per point. `tysirai.data.arrays.read_point_labels` gives
   the points and their labels, and refuses a label file of another length. No metric reads labels
   per point yet.
6. `bits` gives the first and the last bit of a label, from the lowest bit 0, when one stored value
   holds several labels. It needs an unsigned `stored`. SemanticKITTI has the class in the lower 16
   bits and the instance in the upper 16 bits of a uint32: two layers with `bits: [0, 15]` and
   `bits: [16, 31]`. Such layers can share a column of a `records` variant, if their bits do not
   overlap. Give the bits of the layer to `read_point_labels`.
7. TysirAI 0.1.8 and older refuse a card with these fields.

### The sensor

`sensor` in the entry of a scan describes the lidar. The nodes `lidar.ToRangeImage@1` and
`lidar.FromRangeImage@1` read it to convert scans to range images and back
([lidar scans](../guides/lidar.md)). It is optional, and a card without it does not change.

```yaml
arrays:
  lidar_top:
    shape: [null, 5]
    stored: float32
    fields: {x: m, y: m, z: m, intensity: null, ring: null}
    sensor:
      beams: [10.67, -10, -30.67]
      rows: {field: ring}
      columns: 1085
      azimuth: [180, -180]
      range: [1, 70]
```

| Key | Required | Meaning |
|---|---|---|
| `beams` | yes | The angle of each beam above the horizontal plane of the sensor, in degrees: a list in any order, or `{min: -90, max: 30, count: 200}` for even steps. `min` and `max` are the outer borders of the lowest and the highest row: beam `i` is at `min + (i + 0.5) / count * (max - min)`. |
| `rows` | for points | How a point gets its beam: `{field: NAME}`, where the value of the field is the position in `beams`, from 0, or `nearest`, the beam with the nearest angle. |
| `columns` | yes | The number of columns of an image. A node can use another number. |
| `azimuth` | yes | The angle at the left and at the right edge of the image, in degrees, from the x axis to the y axis of the sensor. `[180, -180]` is a full turn, clockwise from above, with the x axis in the middle. |
| `range` | yes | The smallest and the largest distance in metres. |
| `heights` | no | How far above the origin of the sensor each beam starts, in metres, one number per beam. |
| `pose` | no | 3 x 4 matrix, row by row, from the sensor to the frame of the points. Without it the points are in the frame of the sensor. |
| `per_sample` | no | The keys that each sample gives itself, to the column that has them: `{beams: COLUMN, azimuth: COLUMN, pose: COLUMN}`. Possible for `beams`, `heights`, `azimuth`, `range` and `pose`. |

1. A scan of points has the fields `x`, `y` and `z` in `m`. The sensor can also describe a stored
   range image, a medium of type `array` with the field `range` in `m` and the last axes rows,
   columns and fields. It has no `rows`, and the number of beams and columns must be that of the
   shape, where the shape gives it.
2. A key is given in the card or in `per_sample`, not in both. `load_dataset` gives the columns of
   `per_sample` beside the fields of the card; a run that reads the scans stops when a sample has
   no value.
3. State the source of the values in the notes of the card, and whether they are nominal, from a
   manual, or measured.
4. A model that converts scans keeps the sensor of its training in its nodes and in
   `training.json`. A training or an evaluation on a card with other `beams`, `heights`, `rows` or
   `pose`, or without a `sensor`, is refused. The columns, the azimuth and the range can differ: they choose the part and
   the size of the image.
