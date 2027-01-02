# Dataset cards

Every dataset of a catalog has a card, `card.yaml`. The project hosts no data, but for PatchCamelyon (CC0): a card says
where the data comes from, under which terms, what a sample and its labels are, which splits
exist with their sizes, and which copies of the data are known (variants), with the SHA-256 of
every file. The data scanner recognizes a local copy from its variant.

A catalog is a folder with one sub-folder per dataset, named after the dataset:
`catalog/datasets/IIIT5K-STR/card.yaml` holds `tysirai/IIIT5K-STR`. The sub-folder has the
latest version. An earlier version stays in a folder with its name, together with its lists:
`catalog/datasets/UTKFace/v1/card.yaml` holds `tysirai/UTKFace@v1`, so old protocols and runs
still find it. A name without a version gives the latest one.

## 1. Fields

| Field | Content |
|---|---|
| `card` | Card schema version, `dataset-card/2`. A `dataset-card/1` card (without manifests) is read as `/2`. A `dataset-card/3` card describes its copy in another way (Section 15). |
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
4. When the lists of a card name the samples of each split, `tysirai.catalog.groups` finds the groups
   that are in two splits, without the data. A card whose file names are hidden cannot answer;
   `tysirai data audit` gives the same numbers on a local copy.

### 8.1 Samples that are removed

When a person takes back the consent, or a file is wrong, an optional `removed.tsv` beside the card
leaves these samples out, without a new version of the card:

```text
sample	reason	version
3f9a0c2be1d47705	withdrawn	1
81c2e07754ab09d3	error	2
```

1. `sample` is the code of the file for a card of the format 3, and the `sample_id` for others.
2. `reason` is `withdrawn`, `duplicate` or `error`. The list is public: write there no name, no date
   and nothing else that can tell who asked. For a person with several samples, list each sample.
3. `version` counts the changes of the list from 1. A change adds rows with the next number.
4. A removed sample is in no split, fold, protocol or part. A warning says how many are left out. The
   sizes in the card stay those of the release.
5. A run whose test samples are concerned records `removed`, the version of the list and the number
   of samples, and gets another id than a run made before. `compare` refuses the two, since their
   samples differ. The other runs keep their id. `training.json` of a trained model has the version.
6. For a card of the format 3, a copy without the removed files can still be read, so they can be
   deleted from the disk. For other cards, the files of the split must be complete.
7. The code and the size of the file stay in the list of the card. When a readable file name itself
   must go, the card needs a new version.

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
3. A missing cell keeps its stored value: it is not scaled and not filled. The node
   `array.Prepare@1` fills it ([training](../guides/training.md), section 8). `tysirai train` and
   its `--check` warn when the graph has no such node with the missing value of the card.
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

## 14. Download and extract the archives

Two commands work for every dataset whose card folder describes the archives. Each shows its plan
first and changes nothing without `--yes`.

```bash
tysirai data download org/name@v2 --to downloads                    # what is missing, its size, the license
tysirai data download org/name@v2 --to downloads --yes
tysirai data extract org/name@v2 --from downloads --to data/name --yes
tysirai data scan data/name
```

The card gives the address, size and SHA-256 of each archive:

```yaml
files:
  archives:
    part1.tar.gz: {url: https://example.org/part1.tar.gz, size: 873860912, sha256: 257a...}
```

`files.yaml`, beside the card, says where the files go:

```yaml
files: files/1
card: org/name@v2
archives:
  - {name: "part{n}.tar.gz", use: extract}
  - {name: "{day}_labels.zip", use: extract, into: "labels/{day}", flat: true}
  - {name: "raw_*.zip", use: keep}
```

| Field | Content |
|---|---|
| `name` | The file name. A `{part}` is made of digits, `_` and `-`; `*` is anything. The first entry that fits is used. |
| `use` | `extract`; `copy` for a single file that is no archive, such as a table; or `keep` for an archive that stays packed. |
| `into` | Folder for the content; it can use the parts of the name. |
| `strip` | First folder inside the archive that is left out. |
| `flat` | `true`: only the file names count, the folders inside the archive are left out. |
| `only` | `listed`: only the files that the list of the card names, for a dataset that uses a part of a larger release; the names must be readable. `tree`: only the files with a place in the folder tree, which leaves out what a computer added to the archive, such as `__MACOSX`. |

1. No file is replaced or deleted. A file with another content stops the command.
2. A download gets its name only when its SHA-256 is that of the card. A second call continues
   after a stop, for both commands.
3. A path outside the folder, a link in an archive, and two archives with the same file are refused.
4. An extracted file that is already there is compared by its size; `tysirai data scan` checks the
   content.
5. An archive behind a form or an account, or whose link is gone, has no `url`: only its size and
   SHA-256. The download names it as missing. Get it by hand; the extraction works the same.
   When the authors cut one archive into pieces, `url` is the list of the pieces in their order.
   The download joins them; the name, the size and the SHA-256 are those of the whole archive.
6. A card can name `alternatives`: data from somebody other than the authors, such as a copy of
   files that the official page no longer has. TysirAI never uses one in place of the official
   files; `tysirai data download NAME --alternative cropped --to FOLDER` asks for it. Each has
   `what`, `url`, `by`, `same_as_official` (`true`, `false` or `unknown`) and `checked` (date),
   and can have `revision`, `replaces`, `differs`, `license_note` and `archives`, in the form
   above. Its archives are extracted as they are, or by the entry of `files.yaml` with exactly
   their name. The section is not in the hash of the card.
7. `--only 'wiki*'` takes only the archives of this name, for both commands; repeat it for several.
   A split is ready as soon as all its files are there.
8. Windows cannot write some characters in a file name. There, a colon is written as `%3A`, and the
   scan and the loader read it back, so the sample ids are the same on every system.
9. The cards of `tysirai/catalog` have no `files` section yet. Until then, give a card folder:
   `file://PATH`.

## 15. Cards of the format 3

A card of the format `dataset-card/3` has only what the authors released, so a dataset with no
official split has one split, and the splits of others are benchmark files. Its `format` is
`image-folder`, one image per sample, or `parquet`, one row per sample with the names of the fields
as columns (`tysirai data init` writes these).

```yaml
card: dataset-card/3
layers:
  age: {type: age.real, scheme: years, range: [1, 116]}
  gender: {type: face.gender, scheme: second field of the name, values: {'0': male, '1': female}}
splits:
  all: {size: 24108}
files:                                # one copy, in place of variants
  format: image-folder
  tree: files.yaml
  list: manifests/release.tsv.gz
  names: hidden                       # or readable
  hidden_because: personal data
sha256:                               # the files beside the card that belong to this version
  files.yaml: a65a...
  manifests/release.tsv.gz: 1738...
```

1. `files.yaml` has the folder tree. A `{part}` is made of digits, `_` and `-`, and `*` is anything
   inside one name:

   ```yaml
   files: files/1
   card: org/name@v2
   tree:
     - {path: "part{n}/{age}_{gender}_*", field: image, labels: in the name}
   ```

2. The list has one line per file: `path`, `size` and `sha256`, or only `size` and `code` when the
   names are hidden. A card with several splits adds the column `split`. The code is the first
   16 characters of the SHA-256 of the path, a line break and the SHA-256 of the file.
3. With hidden names, a scan cannot name a missing file. A file that is not in the list is
   reported as changed when files are missing, and as extra when none is.
4. With `labels: in the name`, a part of the name that is a layer of the card is its label: the
   meaning in `values`, or a number in `range`. The first place of the tree that fits is used, and
   a layer that it does not name is missing. A part has only digits, `_` and `-`, except for a layer
   with words, such as `m` and `f` or the name of a person. `{age:2}` has two characters, for a name
   without a separator such as `001A02.JPG`.

   A label in a file of its own, such as the points of a face, has a place with `read`:

   ```yaml
   tree:
     - {path: "images/{identity:3}A{age:2}*.JPG", field: image, labels: in the name}
     - {path: "points/{identity:3}a{age:2}*.pts", field: landmarks, read: points.pts@1}
   ```

   `points.pts@1` reads the format of `.pts` files, `points.xy@1` one `x y` per line.
   The file belongs to the image with the same parts and the same text at each `*`. In the list it
   has an empty `split`. An image without this file has no value; when the label is asked for with
   `needs`, this is an error, and `missing="drop"` leaves the image out. With `needs`, only the files
   and the tables of the labels that it names are read; the others are no columns then. `read: file` is for a
   second image of the same sample, which is another medium of the card, such as the face that the
   authors cut out.

   A label can also come from several parts of a name. `labels` then gives the parts of each layer:
   `labels: {age: age, box: [x1, y1, x2, y2]}`.

   Labels in a CSV or TSV file with a header have a place with `table`:

   ```yaml
   tree:
     - {path: "{split}/{number}.jpg", field: image}
     - path: "labels_{split}.csv"
       table:
         of: "{split}/{file_name}"        # the image of a row
         columns: {age: real_age, gender: gender}
     - path: "votes_{split}.csv"
       table:
         of: "{split}/{file_name}"
         columns: {votes: vote, voter_age: voter_age}
         rows: many
         missing: ["-1"]
   ```

   In `of`, a `{name}` is a part of the path of the table or a column. `columns` gives the column
   of each layer; the text is read with the `values` or the `range` of the layer. With `rows: many`
   an image has several rows, and its labels are lists in the order of the file. A
   `{part}` of the path of the table can be a label too: `path: "from_{source}.csv"` with
   `columns: {source: source}`. A layer can also have several columns: `box: [x_min, y_min, x_max, y_max]`, or pairs for points,
   `points: [[eye_x, eye_y], [nose_x, nose_y]]`. An empty cell, or
   a text in `missing`, is no value. A second row of an image without `rows: many`, a value that the
   card does not have and a missing column are errors. A table has an empty `split` in the list.
   A `.mat` file of MATLAB (before version 7.3) also needs `variable`, the structure that has one
   field per column: `table: {variable: images, of: "photos/{name}", columns: {year: year}}`.
   The columns of an Excel file (`.xls`, `.xlsx`) are named by their letters:
   `table: {of: "{A}", columns: {rated_age: D, rated_age_std: E}}`. All its sheets are read, with
   the same columns, and a row that names no image, such as a title, is passed over.
   A text file without a header needs `header: false`, and its columns have letters too. `C:BT` is
   a list of all columns from `C` to `BT`. `separator` (`comma`, `tab` or `blanks`) says what is
   between the columns, when it is not a comma in a `.csv` file, blanks in a `.txt` file without a
   header, and a tab in others. Some releases have the names, the ages and other labels in
   files of their own, where line 7 of each is the same image. `beside` puts them side by side:

   ```yaml
   tree:
     - path: "list/{split}_name.txt"      # one column, A
       table:
         of: "{split}/{A}"
         header: false
         beside: ["list/{split}_age.txt", "list/{split}_votes.txt"]
         columns: {age: B, votes: "C:F"}
     - {path: "list/{split}_age.txt"}
     - {path: "list/{split}_votes.txt"}
   ```

   Files with other numbers of lines are an error. In a `.mat` file a cell can have several numbers,
   such as a box; its label is a list.

   For a file in a format of its own, `read` names the function of TysirAI that gives its rows. The
   label files of WIDER FACE have the name of an image, the number of its faces, and a line for each:

   ```yaml
   tree:
     - path: "wider_face_split/wider_face_{split}_bbx_gt.txt"
       table:
         read: boxes.wider@1
         of: "WIDER_{split}/images/{name}"
         rows: many
         columns: {faces: [x, y, w, h], blur: blur}
   ```

   The function takes the bytes of the file and returns the rows of each `{name}`, so the other
   options of the file are not used with it. With `rows: many`, an image that the file names without
   a row has an empty list, such as a photo without a face; it is not a missing label.

   The label file of NIH ChestX-ray14 has several names in one cell, such as `Mass|Edema`.
   `findings.nih14@1` gives each image one row with a column for each of the 14 findings, `1` found
   and `0` not found, so `columns: {findings: [Atelectasis, Cardiomegaly, ...]}` gives the list in
   the order that the card names. The layer has `range: [0, 1]`.
5. `protocols.yaml`, beside the card, has the protocols of the dataset. `tysirai evaluate MODEL
   --protocol org/dataset/age@v2` runs one. `tysirai data scan FOLDER --protocol age@v2` checks
   only the files that it needs, and records nothing; the exit code is 0 when one folder has all.
6. The test part of a fold of a benchmark is read like a split:
   `load_dataset("org/dataset@v2", split="age/name-5splits@v1#0")`. A copy with only the files of
   that fold is enough.
7. `same_samples` names the earlier versions with the same sample ids, which can have fewer
   samples. The leak check then compares a model trained on one of them, by the samples and not by
   the names of the splits, so a model trained on the whole release is refused on a fold. When the
   splits of that version are not in this card, `splits` names the benchmark that has them as
   parts. The section is not in the hash of the card.

   ```yaml
   same_samples:
     v1: {splits: age/name-5splits@v1}
   ```
8. An alternative (Section 14) with `field` and `files` can be read. Its list has one more column,
   `sample`: the code of the file of the card that shows the same sample, empty when there is none.

   ```yaml
   alternatives:
     cropped:
       # what, url, by, archives, ... as in Section 14
       field: image_cropped
       files:
         list: manifests/cropped.tsv.gz
         sha256: 77ab...
         tree: ["Crops/{age}_*.chip.jpg"]
         samples: ["images/{age}_*.jpg"]   # optional
   ```

   `samples` gives, for each path of `tree`, the path of the official file of the same sample, with
   the same parts and stars. The crops can then be used without the official images on the disk,
   when all labels are in the names; else the tables with the labels are needed too.

   ```bash
   tysirai data download org/name@v2 --alternative cropped --to downloads --yes
   tysirai data extract org/name@v2 --alternative cropped --from downloads --to data/name --yes
   tysirai data scan data/name
   ```

   `load_dataset("org/name@v2", split="all", needs=["image_cropped"], missing="drop")` gives these
   images in place of the official ones, with the ids and the labels of the official files, which
   must be on the disk too, unless the alternative has `samples`. When the list of the card has readable names, only the tables with the
   labels must be there, so large official archives are not needed. `missing="drop"` leaves out the samples without such an image; they are
   an error otherwise. A protocol writes `inputs: {images: image_cropped}` and
   `data: {missing: drop}`, and its run says how many samples were left out.
9. `fields` in `protocols.yaml` names the fields that are made from another one. A published model
   with its version, or a graph file, makes them:

   ```yaml
   fields:
     face:
       from: image
       model: tysirai/YuNet-FaceCrop@v1   # or graph: prefixes/yunet-align5-v1.json
       output: faces
       found: found                       # false: no face in this image
       when: once
   ```

   ```bash
   tysirai data prepare org/name@v2 --field face
   ```

   The result is kept in the cache folder, one file per batch, so the command can be stopped and
   started again. All splits and folds of the dataset share it, and an evaluation reads it and
   fills it. The outputs of a GPU and of the CPU are kept apart. After it,
   `load_dataset("org/name@v2", split="all", needs=["face"])` gives the faces in place of the
   images. The first load writes the faces once more as PNG files into the cache folder. Another
   model gives other faces, so it is another field and a protocol with another name. `from` can also
   be a field that a function makes, such as the part of the image around a box; it cannot be the
   field of another model.
10. A sample where the model of a made field finds nothing is not left out: it has its full image,
    scaled into the size of the others with black borders, in Python and in an evaluation, which
    says how many there are. With `missing="drop"`, or `data: {missing: drop}` in a protocol, the
    sample is left out, and an evaluation counts it in `no_face`. A protocol of the folder
    `protocols/` of the catalog does this too, unless its `prefix` has `not_found: image`.
11. A protocol can be given to somebody else as one file:

    ```bash
    tysirai protocol export org/name/age@v2 --out age.zip          # shows what is inside
    tysirai protocol export org/name/age@v2 --out age.zip --yes    # writes it
    tysirai protocol import age.zip                                # on the other computer
    ```

    The file has the protocol with what it extends, the card, the lists of files, the benchmark
    and the graph of a made field; a published model and a metric of another package are only
    named. It has no data and no code. With `names: readable`, everybody who has the file can read
    the file names. An import checks every hash, that the protocol measures the same as where it
    was exported, and that no card, benchmark or protocol of the same name is different here. It
    writes `<TYSIRAI_HOME>/protocols/<org>/<name>/<protocol>/`; to remove the protocol, delete
    this folder. The other person then scans their own copy of the data.

## 16. A protocol of your own

You can write a protocol in a YAML file, in any folder, for a dataset of the catalog. It says which
samples are used, how they are divided and which fields a sample has:

```yaml
protocols: protocols/1
dataset: org/name@v2

my-age@v1:
  data:
    split: all                          # or benchmark: age/name-5splits@v1 with fold: each
    where: {age: [18, 90]}              # optional; a sample without an age is left out too
    parts: {train: 0.8, test: 0.2}      # optional
    seed: 1
  inputs: {images: image}               # the fields of a sample, and the label
  target: age
```

```bash
tysirai protocol check my.yaml
```

```python
import tysirai

train = tysirai.load_dataset("my.yaml", split="train")
train.column_names  # ["sample_id", "image", "age"]
```

1. `where` keeps the samples with these values: `[lowest, highest]` or one number for a numeric
   layer, one name or a list of names for the others. A sample without the label is left out.
2. `parts` divides the samples by a hash of the seed and of the sample id, so everybody gets the
   same parts and the order of the files does not matter. The sizes are close to the shares, not
   equal to them. When the card has a cluster (patient, subject), a cluster is never divided. A
   sample whose image file is identical to one of an earlier part is left out, with a warning that
   counts them, so write `train` first.

   `each: [ages, boxes]` in `data` makes a sample of each item of these lists, such as the persons
   of a photo; `where` then looks at each person. The id is that of the photo and `#0`, `#1`, and
   so on. All persons of a photo are in the same part.
3. Without `parts`, the name of the set is the split (`all`), or `fold0`, `fold1` and so on. With
   parts and all folds it is `fold0-train`.
4. `inputs` can name a field made from another one, of the dataset or of a section `fields` in your
   file (Section 15), after `tysirai data prepare my.yaml --field face`.
5. An evaluation needs also `task`, `prediction` and `metrics`, which `extends: age@v2` takes from
   a protocol of the dataset. `split` then takes the place of its benchmark, and `null` removes a
   value. The part `test` is scored, or the one that `part` names:
   `tysirai evaluate MODEL --protocol my.yaml`.
6. For a label with names, such as a gender, an ethnicity or a diagnosis, `classes` lists them in
   the order of the outputs of the model, which gives one probability per class. `metrics` are then
   those of single labels, such as `accuracy` and `auroc` ([protocols](protocols.md), Section 15).
   When an image can have several of them, such as findings, `prediction` is `multilabel:probs`, the
   label is a list of 0 and 1 in the order of `classes`, and `metrics` are `auroc_mean` and
   `auroc_<class>` (Section 12 there).
   A sample without one of these labels stops the evaluation; `where` leaves it out.

   `groups_by: [{layer: hospital}]` gives also the scores of each hospital, and `min_group` the
   size from which the groups are compared ([protocols](protocols.md), Section 17). The layer can
   be a field made from others (Section 16.1).
7. `target` can have several labels: a sample then has all of them. As a list, `[age, gender]`, they
   are only loaded. With a mapping, each label also says how it is measured:

   ```yaml
   people@v1:
     data:
       split: all
       where: {gender: [male, female]}
       parts: {train: 0.8, test: 0.2}
     inputs: {images: image}
     target:
       age:
         task: facial-age-estimation
         prediction: age:years
         metrics: [mae]
       gender:
         task: facial-gender-classification
         prediction: gender:probs
         classes: [male, female]          # class 0, class 1
         metrics: [accuracy, balanced_accuracy]
   ```

   `tysirai evaluate MODEL --protocol my.yaml#people@v1` makes one run per label. Each label is
   also a protocol, `my.yaml#people-age@v1` and `my.yaml#people-gender@v1`, and Python, a training
   recipe and `protocol export` take these names.
8. `protocol check` shows the split of each part as text, such as
   `all?parts=train:0.8,test:0.2&seed=1&part=train`. Use this text as the split of a training
   recipe: the leak check then knows that the parts have no common sample. With `where`, it can
   refuse a model that was trained on other values of the same files, never the opposite.
9. With several protocols in the file, name one: `my.yaml#my-age@v1`. The name of a protocol of the
   dataset is refused, so a file never changes an official protocol.
10. `tysirai protocol export my.yaml --out my.zip --yes` gives it to somebody else, as in Section 15,
    for a card of the format 3. After `tysirai protocol import my.zip` it is known by its name,
    `org/name/my-age@v1`, which `runs score` and `compare` need.

A protocol of a dataset is loaded in the same way: `load_dataset("org/name/age@v2", split="fold0")`
gives only its fields.

### 16.1 Fields made from others

The section `fields` of the same file makes new fields from those of the dataset. A new field can
be an input, a label, a condition of `where` or the source of another new field:

```yaml
fields:
  age_group: {from: age, bins: {child: [0, 17], adult: [18, 59], senior: [60, 116]}}
  is_adult:  {from: age_group, map: {child: "no", adult: "yes", senior: "yes"}}
  person:    {from: [gender, age_group], join: true}             # "female adult"
  decade:    {from: age, apply: number.round@1, settings: {step: 10}}
  small:     {from: image, apply: my_functions.py:to_gray, settings: {size: 112}}
```

| Key | What it does |
|---|---|
| `bins` | A number to the name of its interval. Both ends are included, so `17.5` is in no interval above. |
| `map` | A value to another value. |
| `join` | Several values to one text, with a space between them. |
| `apply` | A function of TysirAI (`image.gray@1`, `image.resize@1`, `image.crop_box@1`, `number.round@1`), or your own. It gets the values of `from` in their order, then `settings` as named arguments. |
| `type` | Optional: what the label is, as in the layers of a card, such as `age.real`. Datasets are joined only when it is the same. |
| `when` | For `apply` on an image or an array: `each` (default) runs the function each time a sample is read, `once` runs it one time and keeps the images in the cache folder. |

A missing value, or a value that `bins` and `map` do not name, gives no value.

**Sensitive labels.** A field that is made from an image and a label shows the label to the model.
When the label is sensitive, the protocol is refused, unless it names the label:

```yaml
face-age@v1:
  inputs: {images: crop_by_gender}   # a field made from `image` and `gender`
  allow_sensitive: [gender]
```

A label is sensitive when the card marks it with `sensitive: true`, or when it says who a person is:
the types of `face`, `person` and `speaker` for the gender, sex, race, ethnicity, country, identity,
name and birth. The run records such labels in `sensitive_inputs` of its protocol. A `protocol/2` file of a pack
follows the same rule, and names them in `sensitive_inputs` itself. A target, the
groups of `by` and the conditions of `where` need no permission, since the model does not read them.
A recipe has the same key, in `data` ([training](../guides/training.md), Section 1.3).

Your own function is in a Python file beside the protocol file:

```python
from PIL import ImageOps


def to_gray(image, size=112):  # an image is a PIL image, an array is a NumPy array
    return ImageOps.grayscale(image).convert("RGB").resize((size, size))
```

1. The code runs only when you allow it: `--trust-code` of `tysirai evaluate` and
   `tysirai protocol check`, `trust_code=True` of `load_dataset` and `evaluate`. Read a file of
   somebody else first, since it can do all that you can do on your computer.
2. The SHA-256 of the file is a part of the protocol and of the run. A change in the file, also in a
   comment, makes other runs. The hash does not cover other files, so import only installed
   packages.
3. `protocol export` names the file and its hash, and does not put it in the zip. The other person
   gets the file from you and puts it beside the imported `protocols.yaml`; another version of the
   file is refused.
4. A function can take a field made by a model, such as the face: the model runs first, then the
   function. Such a field is an input, not a label or a condition.
5. Augmentation is not a field: it belongs to the training recipe.

## 17. Check against the original files

An optional `check.yaml` beside the card records that a copy was compared with the files of the
official release. Like `evidence.yaml` it is not part of the card, so it changes no run id. The
check of an earlier version is beside its card, for example in `UTKFace/v1/`. The numbers below only
show the form:

```yaml
check: check/1
card: lab/Toy@v2
checks:
  - variant: files                  # format 3: files or an alternative; format 2: the variant
    copy_sha256: ...                # `tysirai.catalog.checks.copy_hash`
    date: 2026-12-31
    tysirai: 0.2.0
    commit: ...                     # of the code, 40 characters
    compared_with: original         # or copy, parent; both need a note
    originals:
      - {name: toy.tar.gz, url: "https://example.org/toy.tar.gz", bytes: 1024, sha256: ...}
    steps:
      files: {result: passed}
      count: {result: passed, found: {train: 800, test: 200}}
      loader:                       # one line per medium
        image: {result: passed, compared: 1000}
        image_face: {result: passed, compared: 1000}
      labels:                       # one line per layer
        class: {result: passed, compared: 800, missing: 200}    # test has no labels
      same_moment: {result: not_needed, note: image_face is a crop of image}
      by_eye: {result: not_run}
```

1. The steps are the files, the number of samples per split, the content that the loader gives for
   each medium against a separate reader, the labels of each layer, and random samples seen by a
   person. Each has `passed`, `failed` (with the number of its `issue`) or `not_run`. Every medium and
   layer of the card has its line, but for those that the variant is `without`; a medium that cannot
   be read yet is `not_run`, with a `note`.
2. A copy with several media beside text also has `same_moment`: the files of a sample belong
   together in time. When this has no meaning, such as for a photo and its crop, the step is
   `not_needed`, with a `note`. `calibration` is optional: the calibration of the sensors is the one
   of the original.
3. `missing` is the number of samples with nothing to compare, in the original and in the copy: the
   labels of a test split that the authors keep back, or a label that some samples lack. `compared`
   and `missing` together are all samples, and must agree with the `coverage` of the layer. A sample
   with a label on one side only is compared, and differs.
4. The mark is computed (`tysirai.catalog.checks.mark`), not written: `problem` when a step failed,
   `checked by a person` when all steps passed, `checked by script` when all but the last passed,
   else `not checked`. A dataset has the lowest mark of its variants; in the format 3 it is the mark
   of `files`, since an alternative is not from the authors.
5. A check is out of date, and counts as not checked, when something changes that decides what the
   loader gives: the files, the splits, the format, the columns, the label reader or `files.yaml`,
   the media, the arrays with their sensor, and the `values` or bits of a label. A new note or
   another type of a layer does not matter. A change in the code of the reader is not noticed:
   compare `commit`, and check again.
6. All labels are compared. The content is compared for every sample of a split of up to 100,000, and
   for at least 10,000 random ones of a larger split; `seed` then says which.
7. `max_difference` is the largest difference of a value, for images that were compressed again. It
   is given with the number of samples that `differ`, so the step has not passed.
8. `compared_with: copy` means that the official files were not available, and `parent` that the
   dataset is cut from another one.
9. `originals` names the archives and label files as released, never a local path. Do not name
   single images, since a file name can hold the name of a person.
