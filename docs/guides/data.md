# Datasets: local copies, scan and load

TysirAI hosts no data, but for PatchCamelyon (CC0). You obtain each dataset from its official source (its card says where,
under which terms), put it in a folder, and TysirAI recognizes your copy from the card.

```bash
pip install "tysirai[data]"
```

## 1. Scan

```bash
tysirai data scan /data/datasets        # or several folders
tysirai data scan                       # the data_roots of the configuration
tysirai data list                       # the catalog, the terms, the splits available locally
tysirai data show tysirai/UTKFace       # one dataset: fields, splits, protocols, local copies
```

Every card lists the files of a known copy (a variant) with their relative paths
(`data/test-00000-of-00001.parquet`) and SHA-256. A folder that holds files at those paths, of
which at least one has the right SHA-256, is a copy. The scan reports, for each copy:

| Column | Meaning |
|---|---|
| Complete splits | Splits whose files are all present and correct; only these can be loaded. When a file of no split, such as a table of labels, is changed, no split is complete, since any split can use it. A missing one, such as a README, changes nothing. |
| Missing | Files of the card not found in the folder. |
| Changed | Files found whose SHA-256 differs from the card; the scan exits with 1, unless the folder is a complete copy of another version of the same dataset that holds exactly those files (versions can share file paths). |
| Extra | Files next to the files of the copy, with the same suffix, that the card does not list. |

A copy recorded by an earlier scan of the same folders that is not found again (its files were
removed, or none of them matches the card any more) is reported as no longer found, and the scan
exits with 1. With `--json`, the output has `copies`, `damaged` (the copies that make the scan fail) and `lost`.

The copies are recorded in the local registry `~/.tysirai/registry.sqlite` (`TYSIRAI_HOME` replaces
`~/.tysirai`), with the size, time and SHA-256 of each file, so an unchanged file is not hashed
again. The registry holds paths of your machine and is never published. Before the version 0.2.0 it
was the file `data.json`: it is moved at the first use, and the old file stays for older versions.

A file is taken as unchanged when its size and modification time are those of its record. A file
whose content changed with the same size and time (a damaged disk, a copy tool that keeps the
times) is then not seen. `tysirai data scan --verify` hashes every file again, for example before
the runs of a board snapshot; it takes as long as the first scan.

A copy whose folder is not there, for example on a disconnected disk, stays in the registry, but
`tysirai data list` does not count its splits as local and it is not loaded.

## 2. Load

```python
import tysirai

test = tysirai.load_dataset("tysirai/IIIT5K-STR@v1", split="test")
test[0]  # {"sample_id": "test/0", "image": <PIL image>, "text": "PRIVATE"}
```

The result is a `datasets.Dataset` with `sample_id` and the media and layers of the card. Audio
media (type `audio`) are given undecoded, `{"bytes", "path"}`; `tysirai.data.audio.decode_audio`
reads one as a mono float32 waveform at 16 kHz (decoded with soundfile: WAV of any PCM width
or float, FLAC and the other formats of libsndfile; resampled with torchaudio when needed).
Video media (type `video`) are also given undecoded; `tysirai.data.video.decode_video` reads one
as uint8 RGB frames `(T, 3, H, W)`, every frame of the first video stream, with PyAV (the
`video` extra). `decode_video(clip, frames=16)` gives only the frames that
[`video.SampleOrPad@1`](video.md) keeps, and holds only those in memory. The rotation tag that
phones write is applied, so a frame is upright as in a player and in a pipeline. The
files of the split are checked again before they are read: a file whose size or time changed is
hashed, and a mismatch raises `ScanError`; `rehash=True` hashes every file of the split. These
checks detect changes of your own copy; they do not protect files that another party can modify
while they are read. A name without a version gives a warning. Loading uses no network
once the core catalog is in the cache, so it works offline.

Image files are read with Pillow. An evaluation, a training and `run` turn them as their EXIF
orientation says and give the model 8-bit RGB: gray, palette and CMYK files are converted, and the
alpha channel is dropped. A file with 16-bit, 32-bit or float values (an X-ray exported from DICOM,
for example) is refused with its range of values, since the right window depends on the data:
convert such files to 8 bits first. A label mask has its foreground at 255 (above 127); a mask with
the values 0 and 1 is refused too.

The `governance` of a card is acted on in three ways:

1. `status: withdrawn`: reading the dataset raises `WithdrawnDatasetError`. To read it anyway, for
   example to reproduce an old result, give `--allow-withdrawn` to `tysirai evaluate` or
   `tysirai train`, or wrap the call in `tysirai.data.loaders.allowing_withdrawn()`.
2. `status: deprecated` (and a withdrawn dataset read anyway): a `DeprecatedDatasetWarning`.
3. The `run.json` of an evaluation records, per dataset, its `status`, `access` and
   `allowed_uses` under `terms`, so the terms of the data follow the results.

The other fields (`access`, `allowed_uses`, `personal_data`) are stated, not enforced: no command
of TysirAI uploads the samples of a dataset.

To choose the fields, the samples and the parts yourself, write a small YAML file and load it:
`tysirai.load_dataset("my.yaml", split="train")`. The form is in
[A protocol of your own](../reference/dataset-cards.md#16-a-protocol-of-your-own).

Some releases have a JPEG photo whose file is cut short. It is not left out and not an error: the
part that is there is read, the missing part is grey, and a `DamagedImageWarning` names the file.
When the card hides the names of its files, the warning does not have the name.

Any other file that cannot be read stops the program with a `BrokenSampleError`. It names the
dataset, the split and the sample, with the error of the reader attached. A training and an
evaluation stop in the same way, and no sample is skipped. When the card hides the names of its
files, the message has the row and not the sample id, which can be the file name.

### 2.1 Several datasets, and random parts

A list of datasets gives one table. `needs` names the fields; without it, the samples have the
fields that all the datasets have. The column `dataset` says where a sample comes from:

```python
faces = tysirai.load_dataset(["org/A@v1", "org/B@v1"], split="all", needs=["image", "age"])
faces.column_names  # ["sample_id", "image", "age", "dataset"]
```

`parts` divides one dataset, or each dataset of a list, at random:

```python
data = tysirai.load_dataset(
    ["org/A@v1", "org/B@v1"],
    split="all",
    needs=["image", "age"],
    parts={"train": 0.8, "test": 0.2},
    seed=1,
)
data["train"], data["test"]
```

When the datasets have other splits, `split` is a list too, with one for each. A dataset can be in
the list again with another split:

```python
tysirai.load_dataset(
    ["org/A@v1", "org/C@v1", "org/C@v1"], split=["all", "train", "test"], needs=["age"]
)
```

1. The same seed gives the same parts on every computer. The sizes are close to the shares, not
   equal to them.
2. A person or a patient that the card of a dataset names is never in two parts. The same person
   in two datasets is not known.
3. A sample whose image file is identical to one of an earlier part, of any of the datasets, is left
   out, with an `IdenticalFilesWarning` that counts them. So write `train` first. Without `parts`,
   the warning counts the files that several of the datasets have, and nothing is left out. Only
   files that are equal byte by byte are found (Section 7 has a search for the others).
4. A part without a sample is an error.
5. A label with the same name and another type, such as a real and an apparent age, is an error.
   `mix=["age"]` joins them all the same. So is a label whose values have other names in the
   cards, such as `White` in one and `caucasian` in the other.
   With the same type, read the `scheme` of each card: an estimated age is not a known age.
6. In a training recipe, list the datasets under `train` with the split as text,
   `all?parts=train:0.8,test:0.2&seed=1&part=train`. These are the same samples.

### 2.2 Several persons in one image

When the labels are lists, with one item for each person or object, `each` makes a sample of each
item. The lists of `each` belong together:

```python
people = tysirai.load_dataset("org/D@v1", split="all", each=["ages", "boxes"])
people[1]["sample_id"], people[1]["ages"]  # ("photos/1.jpg#1", 34)
```

The image is that of the whole photo. A field with `apply: image.crop_box@1` cuts the person out
([A protocol of your own](../reference/dataset-cards.md#161-fields-made-from-others)). With `parts`,
all persons of a photo are in the same part.

### 2.3 Check a dataset before you use it

`tysirai data audit` looks in your copy for what can make a result wrong:

```bash
tysirai data audit org/A@v1
tysirai data audit org/A@v1 --with org/B@v1     # also: is an image of A in B?
```

| Level | What it finds |
|---|---|
| problem | Test images that are also in another split, or in train of a fold of a benchmark. |
| problem | Identical images under several persons, or with different labels. |
| problem | Images that are also in the datasets of `--with`. |
| note | Persons that are in several splits, identical images in one split, missing labels, images with several persons, and how many test images a random division would share with train. |

It only reports: the splits and the labels stay as the authors of the dataset made them. Each line
has the number of samples and some ids, which can have names of persons. Identical means equal
byte by byte; for resized or recompressed images, use `tysirai data overlap` (Section 7). In
Python: `tysirai.data.audit.audit("org/A@v1")["findings"]`.

## 3. Configuration

```yaml
# ~/.tysirai/config.yaml
# catalog: tysirai/catalog@v14    # pins the core catalog; without it, the version the release was built for
catalogs: [~/my_catalog]          # searched before the core catalog (cards and protocols)
data_roots: [/data/datasets, ~/datasets]
publishers: [tysirai, my-lab]     # models of other organizations are refused
weights: [/shared/weights]        # copies of weights that a graph reads from another repository
```

A catalog is a folder of cards (`<name>/card.yaml`, see [Dataset cards](../reference/dataset-cards.md)). A
catalog of `catalogs` can also hold protocols (`protocols/<pack>/<name>-<version>.yaml`), which
are found before those of the core catalog and listed by the search; a run on one of them
records the catalog as `local folder`. The
core catalog is not part of the package: it is the published item `tysirai/catalog` (dataset
cards, protocols, boards and the graph configurations of the zoo), fetched through the hosts at
the first use and kept in the cache. Each release reads by default the catalog version published
with it (`tysirai/catalog@v14` for this one), so a newer catalog with fields the release does not
read never breaks it; `catalog: tysirai/catalog` follows the latest version instead. `catalog: file:///path/to/catalog` (or `TYSIRAI_CATALOG`)
uses a local folder instead, for example a clone of
[github.com/tysirai/catalog](https://github.com/tysirai/catalog). A file without `hosts` uses the
default hosts (a local store, then Hugging Face); `hosts: []` uses none. A package can add
another kind of host ([Your own host](own-host.md)).

`publishers` limits the organizations that a model may come from by an `hf://` address, or by the name of a model of another library, for a shared server or for the HTTP API and the MCP server, which load models by name for other programs. Without it, any organization is allowed. `TYSIRAI_PUBLISHERS` (names separated by commas) replaces it, so a server can set it without a file. Names are compared without case, as on the Hub. The list does not cover the hosts of `hosts`, which are yours, nor the repositories that a graph names for its weights (pinned to a commit).

`weights` lists folders with copies of files that a graph, a detector or the `init` of a recipe reads from another repository at a commit, for a computer without a network or for a repository that is gone. A file is looked for in the cache, then in these folders in their order, then at its address. It is used only when its SHA-256 is the one in the graph, so a copy cannot change a result; a file with another SHA-256 is left out with a warning. The path in a folder is `<org>/<name>/<path>`, as this command writes it, and only the file name for a file at a plain `https` address:

```bash
hf download org/name model.safetensors --revision <commit> --local-dir /shared/weights/org/name
```

`TYSIRAI_WEIGHTS` (folders separated as in `PATH`: `;` on Windows, `:` elsewhere) replaces the setting. TysirAI publishes no such copies: the license of the weights says whether you may keep or share one. VLMs, which `transformers` loads as a whole repository without a SHA-256 for each file, are not covered; use `HF_HOME` and `HF_HUB_OFFLINE` for them.

```bash
tysirai catalog status            # the setting, the version in use and the latest version
tysirai catalog refresh           # fetch the setting again (the latest version if unpinned)
```

A run records the catalog version it used (`catalog` in `run.json`; `local folder` for a
folder) and the commit of the host behind it (`catalog_revision`). The files of a fetched catalog
are checked against their SHA-256 in every session, as those of a model; a copy that changed is
fetched again with a warning, or refused without the network. To edit a catalog, use a folder.
The checksums are recorded when a catalog is fetched: for one fetched by v0.1.7 or earlier, run
`tysirai catalog refresh` once.

## 4. STR datasets

The cards of the STR catalog describe the parquet copies used in the DTR study: a folder with
`data/<split>-00000-of-00001*.parquet` files. Their terms are in
[STR dataset licenses](../packs/str/dataset-licenses.md); none clearly allows redistribution.
SynthText describes a local copy only, in 43 train files (`data/train-000NN-of-00043.parquet`),
and no copy is distributed (from `tysirai/catalog@v4` on).

## 5. Cards on Hugging Face

Every card of the catalog is also published as a dataset repository of the `tysirai`
organization (for example
[tysirai/IIIT5K-STR](https://huggingface.co/datasets/tysirai/IIIT5K-STR)), tagged with its
version. The repository holds the card (`card.yaml`), the lists of files that it names and a README
generated from it, never the data. The model cards cite these repositories in their results (`model-index`).

```bash
python scripts/publish_dataset_cards.py [catalog/datasets] [--apply]
```

Without `--apply` the script only lists what it would publish. A published version is frozen: if
the card at the version tag differs from the catalog's card, the script stops, and the card
needs a new version. Only the README on the main branch is written again when it changes.

## 6. Joint transforms

Augmentation for training uses the transforms of `torchvision.transforms.v2`. Each field of a sample is wrapped in its `tv_tensors` type (`Image`, `BoundingBoxes`, `Mask`, `KeyPoints`) and the fields are passed together, so one random draw flips, crops or resizes all of them the same way.

`tysirai.data.transforms.HorizontalFlipSwap(pairs, p=0.5)` adds what a plain flip misses: after a horizontal flip the left eye lies where the right eye was, so the indices of each left and right pair are swapped. `FIVE_POINT_PAIRS` gives the pairs of the 5-point face landmarks (eyes and mouth corners). It needs torchvision 0.23 or later, the first version with `KeyPoints`.

```python
from torchvision import tv_tensors
from torchvision.transforms import v2
from tysirai.data.transforms import FIVE_POINT_PAIRS, HorizontalFlipSwap

augment = v2.Compose([HorizontalFlipSwap(FIVE_POINT_PAIRS), v2.RandomResizedCrop(224)])
image, boxes, landmarks = augment(
    tv_tensors.Image(image),
    tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(h, w)),
    tv_tensors.KeyPoints(landmarks, canvas_size=(h, w)),
)
```

## 7. The same images in two datasets

Public datasets contain each other's images under other names, and the leak check of an
evaluation compares names only. `tysirai data overlap` compares the images of two splits that are on
this machine (needs the `data` extra) and writes a report. An existing report is not replaced:

```bash
tysirai data overlap tysirai/IC03-STR@v1:test tysirai/IC13-STR@v1:test \
    --control tysirai/SVT-STR@v1:test --out overlap.json
```

The same in Python:

```python
from tysirai.data.overlap import compare_splits

report = compare_splits(
    "tysirai/IC03-STR@v1",
    "test",
    "tysirai/IC13-STR@v1",
    "test",
    control=("tysirai/SVT-STR@v1", "test"),
)
report["pairs"]  # [{"left": ..., "right": ..., "level": 2, "distance": 3}, ...]
```

1. Level 1 is certain: the same decoded pixels, also in another file format.
2. Level 2 is a candidate to look at: a perceptual hash (pHash, 64 bits) that differs in at most
   `max_distance` bits (default 4), the best over the 8 flips and rotations. It finds copies that
   are resized, compressed, mirrored or turned. It does not find crops.
3. `nearest` counts the samples by the distance to their closest image in the other split.
   `control` names a split known to hold no copy: choose `max_distance` below what it reaches.
   X-rays and brain slices of different patients can be close, so a control matters most there.
4. The report has ids and distances and no pixels. No pair found is not a proof that there is none.

An evaluation reads the report when it is in the folder `overlaps` beside the card of the test
dataset, `<catalog>/datasets/<name>/overlaps/<any name>.json`:

1. Give the test split as the left one and the training split as the right one.
2. Look at the pairs, remove the wrong ones from `pairs`, then set `reviewed` to `true`. A report
   that is not reviewed is named in the output and changes nothing.
3. A report made for another version of one of the two datasets is refused: it is named and not used.
4. What the run then records is in the [evaluation guide](evaluation.md), section 1.

Measured with the default of 4 bits:

| Compared | Pairs | Checked by |
|---|---|---|
| 1,500 x 1,500 different synthetic images | 0 (the closest at 12 bits) | made different |
| IC03 (1,110) x IC13 (1,095) | 103, all of level 2 | the text is the same in all 103 |
| IC13 x IC15 (2,077), SVT (647) x IC15, CUTE80 (288) x IC13 | 0 | |

At 10 bits, IC03 x IC13 gives 405 pairs, 12 of them with different texts, so 4 bits misses copies.
Two splits of 100,000 images keep about 51 MB of hashes each, and their comparison takes about
4 minutes on a desktop CPU, after the images are decoded.
