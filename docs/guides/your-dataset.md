# Open, divide and share a dataset

`tysirai.open_dataset` gives an object that knows a dataset: its card, splits, protocols and local
files. It works the same for a dataset of the catalog, one of your own, and one of Hugging Face.
[Datasets](data.md) says how the files are found first (`tysirai data scan`), and `load_dataset`
still gives a plain `datasets.Dataset`.

## 1. Open and read

```python
import tysirai

d = tysirai.open_dataset("tysirai/APPA-REAL@v2")  # reads no image
d.splits, d.fields, d.protocols, d.benchmarks

s = d.split("train", fields=["image", "age"])  # only these fields, and sample_id
s[0]  # {"sample_id": ..., "image": <PIL image>, "age": 4}
s[0:4]  # a dict of lists
s["age"]  # a column, without opening an image
s.count_missing()
```

A card of the older format 2 opens in the same way: `d.card.card` says which format a card has.

| | Format 2, such as `tysirai/CIFAR-10@v1` | Format 3 |
|---|---|---|
| `protocols`, `protocol(name)` | those of the catalog that score it: `cls/cifar-10@v1`; `data()` gives the test samples | those beside the card: `age@v2` |
| `benchmarks`, `folds(name)` | the official splits: `cls/cifar-10-official@v1` | the folds that are known here |
| `make_folds`, `new_protocol`, `export` | no | yes |

A dataset with several images or arrays per sample asks for `fields`. No function changes a split, each gives
a new one, and `changed` says whether it still has the samples and labels of the card.

| Function | What it gives |
|---|---|
| `select(rows)`, `filter(f)`, `shuffle(seed)` | Other samples. `f` gets the id and the labels, not the images. |
| `select_fields(names)` | The same samples with fewer fields. |
| `map(f)` | New or changed labels: `f` gives a dict, `{"adult": row["age"] >= 18}`. |
| `groups("gender")`, `groups()` | One split per value, or per person, patient or photo of the card. |
| `with_format("torch")`, `with_format("numpy")` | Images as `uint8` arrays, numbers as numbers; nothing is scaled or resized. |
| `batches(n)` | Dicts of n samples; images of different sizes stay a list. |
| `with_transform(f)` | `f` runs on each sample when it is read. |
| `augment(t, seed)`, `set_epoch(e)` | Random changes of training samples. A transform of `torchvision.transforms.v2` moves the image and its boxes together; labels that it would not move (landmarks, masks, depth, 3D boxes) are refused, and so is `SanitizeBoundingBoxes` with other labels per box. Test samples are refused, by the word `test` in the name of the split. |
| `shard(i, of=n)`, `shard()` | The part of one process. Without numbers, of this process under `torchrun`; `even="drop"` gives each the same number of samples. |
| `to_hf()` | The `datasets.Dataset`. |

A split can be given to a `DataLoader` of PyTorch.

## 2. Folds

```python
d.make_folds("age/my-5fold@v1", split="train", folds=5, stratify="age", val=0.1)
for fold in d.folds("age/my-5fold@v1", fields=["image", "age"]):
    fold.train, fold.val, fold.test
```

`kind` is `kfold`, `holdout` (with `test=0.2`) or `leave_one_out` (with `group`); `repeats=3`
divides three times. Samples of one `group`, such as `group="identity"`, and identical files, are never in two parts of a fold.
Without `group`, that of the card is used, if it has one. The folds are saved with the id of every sample, in
`<TYSIRAI_HOME>/own/`, and never change: other folds need another name or version. The command is
`tysirai data folds`; it needs the `data` extra.

## 3. A protocol

```python
p = d.new_protocol(
    "my-age@v1",
    benchmark="age/my-5fold@v1",  # or split="test", where={"age": [18, 90]}
    inputs={"images": "image"},
    target="age",
    prediction="age:years",
    metrics=["mae"],
)
p.check()  # what is missing, [] when nothing is
p.folds[0].train  # with the fields of the protocol only
tysirai.evaluate("tysirai/MiVOLO-v2-Age@v1", p)
p.save()  # now its name is known everywhere
```

`prediction` is the name of the output of the model. `extends="age@v1"` starts from another
protocol. The protocol of your own dataset is saved beside its card; that of another dataset goes to
your folder, and its files never change. A saved protocol does not change either: write `@v2`.

`target` can have several labels, each with its own `prediction` and `metrics`:
`target={"gender": {...}, "race": {...}}` in `both@v1`. A sample then has all of them, and each is
scored alone, by the protocols `both-gender@v1` and `both-race@v1` (`p.labels`).

The result of a protocol with folds is their mean, with the standard deviation (`mae_std`);
`score={"folds": "pooled"}` scores all predictions together. When each fold has its own model,
evaluate each on its fold and join the runs:

```bash
tysirai evaluate file://runs/fold0/model --protocol my/faces/my-age@v1 --datasets fold0
tysirai runs folds RUN0 RUN1 RUN2 RUN3 RUN4
```

Every fold is needed, all with the same prefix graph when the protocol has one, and runs on changed
images (`corruptions`) are refused. A board does not take such a joined run yet.

When a dataset has an official training split, name it beside the one that is scored:
`data={"split": "val", "train": "train"}`. Then `p.folds[0].train` gives it.

### 3.1 Several datasets

```python
p = tysirai.new_protocol(
    "face/gender@v1",
    datasets={
        "UTKFace": {
            "dataset": "tysirai/UTKFace@v2",
            "data": {"split": "all", "parts": {"train": 0.8, "test": 0.2}, "seed": 1},
        },
        "FairFace": {
            "dataset": "tysirai/FairFace@v1",
            "data": {"split": "val", "train": "train"},
        },
    },
    inputs={"images": "image"},
    target="gender",
    task="facial-gender-classification",
    prediction="gender:probs",
    classes=["male", "female"],
    metrics=["accuracy"],
)
p.check()  # [] when nothing is missing
p.overlaps()  # how many identical photos its sets have
p.data("train")  # one table of all datasets, with the column `dataset`
p.data("test", dataset="FairFace")
p.save()
tysirai.evaluate("MODEL", "face/gender@v1")  # one run: a score per dataset, and their mean
```

1. Each test set stays as its own dataset divides it. A training photo whose file is identical to a
   test photo of any of the datasets is left out of `p.data("train")`, with a warning. A resized
   copy, or another photo of the same person, is not found.
2. A dataset can translate its names with its own `fields`, and names the classes that it does not
   have: `"lacks": {"race": ["Indian"]}`. Its balanced accuracy is over the classes that it has.
3. With several labels in `target`, `face/people@v1` gives `face/people-age@v1` and so on, each
   scored alone.
4. `tysirai.open_protocol("face/gender@v1")` opens a saved protocol, or a YAML file.
5. A training recipe cannot name such a protocol yet. The training data of a model that you train
   on `p.data("train")` is not recorded, so its evaluation says that the leak check is `unknown`.

Datasets that differ in the input, the label or the output of the model go into a suite (Section 6).

## 4. Your own data

```bash
tysirai data init ./photos --name me/photos
tysirai data init reviews.csv --name me/reviews
tysirai data init points.csv --name me/points --inputs x,y
```

The folder can have a folder per class, `train` and `test` folders, a `metadata.csv`, audio, or CSV,
JSON and parquet files: everything that `datasets` reads. A folder is a split only when its whole
name is `train`, `test`, `validation` or one of their short forms, so a class can be named
`crash test`. When the `README.md` of the folder, or its `.huggingface.yaml`, names the files of the
splits (`configs`, as on Hugging Face), these are taken. Your files stay as they are; the data is
copied to parquet files in `<TYSIRAI_HOME>/data/`, or in the folder `--to`. In Python:

```python
from tysirai.data.dataset import Dataset

d = Dataset.from_hf(data, name="me/photos")  # a datasets.Dataset or DatasetDict
```

The command prints where the draft card is. Check the text of the labels there, and write the
license: it is `unknown` until you do.

## 5. Hugging Face

```python
d = tysirai.open_dataset("user/name", download=True)
d = tysirai.open_dataset("openai/gsm8k", subset="main", inputs=["question"], download=True)
```

The catalogs are searched first, and `hf://datasets/user/name` skips them. A name of TysirAI, or of
an organization of one of your hosts, is never looked for elsewhere.

A dataset with several subsets (configurations) needs `subset`; without it, the error lists them.
Each one is a dataset of its own: `openai/gsm8k--main@v1`. No code of a repository is run, so a
dataset that needs its own script is refused.

The dataset is fixed to the commit of today, or to that of `user/name@<commit>`, and gets a draft
card with the license that the page names: read its terms before you share the files. A column such
as `id` that counts the rows is no label. Without `download=True` nothing
is downloaded; the message says how large it is. For a dataset behind terms, accept them on its page
and run `hf auth login`.

```python
d.publish()  # the card, protocols and folds; private
d.publish(data=True)  # the files too
tysirai.open_dataset("me/photos@v1", download=True)  # on another computer
```

1. A repository is private unless you write `private=False` (`--public`).
2. Files are published publicly only when the card says `redistribution: allowed`.
3. Files that are on Hugging Face already are not copied: the card names them.
4. A version is a tag, and is published once.
5. `datasets.load_dataset("me/photos")` reads the files without TysirAI.

`d.publish(to="/shared")` and `open_dataset(..., download=True, source="/shared")` do the same with a
folder. The command is `tysirai data publish`.

## 6. Suites

A suite averages the scores of several protocols, also of different datasets:

```yaml
suite: suite/1
name: face/age
version: v1
title: Age estimation on two datasets
members: [tysirai/UTKFace/age@v2, tysirai/APPA-REAL/real-age@v1]
average: mean                 # or weighted, by the number of samples
```

```bash
tysirai evaluate-suite MODEL my-suite.yaml
```

A file of a catalog is at `suites/face/age-v1.yaml`, and its name is `face/age@v1`. Each protocol
gives a run of its own, and one that exists is used again.
