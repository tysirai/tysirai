# Facial age estimation: guide

This page goes through the age pack from start to end: the task, the datasets, running a model on an image, evaluating it under a protocol, the state of training, and where the results are. It holds what is specific to age estimation and links to the general pages for the rest.

A small version that runs on a CPU without any dataset is the notebook [age.ipynb](https://github.com/tysirai/examples/blob/main/age/age.ipynb) of `tysirai/examples` ([open in Colab](https://colab.research.google.com/github/tysirai/examples/blob/main/age/age.ipynb)).

An age model estimates the age that a face looks, not the age of the person. Its estimates are for research; do not use them to make decisions about people.

```bash
pip install "tysirai[vision,face,vlm,data]"
```

## 1. The task

1. **Input and output.** The input is one image with a face. The output is an age in years (task `face/age/real`, output `age:years`), or one of 9 age classes (task `face/age/group`, output `age:group`). The papers of this task are collected under the id `facial-age-estimation` in the [literature tables](https://tysirai.com/literature/).
2. **Real and apparent age.** The real age is the age of the person when the photograph was taken. The apparent age is the mean of the ages that annotators gave to the photograph. Of the datasets here, only APPA-REAL has apparent ages; it is reported apart and never averaged with the others.
3. **Face crop.** Every protocol gives every model the same face crop: YuNet keeps the largest face, and `face.Align5` aligns it on its 5 landmarks to 224 x 224 with a margin of 0.4 ([face nodes](../face/index.md)). A model is therefore compared on the same pixels as the others, and its numbers can differ from those of its paper, which used its own detector.
4. **Metrics.** MAE in years (primary) and CS@5, the share of faces with an error of at most 5 years; for the age classes, the accuracy and the one-off accuracy; for apparent age, the epsilon-error too ([protocols](../../reference/protocols.md), Section 4).

## 2. Datasets

TysirAI hosts none of these datasets. You download each one from its official source, under its terms, and `tysirai data scan` recognizes your copy from its card ([datasets](../../guides/data.md)).

| Dataset | Card | Protocols | Target | Test sets | Commercial use |
|---|---|---|---|---|---|
| FG-NET | `tysirai/FG-NET-Age@v1` | `age/fg-net@v1`, `age/fg-net-groups@v1` | real age | all 1,002 images | unstated |
| UTKFace | `tysirai/UTKFace-Age@v1` | `age/utkface@v1`, `@v2`, `age/utkface-groups@v1` | real age | 5 splits of 10 folders (24,107 images) | forbidden |
| AgeDB | `tysirai/AgeDB-Age@v1` | `age/agedb@v1`, `@v2`, `age/agedb-groups@v1` | real age | 5 subject-exclusive splits of 10 folders | forbidden |
| CACD | `tysirai/CACD-Age@v1` | `age/cacd@v1`, `age/cacd-groups@v1` | real age | test folder, 10,571 images | forbidden |
| APPA-REAL | `tysirai/APPA-REAL-Age@v1` | `age/appa-real@v1`, `@v2` | apparent age | official test split, 1,978 images | unstated |
| IMDB-Clean | `tysirai/IMDB-Clean-Age@v1` | `age/imdb-clean@v1` | real age | official test split | forbidden (images) |
| FACES | `tysirai/FACES-Age@v1` | none yet | age groups | none yet | unstated |

1. **Where to get them.** The official source and the terms of each dataset are in [age dataset licenses](dataset-licenses.md) and on its card (`acquire` and `license`). AgeDB needs a password from its authors, and FACES a registration.
2. **Splits.** UTKFace, AgeDB and CACD use the split files of Paplham and Franc (CVPR 2024). A dataset with 10 folders has 5 test sets of 2 folders each, and its score is the unweighted mean over the 5. FG-NET is tested on every image once. The details are in [protocols](../../reference/protocols.md), Section 5.
3. **Versions of a protocol.** `@v2` of UTKFace, AgeDB and APPA-REAL has the test sets of `@v1` and adds the MAE by gender (and by race for UTKFace and APPA-REAL). The board uses `@v2` where it exists.
4. **Scan and read.**

```bash
tysirai data scan /path/to/your/age-datasets
tysirai data list                      # the cards, the terms, the splits found locally
```

```python
import tysirai

fgnet = tysirai.load_dataset("tysirai/FG-NET-Age@v1", split="all")
fgnet[0]  # {"sample_id": ..., "image": <PIL image>, "age": ...}
```

All these datasets hold faces of real people. Keep them on your own machines, and publish no image of them.

## 3. Use a model

The published age models are in the [age estimation collection](https://huggingface.co/collections/tysirai/tysirai-age-estimation-6b1722c82d966c3919b1f84d) of the Hub.

| Model | Output | Weights | Described in |
|---|---|---|---|
| `tysirai/MiVOLO-v2-Age@v1` | `age:years` | CC BY-NC 4.0 (non-commercial) | [age models](index.md), Section 1 |
| `tysirai/FairFace-ViT-Groups-Age@v1` | `age:group` (9 classes) | Apache-2.0 | [age models](index.md), Section 2 |
| `tysirai/Qwen3-VL-2B-Age@v1`, `Qwen3-VL-8B-Age@v1`, `Qwen2.5-VL-7B-Age@v1`, `LLaVA-NeXT-Mistral-7B-Age@v1`, `InternVL3-8B-Age@v1` | `age:years`, zero-shot | license of each VLM | [VLMs](../../guides/vlm.md), Section 4 |

### 3.1 On an aligned face crop

An age model alone reads face crops `(B, 3, H, W)`, uint8 RGB, already detected and aligned:

```python
import tysirai

model = tysirai.load("tysirai/MiVOLO-v2-Age@v1").eval()
out = model(images=faces)  # faces: (B, 3, 224, 224) uint8
out["age:years"]  # (B,) ages in years
```

### 3.2 On a whole image

For a photograph, put a face detector and the alignment before the age model. A stack is a graph whose components are published models; `detector` and `age` are slots, so either can be replaced by name:

```python
import torch
import tysirai
from torchvision.io import read_image

stack = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "slots": {"detector": "tysirai/YuNet-FaceDet@v1", "age": "tysirai/MiVOLO-v2-Age@v1"},
    "nodes": {
        "det": {"type": "graph", "source": "${detector}", "inputs": {"images": "images"}},
        "keep": {
            "type": "face.KeepOne@1",
            "inputs": {"boxes": "det:boxes", "landmarks": "det:landmarks", "valid": "det:valid"},
        },
        "align": {
            "type": "face.Align5@1",
            "args": {"crop_size": 224, "margin": 0.4},
            "inputs": {"images": "images", "landmarks": "keep:landmarks", "found": "keep:found"},
        },
        "age": {"type": "graph", "source": "${age}", "inputs": {"images": "align:faces"}},
    },
    "outputs": {"age:years": "age:age:years", "found": "keep:found"},
}

model = tysirai.build(stack).eval()
image = read_image("photo.jpg")  # (3, H, W) uint8
with torch.no_grad():
    out = model(images=image[None])
if out["found"][0]:
    print(f"{out['age:years'][0]:.1f} years")
```

1. `found` is false when the detector sees no face; the age of that row is then not meaningful.
2. Another detector or age model: `tysirai.build(stack, slots={"detector": "tysirai/RetinaFace-MobileNet0.25-FaceDet@v1"})`. For the FairFace model, the output is `age:group` instead of `age:years`.
3. The same stack for all the faces of an image, and for video, is in `examples/stacks/` of the repository (`face_age_all.json`, `face_age_video.json`); see [the graph format](../../reference/graph-format.md), Section 9, and the [face demo](../face/demo.md).

## 4. Evaluate a model

An evaluation runs one model on one protocol with your local copy, and writes one run with every prediction ([evaluation and runs](../../guides/evaluation.md)).

### 4.1 One protocol

```bash
tysirai evaluate tysirai/MiVOLO-v2-Age@v1 --protocol age/fg-net@v1 --device cuda
tysirai evaluate tysirai/FairFace-ViT-Groups-Age@v1 --protocol age/fg-net-groups@v1
```

```python
import tysirai

run = tysirai.evaluate("tysirai/MiVOLO-v2-Age@v1", "age/fg-net@v1", device="cuda")
run.metrics["datasets"]["FG-NET"]
```

The scores of FG-NET in the run of MiVOLO v2 that makes its board row (snapshot `2026.2`, values rounded here):

```json
{
  "mae": 3.77,
  "cs@5": 0.715,
  "n": 998,
  "total": 1002,
  "no_face": 4,
  "failures": 0,
  "mae_by_group": {
    "0-12": {"mae": 1.98, "n": 477},
    "13-19": {"mae": 5.68, "n": 229},
    "20-29": {"mae": 5.57, "n": 144},
    "30-39": {"mae": 4.66, "n": 79},
    "40-49": {"mae": 5.50, "n": 46},
    "50-59": {"mae": 3.04, "n": 15},
    "60-69": {"mae": 5.48, "n": 8},
    "70+": {"mae": null, "n": 0}
  }
}
```

1. `n` of `total` faces were scored. The 4 images where YuNet found no face (`no_face`) are counted and not scored; they are never scored as a guess.
2. `failures` counts the predictions without a number, for example an answer of a VLM that holds no integer.
3. `mae_by_group` shows what the single MAE hides: FG-NET is mostly children (477 of 998 faces are 0 to 12 years old), where the error is lowest, and it has no face of 70 years or more.
4. The face crops of a dataset are computed once and kept in the local cache, so the second model on the same protocol starts faster.
5. A first try on a few samples: `--limit 100`. Such a run is never put on a board.

### 4.2 One board row

The [Facial Age Estimation Leaderboard](https://huggingface.co/spaces/tysirai/Facial-Age-Estimation-Leaderboard) ranks the models by the mean MAE over FG-NET, UTKFace and CACD. APPA-REAL is shown and not averaged. One row is four runs on the official releases:

```bash
MODEL=tysirai/MiVOLO-v2-Age@v1
tysirai evaluate $MODEL --protocol age/fg-net@v1
tysirai evaluate $MODEL --protocol age/utkface@v2
tysirai evaluate $MODEL --protocol age/cacd@v1
tysirai evaluate $MODEL --protocol age/appa-real@v2
tysirai leaderboard build age --out board/
```

`leaderboard build` reads the runs of your store and writes the rows with their confidence intervals ([leaderboards](../../reference/leaderboards.md)). It needs one run per protocol of every model of the board, eight for `age`, and stops with the list of the missing ones. For a board of your own models, copy [boards/age.yaml](https://github.com/tysirai/catalog/blob/main/boards/age.yaml), keep the models you ran under `models`, and give the file in place of `age`. The data is part of the run id: a copy with other files than the official release gives another run, which the board does not take.

## 5. Results

Snapshot `2026.3` of the board, on the official releases. MAE in years, lower is better; the interval is the 95% bootstrap interval of the mean MAE.

| Rank | Model | Mean MAE | 95% interval | Rank group | FG-NET | UTKFace | CACD | APPA-REAL (not averaged) |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | MiVOLO-v2-Age | 3.66 | 3.48 to 3.84 | 1 | 3.77 | 3.48 | 3.75 | 2.99 |
| 2 | LLaVA-NeXT-Mistral-7B-Age | 4.39 | 4.20 to 4.58 | 2 | 3.06 | 4.94 | 5.18 | 3.42 |
| 3 | InternVL3-8B-Age | 4.85 | 4.60 to 5.12 | 3 | 4.53 | 5.01 | 5.03 | 3.97 |
| 4 | Qwen3-VL-2B-Age | 5.09 | 4.80 to 5.43 | 4 | 4.81 | 5.41 | 5.05 | 5.83 |
| 5 | Qwen3-VL-8B-Age | 5.22 | 4.97 to 5.49 | 4 | 3.94 | 5.41 | 6.33 | 4.83 |
| 6 | Qwen2.5-VL-7B-Age | 5.26 | 5.00 to 5.54 | 4 | 4.56 | 5.53 | 5.68 | 4.35 |
| 7 | PML-SVR-Age | 9.28 | 9.00 to 9.56 | 5 | 11.96 | 8.76 | 7.13 | 9.82 |
| 8 | LBP-BSIF-SVR-Age | 9.37 | 9.05 to 9.69 | 5 | 11.74 | 8.95 | 7.43 | 10.27 |

How to read it:

1. **Rank groups.** Rows of the same rank group are not significantly different: Qwen3-VL-2B, Qwen3-VL-8B and Qwen2.5-VL share group 4, and the two classical models group 5, so their order within a group says little.
2. **One dataset is not the board.** LLaVA-NeXT has the lowest MAE on FG-NET (3.06), and MiVOLO v2 the lowest on UTKFace, CACD and APPA-REAL. A claim on one dataset does not carry to the others.
3. **VLMs and seen images.** The five VLMs are zero-shot, and their pretraining data is not listed, so it is not known whether they have seen the test images of these public datasets. A low error of a VLM may come in part from that.
4. **Classical models.** `PML-SVR-Age` and `LBP-BSIF-SVR-Age` (Section 6) have about 2.5 times the error of MiVOLO v2. They show what texture features and a linear model reach with 12,413 training faces.
5. **Published values.** The deep models are not trained on the training folders of each split here, and the face crops are ours, so these numbers are not those of the papers. The comparison, dataset by dataset, is in [age results](results.md), Section 3.
6. **License of the rows.** The weights of MiVOLO v2 and of the classical models are CC BY-NC 4.0, and most datasets forbid commercial use: the board is a research comparison.

Where the rest is:

| What | Where |
|---|---|
| Every table, AgeDB, the age-group protocols, the `crops-2021` variant | [age results](results.md) |
| The live board, with the MAE by age group, gender and race | [Space](https://huggingface.co/spaces/tysirai/Facial-Age-Estimation-Leaderboard) |
| The rows and every prediction of each snapshot | [results dataset](https://huggingface.co/datasets/tysirai/Facial-Age-Estimation-Leaderboard-results) |
| What papers report on these datasets | [literature tables](https://tysirai.com/literature/), topic `facial-age-estimation` |

## 6. Train a model

Two recipes of the pack train a classical model, handcrafted texture features and a linear support vector regression, with the face crops of the protocols ([linear probe](../../guides/training.md), Section 7):

| Recipe | Features | Method |
|---|---|---|
| `lbp-bsif-svr.yaml` | LBP and BSIF histograms, whole face and 4 x 3 blocks (6,656 values) | features of Bekhouche et al. (2014, arXiv:1601.01876) |
| `pml-svr.yaml` | BSIF and LPQ histograms, pyramid of 7 levels (71,680 values, the best 5% kept) | Bekhouche et al. (2017, doi:10.1016/j.eswa.2017.03.030), without its ethnicity and gender stages |

```bash
tysirai train src/tysirai/packs/age/recipes/pml-svr.yaml --out runs/pml-svr
tysirai evaluate runs/pml-svr/model --protocol age/utkface@v2
```

The fitted models are published as `tysirai/LBP-BSIF-SVR-Age` and `tysirai/PML-SVR-Age` (CC BY-NC 4.0, academic research only; they need a TysirAI after v0.1.7). They are not reproductions of the papers: the BSIF filters are our own (`scripts/texture_bsif_filters.py`), and the training faces are other ones. They train on folders 6 and 7 of UTKFace, which no test set of `age/utkface@v2` uses, and on the validation part of CACD. Both datasets hold some photographs twice under different names: 116 of the 19,288 test images of UTKFace and 2 of the 10,571 of CACD have the same pixels as a training image.

No deep age model is trained with TysirAI yet: the models above are existing models, evaluated only. The rest of this section says what the trainer already gives for this task and what is missing.

What exists ([training](../../guides/training.md)):

1. The losses `l1` and `mse` read one number per sample and a numeric target such as an age; `cross_entropy` reads class scores, for a model of age classes.
2. With `l1` or `mse`, the validation after each epoch scores the MAE, and `select: {metric: mae}` keeps the best epoch. With `cross_entropy` it scores the class metrics, so a model of age classes selects by one of them, for example `select: {metric: accuracy}`; a recipe that pairs `mae` with `cross_entropy` is refused.
3. The folders of a card are splits, so a recipe can name the training folders of one split of Paplham and Franc under `data.train` and a part of them under `data.val`.
4. A validation split that is the test part of a benchmark is refused unless the recipe says `data.val_on_test: true`, so the epoch is not chosen on the test faces by mistake.
5. The evaluator refuses a run whose test samples are in the training data named by the model card. With 5 splits, a model trained on the training folders of split `k` must be evaluated on the test set of split `k` only.

What is missing:

1. A trainable age graph in the catalog (a backbone and a regression head on the face crop). MiVOLO v2 and the FairFace model load their weights from their own repositories and are not trained here.
2. The face crop in training. A `recipe/1` recipe feeds the stored images to the graph; only `probe/1` runs the prefix of a protocol (`data.prefix`). A `recipe/1` recipe therefore needs crops made beforehand with the same detector and alignment, or a graph that starts with them.
3. A board for models trained per split. `--datasets split0` evaluates one test set of a protocol, but it gives a run of its own that a board refuses.

A model trained elsewhere can be ported as a node ([adding a model](../../guides/adding-a-model.md)) and evaluated as in Section 4.
