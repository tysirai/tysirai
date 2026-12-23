# Using a published model

This page loads a published model by name, runs it on your own images, and evaluates it. It
uses the STR model `tysirai/CRNN-STR@v1`; every published model works the same way.

```bash
pip install "tysirai[vision,text,data]"
```

## 1. Find a model

The published models are on the [Hugging Face organization](https://huggingface.co/tysirai),
one collection per topic, and are compared on the leaderboards. Each result page lists the
models of a domain with their scores: [STR](../packs/str/results.md), [age](../packs/age/results.md) and
[face detection](../packs/face/results.md).

## 2. Look at it

```bash
tysirai models get tysirai/CRNN-STR@v1   # download it; print its folder and version
tysirai describe FOLDER                  # public inputs, outputs and parameters of that folder
tysirai models check tysirai/CRNN-STR@v1 # run it on its fidelity set
```

`describe` reads a local folder or graph file: give it the folder that `models get` prints.
`models check` compares the outputs of the model on your machine with the outputs published
with it ([Fidelity sets](../reference/fidelity.md)).

## 3. Run it in Python

```python
import tysirai
from torchvision.io import read_image

model = tysirai.load("tysirai/CRNN-STR@v1").eval()
image = read_image("word.png")  # (3, H, W), uint8
out = model(images=image[None])  # a batch of one image
print(out["text:labels"])  # ["hello"]
```

1. Write the version (`@v1`). A name without it gives the latest version, with a warning.
2. The inputs and outputs are named: `tysirai describe` lists them. The STR models take a batch
   of images `(B, 3, H, W)` of any size; their graph resizes and normalizes them.
3. `tysirai.load` builds only registered node types and plain `torch.nn` classes. A model that
   names other code is refused until you read its `config.json` and pass `trust_code=True`.
4. Move the model and the images to a GPU with `model.to("cuda")` and `image.to("cuda")`.

## 4. Evaluate it

An evaluation runs a model on a protocol, with your local copies of its datasets. TysirAI does
not distribute datasets in general, but a few cards point to a public copy pinned at one
revision. PatchCamelyon is one of them (CC0), so a first evaluation takes about a minute on a
CPU:

```bash
pip install "tysirai[vision,data,report]"
hf download tysirai/PatchCamelyon --repo-type dataset \
  --revision edd85b32d5fca0c6b88663a95ec8b2dd6c1a6e46 --include "data/test-*" --local-dir PatchCamelyon
tysirai data scan PatchCamelyon        # once: record the local copy (717 MB, the test split)
tysirai evaluate tysirai/TIAToolbox-ResNet18-PCam@v2 --protocol histo/pcam@v1 --limit 1000
```

1. `--limit 1000` scores the first 1,000 of the 32,768 test patches; without it the whole test
   split takes a few minutes on a CPU. A run with `--limit` is never put on a board.
2. The table prints accuracy, AUROC, balanced accuracy and macro F1; the run keeps every
   prediction and the scores ([Evaluation and runs](../guides/evaluation.md)).
3. On a GPU, add `--device cuda`.

The STR models are evaluated the same way, on local copies of the STR datasets:

```bash
tysirai data scan /path/to/STR/datasets
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --device cuda
```

Their cards recognise the parquet copies made for the DTR study, which these pages do not
explain how to rebuild; each card says where the original data is and under which terms
([Datasets](../guides/data.md), [STR dataset licenses](../packs/str/dataset-licenses.md)).

### Without network

Models and the catalog are kept in the cache after the first use. On a machine without
network (a compute node, for example), set `HF_HUB_OFFLINE=1`: the cached versions are used: a
model name without a version gives the latest cached version of that model, and the catalog stays
at the version in use until `tysirai catalog refresh` runs with network. Without it, a command first tries to reach
the Hub and fails after a timeout.

## 5. Combine it with other models

A stack puts published models in one graph, for example a face detector, an alignment and an
age model: see [The graph format](../reference/graph-format.md), Section 9, and the example `examples/stacks/face_age.json`.

## Next

- [Training](../guides/training.md): train a model from a recipe.
- [Adding a model](../guides/adding-a-model.md): port a model from its original code.
