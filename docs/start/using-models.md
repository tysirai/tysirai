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

Models and the catalog are kept in the cache after the first use.

1. A name with a version (`tysirai/CRNN-STR@v1`) that is in the cache loads without asking the
   Hub, so it also works when the Hub is down or refuses the request. Its files are checked
   against their SHA-256 at every load, and a damaged file is downloaded again.
2. A name without a version, or a version that is not in the cache, needs the Hub. A request for
   the versions of a model that gets no answer ends with an error after 10 seconds
   (`HF_HUB_ETAG_TIMEOUT` changes the limit). For a name without a version, the error names the
   newest version in the cache.
3. On a machine without network (a compute node, for example), set `HF_HUB_OFFLINE=1`: only the
   cached versions are used. A model name without a version gives the latest cached version of
   that model, and the catalog stays at the version in use until `tysirai catalog refresh` runs
   with network.

A published version does not change, so a load does not notice that a version was removed from
the Hub. To ask the Hub again, delete the folder of that version in the cache.

## 5. Combine it with other models

A stack puts published models in one graph, for example a face detector, an alignment and an
age model: see [The graph format](../reference/graph-format.md), Section 9, and the example `examples/stacks/face_age.json`.

## 6. Use a model of `transformers` or `timm`

An image model in a repository of its own on Hugging Face loads by its name. Nothing is converted
or uploaded, and no code of the repository is run.

```bash
pip install "tysirai[vision,vlm]"   # timm, transformers
```

```python
import tysirai

name = "google/vit-base-patch16-224@3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
model = tysirai.load(name)  # cls:logits, cls:probs, cls:label
encoder = tysirai.load(name, task="features")  # features, one vector per image
out = model(images=[image])  # uint8 tensors (3, H, W), of any size
names = model.executor.node("model").class_names  # None when the repository names no classes
label = int(out["cls:label"][0])
print(names[label] if names else label)
```

1. The part after `@` is the full commit of the repository. Without it, the newest commit is taken
   and a warning gives the name to write. Offline (`HF_HUB_OFFLINE=1`), a name without a commit
   takes the one commit in the cache, which can be older than the newest; with several in the cache,
   the error lists them, and you name one. `hf://google/...` and a local folder
   (`file:///path/to/folder`) work too.
2. The images are prepared as the files of the repository say, with the code of the library, so the
   outputs are those of the library.
3. `task` is needed only when the settings of the model do not say what you want. On the
   command line, `tysirai evaluate` has `--task`.
4. Supported are the image classifiers and image encoders that the installed `transformers` or
   `timm` knows, and vision-language models with weights in `safetensors` (see
   [Vision-language models](../guides/vlm.md), Section 1.1). CLIP and SigLIP give the embeddings of
   images and texts ([Other libraries](../guides/other-libraries.md), Section 1.1). Refused, with the reason: a model that
   needs the code of its repository, a quantized model, a model that gives neither classes nor one
   vector for an image (a detector, for example), a folder with an adapter, and a file without some
   of the weights.
5. An image model whose only weights are `pytorch_model.bin` loads too. This is a pickle file,
   which can hold code. It is scanned and read without running it, as in
   [Converting checkpoints](../guides/converting-checkpoints.md), and a file that does not pass is
   refused; there is no option to load it anyway. Weights in several pickle files are refused.
6. Names of `tysirai`, and of an organization that one of your hosts serves, are only looked for
   on those hosts, so a typing error never loads another model.
7. Most repositories of `timm` name no classes, so `class_names` is None and you have the number of
   the class.

`tysirai models get NAME` downloads the files and prints the name with its commit.

To keep such a model as a TysirAI folder, save it:

```python
model.save_pretrained("vit")  # the graph; the weights stay in their repository
model.save_pretrained("vit-full", full=True)  # with the weights: loads without network
again = tysirai.load("file://vit-full")
```

The command is `tysirai models save NAME FOLDER`, with `--full` and `--task`. Both forms check the
SHA-256 of the weights when they load. A model from a local folder is always saved with its weights.
The folder has a draft card, `tysirai_card.draft.yaml`, with the repository, the commit and the
license, and `unknown` for the rest. A folder with a draft cannot be published: complete the card
(the task is that of the graph, `model.document.task`, set before you save) and rename it to
`tysirai_card.yaml`.

## Next

- [Training](../guides/training.md): train a model from a recipe.
- [Adding a model](../guides/adding-a-model.md): port a model from its original code.
