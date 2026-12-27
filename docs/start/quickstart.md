# Quickstart

This page takes you from install to a validated, running and saved model graph.

## 1. Install

```bash
pip install tysirai
tysirai --version
```

TysirAI needs Python 3.11 or newer and PyTorch 2.6 or newer (2.8 with the `vision` extra). [Installation](installation.md)
gives the extras, the GPU setup and the install from source.

## 2. Write a graph

A model is a graph of nodes declared in JSON (or YAML). Save this as `classifier.json`:

```json
{
  "schema": "graph/1",
  "inputs": {"x": "features"},
  "nodes": {
    "proj": {"type": "torch.nn.Linear", "args": {"in_features": 16, "out_features": 8}, "inputs": {"x": "x"}},
    "act":  {"type": "torch.nn.ReLU", "inputs": {"x": "proj:out"}},
    "head": {"type": "cls.LinearHead@1", "args": {"in_features": 8, "num_classes": 3},
             "inputs": {"features": "act:out"}}
  },
  "outputs": {"cls:probs": "head:probs", "cls:label": "head:label"}
}
```

- `inputs` names the graph inputs and their types.
- Each node has a `type`, constructor `args`, and `inputs` bound to a graph input or to `node:port`.
- `outputs` gives public names to node outputs.

## 3. Validate and look at it

```bash
tysirai validate classifier.json
tysirai validate classifier.json --shape x=16    # also try each node on inputs of 16 values
tysirai describe classifier.json
tysirai render classifier.json --format mermaid
```

The Mermaid output of `render` is drawn by the docs (and by GitHub); for `classifier.json`:

<!-- graph: examples/quickstart.json -->
```mermaid
flowchart LR
  i0(["x: features"])
  n0["proj<br/>torch.nn.Linear"]
  n1["act<br/>torch.nn.ReLU"]
  n2["head<br/>cls.LinearHead@1"]
  i0 -- "x" --> n0
  n0 -- "out -> x" --> n1
  n1 -- "out -> features" --> n2
  o0(["cls:probs"])
  n2 -- "probs" --> o0
  o1(["cls:label"])
  n2 -- "label" --> o1
```
<!-- /graph -->

Validation loads no weights. Errors name the node and the field, for example
`nodes.head.inputs.features: required input is not bound`.

## 4. Run, save and load it in Python

```python
import torch
from tysirai.core.model import GraphModel

model = GraphModel("classifier.json")
out = model(x=torch.randn(4, 16))
print(out["cls:probs"].shape, out["cls:label"])

model.save_pretrained("my-classifier")  # config.json, model.safetensors, tysirai.json
same = GraphModel.from_pretrained("my-classifier")
```

`from_pretrained` checks the SHA-256 of `config.json` and `model.safetensors` before reading them, and never loads pickle
files. It allows only registered node types and plain `torch.nn` classes, as `tysirai.load` does (section 5): a graph
that names other code needs `trust_code=True`. `tysirai validate`, `describe` and `render` refuse such a graph too,
unless `--trust-code` is given.

## 5. Load a model by name

Published models are loaded by logical name, through the hosts of `~/.tysirai/config.yaml`
(by default a local store in `~/.tysirai/store`, then Hugging Face):

```python
import tysirai

model = tysirai.load("tysirai/CRNN-STR@v1")
print(model.loaded_from)  # tysirai/CRNN-STR@v1
```

The model is in evaluation mode; up to v0.1.7 it was in training mode, so add `.eval()` there before you predict.

A name without a version gives the latest version, with a warning: write the version to keep
it when a newer one is published.

Every name, with or without a version, comes from the first host in the configuration that has
it. A version is frozen on each host, but two hosts can hold different files under the same
name. `model.provenance` records the host and the SHA-256 of every file.

Building a graph runs the code it names, and a published graph comes from its publisher. So
`tysirai.load` allows only registered node types and plain `torch.nn` classes, and refuses
anything else before importing it. Read the `config.json` of the model, then pass
`trust_code=True` if you trust the publisher.

From the command line, `tysirai models get tysirai/<name>@v1` downloads
the model into the local cache and prints its folder and resolved version.

## Next

- [Using a published model](using-models.md): load a model by name, run it, evaluate it.
- [The graph format](../reference/graph-format.md): every field, node kinds, port types and versions.
- More examples: the [`examples/`](https://github.com/tysirai/tysirai/tree/main/examples) folder.
