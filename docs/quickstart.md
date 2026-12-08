# Quickstart

This page takes you from install to a validated, running and saved model graph.

## 1. Install

```bash
pip install tysirai
tysirai --version
```

From source (for development, or before a release is on PyPI):

```bash
git clone --recurse-submodules https://github.com/tysirai/tysirai
cd tysirai
pip install .
```

With uv, run `uv sync` instead, and prefix the commands below with `uv run` (for example
`uv run tysirai --version`), or activate `.venv` first. `uv sync` installs the CPU build of
PyTorch; for a GPU, see [the GPU setup](../CONTRIBUTING.md#setup).

TysirAI needs Python 3.11 or newer and PyTorch 2.4 or newer.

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
tysirai describe classifier.json
tysirai render classifier.json --format mermaid
```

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
files.

## 5. Load a model by name

Published models are loaded by logical name, through the hosts of `~/.tysirai/config.yaml`
(by default a local store in `~/.tysirai/store`, then Hugging Face):

```python
import tysirai

model = tysirai.load("tysirai/<name>@v1")
print(model.loaded_from)  # tysirai/<name>@v1
```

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

- [The graph format](graph-format.md): every field, node kinds, port types and versions.
- More examples: the [`examples/`](../examples) folder.
