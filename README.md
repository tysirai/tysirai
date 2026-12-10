# TysirAI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24922611.svg)](https://doi.org/10.5281/zenodo.24922611)

**One framework from research to deployment.** TysirAI loads the major datasets of a field in a uniform way, runs old and new models (including vision-language models) under one protocol, trains new methods with little code, and reports results that are traceable to their predictions.

> **Status:** early development. v0.0.9 adds what the comparative STR study needs: ABINet trained on MJSynth and SynthText, rebuilt locally from the authors' checkpoint and ranked on the [STR Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard), Qwen3-VL-32B in FP8 over several GPUs, a latency benchmark, and evaluation on a subset of the datasets or with node arguments changed. v0.0.8 added face detection: YuNet, RetinaFace, CenterFace and Ultra-Light on the WIDER FACE validation set, on the [Face Detection Leaderboard](https://huggingface.co/spaces/tysirai/Face-Detection-Leaderboard) ([results](https://github.com/tysirai/tysirai/blob/main/docs/face-detection-results.md)). v0.0.7 added an MCP server, so agent frameworks can use the models as tools ([docs/mcp.md](https://github.com/tysirai/tysirai/blob/main/docs/mcp.md)). v0.0.6 added age estimation: MiVOLO v2, five VLMs zero-shot and a FairFace age-group model on the age protocols of AgeDB, CACD, FG-NET and UTKFace ([results](https://github.com/tysirai/tysirai/blob/main/docs/age-results.md)). v0.0.5 put 25 scene text recognition models on the [STR Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard): 18 STR models, among them PARSeq, CLIP4STR, MAERec, MGP-STR and ABINet, and 7 vision-language models evaluated zero-shot on 18 test sets, with confidence intervals and rank groups. Training comes in a later release.

## Install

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
PyTorch; for a GPU, see [the GPU setup](CONTRIBUTING.md#setup).

Python 3.11 or newer and PyTorch 2.4 or newer.

## Load a published model

```bash
pip install "tysirai[vision]"
```

```python
import torch
import tysirai

model = tysirai.load("tysirai/CRNN-STR@v1")  # from huggingface.co/tysirai, checksums checked
images = torch.randint(0, 256, (1, 3, 32, 100), dtype=torch.uint8)  # a batch of images (B, C, H, W)
print(model(images=images)["text:labels"])
```

The published models are listed in the collection
[TysirAI STR models](https://huggingface.co/collections/tysirai/tysirai-str-models-6b109b8f57307b60fc08e4b9).
Each card cites the original paper and code and gives the licenses. `tysirai models check NAME`
runs a model on its fidelity set.

## Evaluate on the STR benchmark

```bash
pip install "tysirai[vision,data,text]"
tysirai data scan /path/to/your/str-datasets     # find and check your local copies
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --device cuda
```

TysirAI hosts no data: the dataset cards say where each dataset comes from and under which
terms ([docs/data.md](docs/data.md)). A run keeps every prediction and is identified by what
was evaluated ([docs/evaluation.md](docs/evaluation.md)). The results of the 30 models (22 STR models and 8 VLMs) are on
the [Scene Text Recognition Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard)
([docs/str-results.md](docs/str-results.md)).

## Quickstart

A model is a graph of nodes declared in JSON or YAML:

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

```bash
tysirai validate classifier.json      # no weights loaded; errors name the node and the field
tysirai describe classifier.json      # public inputs, outputs and parameters
tysirai render classifier.json -f mermaid
```

```python
import torch
from tysirai.core.model import GraphModel

model = GraphModel("classifier.json")
out = model(x=torch.randn(4, 16))
model.save_pretrained("my-classifier")  # config.json, model.safetensors, tysirai.json
same = GraphModel.from_pretrained("my-classifier")
```

More in [docs/quickstart.md](docs/quickstart.md) and [docs/graph-format.md](docs/graph-format.md).

## What it will do

- **One graph for every model.** A model is a typed graph of modules, declared in JSON. The same graph is trained, evaluated, attached inside larger stacks, and later served.
- **End-to-end stacks.** Published components (a detector, an aligner, an age model, a VLM) are attached into one system, with per-component error attribution.
- **Protocols as configuration.** Splits, preprocessing, metrics and post-processing are versioned files saved with every result.
- **Catalogs, not hosted data.** Dataset and model cards describe where data and weights come from; a local scanner checks your own copy.
- **Leaderboards built from predictions.** Every row is a model of our organization, run by us, with its predictions and uncertainty; snapshots are citable.
- **Old and new methods together.** Classical methods (LBP, SVM), deep models in PyTorch, JAX or ONNX, and VLMs under the same protocol.

## First domains

1. Scene text recognition: 22 STR models and 8 VLMs (zero-shot) on the 18 test sets of `str/benchmark@v1` ([Scene Text Recognition Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard)); 13 dataset cards.
2. Age estimation: MiVOLO v2, 5 VLMs zero-shot and a FairFace age-group model on the real-age and age-group protocols of AgeDB, CACD, FG-NET and UTKFace ([results](https://github.com/tysirai/tysirai/blob/main/docs/age-results.md)); 7 dataset cards and 10 protocols.
3. Face detection: YuNet, RetinaFace MobileNet-0.25, CenterFace and Ultra-Light RFB-640 on `face/wider@v1`, the WIDER FACE validation set ([Face Detection Leaderboard](https://huggingface.co/spaces/tysirai/Face-Detection-Leaderboard)); 1 dataset card and 1 protocol.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Every change is a pull request that closes one issue.

## Links

- Hugging Face: [huggingface.co/tysirai](https://huggingface.co/tysirai)
- Website: [tysirai.com](https://tysirai.com)

## Citation

If you use TysirAI, please cite it with its concept DOI, which names all versions:

> Bekhouche, S. E. (2026). *TysirAI* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24922611

```bibtex
@software{bekhouche_tysirai,
  author    = {Bekhouche, Salah Eddine},
  title     = {TysirAI},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24922611},
  url       = {https://doi.org/10.5281/zenodo.24922611}
}
```

Each release also has its own version DOI on Zenodo (v0.0.6: [10.5281/zenodo.24922612](https://doi.org/10.5281/zenodo.24922612)). Cite the version DOI when a result depends on the exact code behind it. GitHub's "Cite this repository" button reads [CITATION.cff](https://github.com/tysirai/tysirai/blob/main/CITATION.cff).

## License

TysirAI is released under the [Apache License 2.0](LICENSE). Models and datasets referenced by the framework keep their own licenses, which are recorded in their cards.
