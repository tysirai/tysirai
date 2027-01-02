# TysirAI

<!-- mcp-name: io.github.tysirai/tysirai -->

<p align="center">
  <img alt="TysirAI logo" src="https://raw.githubusercontent.com/tysirai/tysirai/main/docs/assets/logo.svg" width="96">
</p>

<p align="center">
  <a href="https://pypi.org/project/tysirai/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/tysirai?logo=pypi&amp;logoColor=white"></a>
  <a href="https://pypi.org/project/tysirai/"><img alt="PyPI downloads" src="https://img.shields.io/pypi/dm/tysirai?logo=pypi&amp;logoColor=white"></a>
  <a href="https://huggingface.co/tysirai"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-tysirai-FFD21E?logo=huggingface&amp;logoColor=000"></a>
  <a href="https://github.com/tysirai/tysirai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/tysirai/tysirai/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push"></a>
  <a href="https://tysirai.com/docs/"><img alt="Documentation" src="https://img.shields.io/badge/docs-tysirai.com-blue?logo=readthedocs&amp;logoColor=white"></a>
  <a href="https://tysirai.com/"><img alt="Website" src="https://img.shields.io/badge/website-tysirai.com-informational?logo=googlechrome&amp;logoColor=white"></a>
  <a href="https://github.com/tysirai/tysirai/blob/main/pyproject.toml"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/tysirai?logo=python&amp;logoColor=white"></a>
  <a href="https://doi.org/10.5281/zenodo.24922611"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24922611.svg"></a>
  <a href="https://github.com/tysirai/tysirai/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/tysirai/tysirai?logo=github&amp;logoColor=white"></a>
  <a href="https://github.com/tysirai/tysirai/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/tysirai/tysirai?logo=github&amp;logoColor=white"></a>
  <a href="https://github.com/tysirai/tysirai/issues"><img alt="GitHub issues" src="https://img.shields.io/github/issues/tysirai/tysirai?logo=github&amp;logoColor=white"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
  <a href="https://github.com/tysirai/tysirai/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/tysirai/tysirai"></a>
</p>

**One framework from research to deployment.** TysirAI loads the major datasets of a field in a uniform way, runs old and new models (including vision-language models) under one protocol, trains new methods with little code, and reports results that are traceable to their predictions.

Every domain uses the same dataset cards, protocols and run format, from the data to the leaderboard. Models of other libraries are wrapped as nodes rather than rewritten; a model is reimplemented only when its library does not support a needed case (a CUDA or PyTorch version, a device, an export) or its code has no license that allows reuse, and the reimplementation must give the same outputs on its fidelity set.

> **Status:** early development. v0.2.0 is about data: `tysirai.open_dataset` opens a dataset as an object with its splits, folds and protocols, also your own files and datasets of Hugging Face; `tysirai.load` opens image models of `transformers` and `timm` and vision-language models of `transformers` by name; the dataset cards have a new format with the list of all files and the folder tree; recipes validate every N steps, stop early and weight rare classes; and protocols score groups of samples; it pins `tysirai/catalog@v14`. v0.1.9 trains generative models (`objective: flow_matching` or `ddpm` in a recipe), draws their samples with `tysirai sample` and scores them with Fréchet distance and MMD; it describes numeric arrays, lidar scans and their sensors in the dataset cards, converts lidar scans to range images and back, adds a moving average of the weights, label smoothing, Mixup and CutMix to the recipes, and pins `tysirai/catalog@v13`. v0.1.8 adds research tools: `tysirai compare` (paired differences, intervals and tests between runs), `tysirai score` for prediction files made elsewhere, calibration metrics, `tysirai sweep` and `--check` before a long run, LoRA adapters and parameter groups, `tysirai data make` and `tysirai data overlap`, and ONNX export in fp16 and int8; it gives each dataset one name whatever the task, and pins `tysirai/catalog@v12`. v0.1.7 adds a brain MRI topic (the tumor type on the Figshare slices: linear probes of six encoders, zero-shot BiomedCLIP, MedSigLIP and MedGemma 4B, a board with a Space, and an external test on the BDNeuro-MRI images that are no Figshare slice), the Design tab of `tysirai ui` (combine components, draw and train new models, reusable modules), `tysirai search` and `tysirai literature`, LaTeX tables of a paper with `tysirai report`, and protocols that name any fold of a benchmark; it pins `tysirai/catalog@v11`. v0.1.6 adds a retina topic (IDRiD and RFMiD cards, linear probes of six encoders, four boards with 24 probes and a Space), a service layer shared by the CLI, the MCP server and a new HTTP API (`tysirai api`, `tysirai ui`), a card for every metric, board intervals that resample whole patients or subjects, and the second edition of the age board (MAE by gender and race, hashed sample ids, snapshot 2026.2); it pins the catalog it was built for (`tysirai/catalog@v10`). v0.1.5 finishes chest X-ray and medical VQA (the VQA-RAD and SLAKE boards with a Space, chest X-ray snapshot 2026.2), groups the documentation by pack, makes the stability and contribution rules public, and adds the prediction explorer `tysirai runs show` and sharded evaluation `--shard I/N`. v0.1.4 adds a histopathology pack (24 models on NCT-CRC-HE and PatchCamelyon: Midnight-12k, TIAToolbox, QuiltNet and the linear probes of five gated pathology encoders, two boards and a Space), single-label protocols and boards, the linear probe recipe `probe/1` with a feature cache, RAD-DINO with a linear probe on NIH ChestX-ray14, recipes that start from a pretrained checkpoint through a weight map, and the blink recipes of the BlinkVideoMAE paper. v0.1.3 adds a chest X-ray pack (six classifiers checked against their original code, zero-shot VLMs, a board and a Space), visual question answering with the medical VQA pack (VQA-RAD and SLAKE boards), `tysirai export` to ONNX and TensorFlow Lite, a GitHub Action, multi-GPU training with DDP, and lists the MCP server in the MCP Registry. v0.1.2 trains the kinship heads of the voice pack on frozen speaker embeddings (`pairs/1` recipes, with the KinshipVoice card and protocols), adds binary classification metrics, video preprocessing and the blink pack, and trains on video clips with validation and checkpoint selection. v0.1.1 runs graphs as pipelines and services: `tysirai run` runs a graph file with a video or camera source and file or window sinks, serve mode answers many clients with one graph and batches their items, `tysirai doctor` checks a machine and a stack before a run, and nodes can be placed on several devices of any vendor. Stacks gain split and merge nodes and oracle components, and a voice pack adds audio input, speaker models and verification protocols. v0.1.0 added training and composition. `tysirai train` trains a graph from a recipe: CRNN and two PBBN models retrained on MJSynth and SynthText are published with their training records ([training](https://github.com/tysirai/tysirai/blob/main/docs/guides/training.md)). `tysirai.build` composes stacks of published components, such as a face stack with detection, tracking, quality and age, and a prefix cache shares the steps that protocols have in common. The [Facial Age Estimation Leaderboard](https://huggingface.co/spaces/tysirai/Facial-Age-Estimation-Leaderboard) ranks the age models on the official releases of the datasets. Benchmarks name and cite the splits of a dataset, and segmentation metrics come with the ISIC lesion segmentation cards. [Stability](https://github.com/tysirai/tysirai/blob/main/docs/reference/stability.md) says what users can rely on from this version. The earlier versions are in the [changelog](https://github.com/tysirai/tysirai/blob/main/CHANGELOG.md).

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

Python 3.11 or newer and PyTorch 2.6 or newer; the extras for images, such as `vision`, need PyTorch 2.8 (torchvision 0.23).

## Load a published model

```bash
pip install "tysirai[vision]"
```

```python
import torch
import tysirai

model = tysirai.load("tysirai/CRNN-STR@v1").eval()  # from huggingface.co/tysirai, checksums checked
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

TysirAI hosts no data, but for PatchCamelyon (CC0): the dataset cards say where each dataset comes from and under which
terms ([docs/guides/data.md](docs/guides/data.md)). A run keeps every prediction and is identified by what
was evaluated ([docs/guides/evaluation.md](docs/guides/evaluation.md)). The results of the 30 models (22 STR models and 8 VLMs) are on
the [Scene Text Recognition Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard)
([docs/packs/str/results.md](docs/packs/str/results.md)).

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

`from_pretrained` loads registered node types and plain `torch.nn` classes. A graph that names other code (an import path) is refused before that code is imported: read its `config.json`, then pass `trust_code=True` if you trust its author. The commands `validate`, `describe` and `render` follow the same rule, with `--trust-code`.

More in [docs/start/quickstart.md](docs/start/quickstart.md) and [docs/reference/graph-format.md](docs/reference/graph-format.md).
Runnable notebooks are in [tysirai/examples](https://github.com/tysirai/examples).

## What it will do

- **One graph for every model.** A model is a typed graph of modules, declared in JSON. The same graph is trained, evaluated, attached inside larger stacks, and later served.
- **End-to-end stacks.** Published components (a detector, an aligner, an age model, a VLM) are attached into one system, with per-component error attribution.
- **Protocols as configuration.** Splits, preprocessing, metrics and post-processing are versioned files saved with every result.
- **Catalogs, not hosted data.** Dataset and model cards describe where data and weights come from; a local scanner checks your own copy.
- **Leaderboards built from predictions.** Every row is a model of our organization, run by us, with its predictions and uncertainty; snapshots are citable.
- **Old and new methods together.** Classical methods (LBP, SVM), deep models in PyTorch, JAX or ONNX, and VLMs under the same protocol.

## Domains

1. Scene text recognition: 22 STR models and 8 VLMs (zero-shot) on the 18 test sets of `str/benchmark@v1` ([Scene Text Recognition Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard)); 13 dataset cards.
2. Age estimation: MiVOLO v2, 5 VLMs zero-shot and a FairFace age-group model on the real-age and age-group protocols of AgeDB, CACD, FG-NET and UTKFace ([results](https://github.com/tysirai/tysirai/blob/main/docs/packs/age/results.md)); 7 dataset cards and 10 protocols.
3. Face detection: YuNet, RetinaFace MobileNet-0.25, CenterFace and Ultra-Light RFB-640 on `face/wider@v1`, the WIDER FACE validation set ([Face Detection Leaderboard](https://huggingface.co/spaces/tysirai/Face-Detection-Leaderboard)); 1 dataset card and 1 protocol.
4. Chest X-ray, medical VQA and histopathology have boards too ([Chest X-ray](https://huggingface.co/spaces/tysirai/Chest-X-ray-Leaderboard), [Medical VQA](https://huggingface.co/spaces/tysirai/Medical-VQA-Leaderboard) and [Histopathology](https://huggingface.co/spaces/tysirai/Histopathology-Leaderboard) Leaderboards). [Stability](https://github.com/tysirai/tysirai/blob/main/docs/reference/stability.md), Section 5, lists every pack and its status.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Every change is a pull request that closes one issue.

## Links

- Examples: [tysirai/examples](https://github.com/tysirai/examples), notebooks pinned to a release and run by CI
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

Each release also has its own version DOI on Zenodo (v0.1.7: [10.5281/zenodo.25659785](https://doi.org/10.5281/zenodo.25659785)). Cite the version DOI when a result depends on the exact code behind it. GitHub's "Cite this repository" button reads [CITATION.cff](https://github.com/tysirai/tysirai/blob/main/CITATION.cff).

## License

TysirAI is released under the [Apache License 2.0](LICENSE). Models and datasets referenced by the framework keep their own licenses, which are recorded in their cards.

Some model repositories under [huggingface.co/tysirai](https://huggingface.co/tysirai) hold weights published by others under a license that allows it; their cards credit the authors and link the original. If you are an author of such weights or the owner of a dataset named in a card, and want a copy removed or its credit changed, open an [issue](https://github.com/tysirai/tysirai/issues/new) that names the repository.

## Contributors

Thank you to all the people who have contributed to TysirAI.

[![Contributors](https://contrib.rocks/image?repo=tysirai/tysirai)](https://github.com/tysirai/tysirai/graphs/contributors)
