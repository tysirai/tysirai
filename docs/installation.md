# Installation

TysirAI needs Python 3.11 or newer and PyTorch 2.4 or newer. It is tested on Linux and Windows.

## 1. From PyPI

```bash
pip install tysirai
tysirai --version
```

The base install validates, runs, saves and loads graphs, and downloads published models. The
model families, the evaluation and the training need extras:

```bash
pip install "tysirai[vision,text]"    # STR models and str/benchmark@v1
```

| Extra | Installs | Needed for |
|---|---|---|
| `vision` | torchvision, Pillow, timm | image models: the STR nodes, the age nodes, image inputs |
| `text` | rapidfuzz | the text metrics of the STR protocols |
| `face` | OpenCV, SciPy | the face nodes (detection, alignment) and the WIDER FACE labels |
| `seg` | medpy, Pillow | HD95 of the segmentation metrics and the ISIC label reader |
| `tracking` | supervision | face tracking in the [face demo](face-demo.md) |
| `vlm` | transformers, accelerate, torchvision, Pillow | vision-language models ([VLMs](vlm.md)) |
| `data` | datasets | reading the parquet copies of the datasets ([Datasets](data.md)) |
| `train` | accelerate, datasets, torchvision, Pillow | `tysirai train` ([Training](training.md)) |
| `report` | SciPy, rapidfuzz | `tysirai leaderboard build` ([Leaderboards](leaderboards.md)) |
| `mcp` | the MCP SDK, Pillow | `tysirai mcp` ([MCP server](mcp.md)) |
| `dev` | pytest, ruff, mypy, pre-commit | working on TysirAI itself |

Extras combine: `pip install "tysirai[vision,text,data]"` evaluates the STR models on local
copies of the STR datasets. A command that needs a missing extra says which one to install.

## 2. GPU

`pip install tysirai` installs PyTorch from PyPI. On Linux, those wheels are built with CUDA; on
Windows and macOS they are CPU builds. For a GPU on Windows, install PyTorch first from the CUDA
index given by the install selector of [pytorch.org](https://pytorch.org/get-started/locally/),
then TysirAI:

```bash
pip install torch torchvision --index-url <index from pytorch.org>
pip install "tysirai[vision,text]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. From source

For development, or for a change that is not released yet:

```bash
git clone --recurse-submodules https://github.com/tysirai/tysirai
cd tysirai
pip install -e ".[vision,text]"
```

`catalog/` is a submodule: the core catalog of dataset cards, protocols, boards and model
configurations. With uv, `uv sync --extra vision --extra text` installs the CPU build of
PyTorch; the
[contributing guide](https://github.com/tysirai/tysirai/blob/main/CONTRIBUTING.md#setup)
shows how to use a GPU build with uv.

## 4. Where TysirAI keeps its files

| What | Default | Change it with |
|---|---|---|
| Settings (`config.yaml`) and the local store | `~/.tysirai` | `TYSIRAI_HOME` |
| Downloaded models and the core catalog | the user cache folder of the platform | `TYSIRAI_CACHE` |
| Evaluation runs | `~/.tysirai/runs` | `TYSIRAI_RUNS` |
| Local copies of datasets | where they are; `tysirai data scan` records them | `data_roots` in `config.yaml` |

[Datasets](data.md), Section 3, lists every setting.

## Next

- [Quickstart](quickstart.md): write, validate, run and save a graph.
- [Using a published model](using-models.md): load a model by name, run it, evaluate it.
