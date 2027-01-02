# Installation

TysirAI needs Python 3.11 or newer and PyTorch 2.6 or newer; the extras for images, such as `vision`, need PyTorch 2.8 (torchvision 0.23). It is tested on Linux and Windows.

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
| `face` | OpenCV (4.14 or 5), onnxruntime, SciPy | the face nodes (detection, alignment) and the WIDER FACE labels |
| `seg` | scipy, Pillow | HD95 of the segmentation metrics and the ISIC label reader |
| `matlab` | h5py, Pillow | the MATLAB v7.3 slice files of the Figshare brain tumor dataset ([brain pack](../packs/brain/index.md)) |
| `tracking` | supervision | face tracking in the [face demo](../packs/face/demo.md) |
| `cxr` | scikit-learn, scikit-image, torchvision, Pillow, timm, transformers | the [chest X-ray pack](../packs/cxr/index.md): multi-label AUROC, the TorchXRayVision resizer, BiomedCLIP, CheXzero |
| `audio` | scikit-learn, soundfile, SpeechBrain, torchaudio, transformers | the speaker models and kinship heads of the [voice pack](../packs/voice/index.md) |
| `video` | PyAV, transformers, torchvision, Pillow | decoding clips and the VideoMAE processor ([Video nodes](../guides/video.md)) |
| `vlm` | transformers, accelerate, torchvision, Pillow | vision-language models ([VLMs](../guides/vlm.md)), and the models loaded with transformers: the FairFace age classifier, the DINOv2 encoders |
| `data` | datasets | reading the parquet copies of the datasets ([Datasets](../guides/data.md)) |
| `train` | accelerate, datasets, torchvision, Pillow | `tysirai train` ([Training](../guides/training.md)) |
| `report` | SciPy, rapidfuzz, scikit-learn | `tysirai leaderboard build` ([Leaderboards](../reference/leaderboards.md)): the predictions are scored again |
| `mcp` | the MCP SDK, Pillow | `tysirai mcp` ([MCP server](../guides/mcp.md)) |
| `ui` | FiftyOne, datasets, rapidfuzz, FastAPI, uvicorn | `tysirai runs show` ([Prediction explorer](../guides/explorer.md)) and `tysirai ui` ([Page and HTTP API](../guides/ui.md)); with `face`, OpenCV 4 |
| `api` | FastAPI, uvicorn | `tysirai api`, the HTTP API ([Page and HTTP API](../guides/ui.md)) |
| `onnx` | onnx, onnxscript, onnxruntime | `tysirai export` to ONNX ([Exporting a model](../guides/export.md)) |
| `tflite` | onnx, onnxscript, onnxruntime, ai-edge-litert | `tysirai export --to tflite` ([Exporting a model](../guides/export.md)) |
| `monitor` | xpustat | the energy counter of the device in `tysirai benchmark-latency` |
| `mlflow` | MLflow | `tysirai train --track mlflow`: training curves in the MLflow UI ([Training](../guides/training.md), Section 3.2) |
| `peft` | peft | `adapter` in a recipe: LoRA adapters ([Training](../guides/training.md), Section 1.6) |
| `generate` | diffusers, datasets, pillow, torchmetrics | `objective: {type: ddpm}` in a recipe: the noise schedules; `tysirai sample`: the solvers and the files ([Training](../guides/training.md), Sections 1.8 and 1.9); the metrics `frechet` and `mmd` |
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

TysirAI names no GPU vendor in its code: `tysirai.devices` finds the device module of PyTorch
for each device type. Without `--device`, a command uses the first available of `cuda`, `npu`,
`xpu` and `mps`, else the CPU.

| GPU | PyTorch build | Device | Checked |
|---|---|---|---|
| NVIDIA | CUDA build | `cuda` | yes (L4, CUDA 13.2, PyTorch 2.15) |
| AMD | ROCm build from pytorch.org | `cuda` (ROCm keeps the name) | yes (Radeon RX 7900 XTX, ROCm 7.2, PyTorch 2.9) |
| Huawei Ascend | PyTorch with `torch_npu` from Huawei | `npu` | no, not tested yet |
| Intel | XPU build | `xpu` | no, not tested yet |
| Apple | the macOS wheel | `mps` | no, not tested yet |

The run record gives the device name and its runtime (`cuda`, `hip`, `xpu` or `torch_npu`), so a
result says on which hardware it was measured. A checkpoint keeps the random state of every
available device type, and a checkpoint written before 0.1.1 still resumes.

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

[Datasets](../guides/data.md), Section 3, lists every setting.

## 5. Checking a downloaded release

From 0.1.3 on, the wheel and the source archive of each release (on PyPI and on the [GitHub release](https://github.com/tysirai/tysirai/releases)) carry a signed build provenance attestation: a [Sigstore](https://www.sigstore.dev/) signature that ties the file to the release workflow of `tysirai/tysirai` and to the commit it was built from. To check a file you downloaded:

```bash
gh attestation verify tysirai-0.2.0-py3-none-any.whl --repo tysirai/tysirai \
  --signer-workflow tysirai/tysirai/.github/workflows/release.yml
```

## 6. The same installation on a cluster

A cluster job often runs on a node without network, and a result is only comparable when it
was made with the same versions. The steps below were followed on Linux with an NVIDIA L4, from
an empty environment to a `tysirai evaluate` without network, whose metrics were those of the
published board run.

1. **A fixed version with its extras.** Name the version and every extra the job needs: on
   Linux, the PyTorch wheels of PyPI are CUDA builds. A pack that reads local copies needs
   `data`, and some packs need more (the brain pack reads MATLAB files with `matlab`); a missing
   extra is named in the error.

   ```bash
   python -m venv venv && . venv/bin/activate
   pip install "tysirai[vision,data,matlab]==0.2.0"
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   pip freeze > requirements-lock.txt   # the same packages for the next environment
   ```

2. **Shared cache folders.** Put the settings, the models, the catalog and the Hugging Face
   files on a disk that the nodes see, and set the same variables in the job:

   ```bash
   export TYSIRAI_HOME=/shared/tysirai/home TYSIRAI_CACHE=/shared/tysirai/cache
   export HF_HOME=/shared/tysirai/hf
   ```

3. **Downloads before the job,** on a machine with network: the catalog of the release, each
   model of the job, and the scan of the local copies of the datasets.

   ```bash
   tysirai catalog refresh
   tysirai models get tysirai/RadImageNet-ResNet50-Figshare@v1
   tysirai data scan /shared/data/figshare-by-patient
   ```

4. **The job without network.** `HF_HUB_OFFLINE=1` makes every read come from the caches; a
   file that is missing fails at once instead of waiting for the network.

   ```bash
   export HF_HUB_OFFLINE=1
   tysirai evaluate tysirai/RadImageNet-ResNet50-Figshare@v1 --protocol brain/figshare@v1 \
     --device cuda --json
   ```

5. **The versions of a record.** From 0.1.8 on, `environment.packages` of `run.json` and
   `train.json` has the version of every installed package that TysirAI depends on, directly
   or not; `environment.libraries.tysirai` is the version of TysirAI and `catalog` the catalog
   that the run read. To install them again:

   ```bash
   python -c "import json, sys; p = json.load(open(sys.argv[1]))['environment']['packages']
   print('\n'.join(f'{n}=={v}' for n, v in sorted(p.items())))" run.json > requirements-run.txt
   pip install "tysirai[vision,data]==<version>" -r requirements-run.txt
   ```

   The list names no package of your own, so a package that only your job uses must be added
   by hand. PyTorch is recorded without its build (`2.16.0`, not `2.16.0+cu132`): on Windows,
   install it first from the index of Section 2.

## Next

- [Quickstart](quickstart.md): write, validate, run and save a graph.
- [Using a published model](using-models.md): load a model by name, run it, evaluate it.
