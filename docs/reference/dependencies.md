# Dependencies and their licenses

The packages that `pyproject.toml` names, with the license that each package declares in its
metadata, as [pip-licenses](https://github.com/raimon49/pip-licenses) reads it. "core" is
installed with `pip install tysirai`; the other names are the extras (`pip install
"tysirai[vision]"`). The packages that these packages install in turn are not listed:
`pip-licenses` lists them in any environment. Code ported into TysirAI is in the `NOTICE`
file, and the terms of models and datasets are in their cards.

This page is written by `scripts/dependency_licenses.py` and checked in CI.

| Package | License | Installed by |
|---|---|---|
| [accelerate](https://github.com/huggingface/accelerate) | Apache; Apache Software License | vlm, train |
| [ai-edge-litert](https://developers.google.com/edge/litert) | Apache Software License | tflite |
| [av](https://pyav.basswood.io) | BSD-3-Clause | video |
| [datasets](https://github.com/huggingface/datasets) | Apache 2.0; Apache Software License | train, data, ui, generate |
| [diffusers](https://github.com/huggingface/diffusers) | Apache 2.0 License; Apache Software License | generate |
| [fastapi](https://github.com/fastapi/fastapi) | MIT | api, ui |
| [fiftyone](https://github.com/voxel51/fiftyone) | Apache; Apache Software License | ui |
| [filelock](https://github.com/tox-dev/filelock) | MIT | core |
| [fsspec](https://github.com/fsspec/filesystem_spec) | BSD-3-Clause | core |
| [gdown](https://github.com/wkentaro/gdown) | MIT; MIT License | data |
| [h5py](https://www.h5py.org/) | BSD-3-Clause | matlab |
| [httpx](https://github.com/encode/httpx) | BSD-3-Clause | dev |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Apache Software License; Apache-2.0 | core |
| [ImageHash](https://github.com/JohannesBuchner/imagehash) | BSD-2-Clause | data |
| [mcp](https://modelcontextprotocol.io) | MIT; MIT License | mcp |
| [mlflow](https://mlflow.org) | Apache Software License | mlflow |
| [mypy](https://www.mypy-lang.org/) | MIT | dev |
| [numpy](https://numpy.org) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | core |
| [onnx](https://onnx.ai/) | Apache-2.0 | onnx, tflite |
| [onnxruntime](https://onnxruntime.ai) | MIT License | face, onnx, tflite |
| [onnxscript](https://microsoft.github.io/onnxscript/) | MIT License | onnx, tflite |
| [opencv-python-headless](https://github.com/opencv/opencv-python) | Apache 2.0; Apache Software License | face |
| [packaging](https://github.com/pypa/packaging) | Apache-2.0 OR BSD-2-Clause | core |
| [peft](https://github.com/huggingface/peft) | Apache; Apache Software License | peft |
| [picklescan](https://github.com/mmaitre314/picklescan) | MIT License | core |
| [pillow](https://python-pillow.org) | MIT-CMU | vision, seg, matlab, cxr, video, vlm, train, data, mcp, generate |
| [platformdirs](https://github.com/tox-dev/platformdirs) | MIT | core |
| [pre_commit](https://github.com/pre-commit/pre-commit) | MIT | dev |
| [pycocotools](https://github.com/ppwwyyxx/cocoapi) | FreeBSD | dev |
| [pydantic](https://github.com/pydantic/pydantic) | MIT | core |
| [pytest](https://docs.pytest.org/en/latest/) | MIT | dev |
| [pytest-cov](https://pytest-cov.readthedocs.io/en/latest/changelog.html) | MIT | dev |
| [python-calamine](https://github.com/dimastbk/python-calamine) | MIT | data |
| [PyYAML](https://pyyaml.org/) | MIT; MIT License | core |
| [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) | MIT | text, report, ui |
| [regex](https://github.com/mrabarnett/mrab-regex) | Apache-2.0 AND CNRI-Python | core |
| [rich](https://github.com/Textualize/rich) | MIT; MIT License | core |
| [ruff](https://docs.astral.sh/ruff) | MIT | dev |
| [safetensors](https://github.com/huggingface/safetensors) | Apache Software License | core |
| [scikit-image](https://scikit-image.org) | BSD License | cxr |
| [scikit-learn](https://scikit-learn.org) | BSD-3-Clause | cxr, audio, data, report |
| [scipy](https://scipy.org/) | BSD License | face, seg, data, report |
| [soundfile](https://github.com/bastibe/python-soundfile) | BSD 3-Clause License; BSD License | audio, dev |
| [speechbrain](https://speechbrain.github.io/) | Apache Software License; Apache-2.0 | audio |
| [starlette](https://github.com/Kludex/starlette) | BSD-3-Clause | api, ui |
| [supervision](https://github.com/roboflow/supervision) | MIT | tracking |
| [timm](https://github.com/huggingface/pytorch-image-models) | Apache Software License; Apache-2.0 | vision, cxr |
| [torch](https://pytorch.org) | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | core |
| [torchaudio](https://github.com/pytorch/audio) | BSD License | audio |
| [torchmetrics](https://github.com/Lightning-AI/torchmetrics) | Apache Software License; Apache-2.0 | generate |
| [torchvision](https://github.com/pytorch/vision) | BSD | vision, cxr, video, vlm, train |
| [transformers](https://github.com/huggingface/transformers) | Apache 2.0 License | cxr, audio, video, vlm |
| [typer](https://github.com/fastapi/typer) | MIT | core |
| [types-PyYAML](https://github.com/python/typeshed) | Apache-2.0 | dev |
| [uvicorn](https://uvicorn.dev/) | BSD-3-Clause | api, ui |
| [xpustat](https://github.com/Bekhouche/xpustat) | MIT; MIT License | monitor |
