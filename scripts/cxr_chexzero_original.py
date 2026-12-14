"""Run the original CheXzero: the token ids of our prompts, and the check of our port.

    python scripts/cxr_chexzero_original.py tokens CHEXZERO_SRC OUT_JSON
    python scripts/cxr_chexzero_original.py check CHEXZERO_SRC WEIGHTS_DIR FIDELITY_DIR

The script runs in its own environment with torch, torchvision, PIL and the requirements of
`zero_shot.py` of rajpurkarlab/CheXzero, not with TysirAI. `CHEXZERO_SRC` is a clone of that
repository at commit 5c341db0; `WEIGHTS_DIR` holds the 10 checkpoints of its README
(`best_*.pt`), whose predictions the README averages.

1. `tokens` writes, for each finding of `cxr/nih14@v1`, the pair of prompts of the CheXzero
   notebook (`"{}"`, `"no {}"`, with the finding in words) and their token ids by `clip.tokenize`
   of the repository, without the padding.
2. `check` scores the images of a fidelity set (`inputs.safetensors`, uint8 `(B, 3, H, W)`)
   with the original code and compares them with the expected outputs of our port: each image
   is prepared as `data_process.preprocess` and `zero_shot.make` prepare it, each checkpoint is
   run by `zero_shot.run_softmax_eval`, and the predictions of the checkpoints are averaged
   over the sorted file names, as `ensemble_models` of the notebook does.

Three changes are needed to run the code of 2022 with current libraries; they do not change
its arithmetic:

1. `load_clip(pretrained=True)` builds the network with `clip.load("ViT-B/32")`, which
   downloads the OpenAI weights first; the same float32 network is built from the checkpoint
   itself with `model.build_model(...).float()` of the repository.
2. Pillow 10 removed `Image.ANTIALIAS`; `preprocess` gets its value, `Image.LANCZOS`.
3. torchvision 0.11, the version of the repository, resizes a tensor without anti-aliasing;
   later versions anti-alias by default, so the `Resize` of `make` gets `antialias=False`.

Built on: the CheXzero repository, torch, torchvision, PIL, numpy, safetensors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
    "Hernia",
]  # fmt: skip
PAIR = ("{}", "no {}")  # cxr_pair_template of notebooks/zero_shot.ipynb
LABELS = [f.replace("_", " ") for f in FINDINGS]


def _import(src: str):  # the modules of the repository
    sys.path.insert(0, src)
    from PIL import Image

    Image.ANTIALIAS = Image.LANCZOS  # type: ignore[attr-defined]  # removed in Pillow 10
    import clip
    import data_process
    import zero_shot
    from model import build_model

    return clip, data_process, zero_shot, build_model


def tokens(src: str, out: str) -> None:
    clip, *_ = _import(src)
    prompts = [[PAIR[0].format(label), PAIR[1].format(label)] for label in LABELS]
    ids = clip.tokenize([p for pair in prompts for p in pair])
    found = [[int(t) for t in row if t != 0] for row in ids]
    info = {"findings": FINDINGS, "prompts": prompts, "tokens": found}
    Path(out).write_text(json.dumps(info), encoding="utf-8")
    print(len(found), "prompts;", max(len(t) for t in found), "ids at most")


def check(src: str, weights: str, fidelity: str) -> None:
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize

    _, data_process, zero_shot, build_model = _import(src)
    images = next(iter(load_file(f"{fidelity}/inputs.safetensors").values()))
    expected = load_file(f"{fidelity}/expected.safetensors")["multilabel:probs"]
    # img_to_hdf5: an RGB image, preprocess to 320, stored as float32 (320, 320)
    prepared = [
        np.asarray(
            data_process.preprocess(Image.fromarray(i.permute(1, 2, 0).numpy()), 320),
            dtype=np.float32,
        )
        for i in images
    ]
    transform = Compose(
        [
            Normalize((101.48761, 101.48761, 101.48761), (83.43944, 83.43944, 83.43944)),
            Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=False),
        ]
    )
    # CXRTestDataset: the image repeated on 3 channels, then the transform; batch size 1
    loader = [
        {"img": transform(torch.from_numpy(np.repeat(p[None], 3, axis=0)))[None]} for p in prepared
    ]
    predictions = []
    for path in sorted(Path(weights).glob("*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(state).float().eval()
        predictions.append(zero_shot.run_softmax_eval(model, loader, LABELS, PAIR))
    probs = torch.from_numpy(np.mean(predictions, axis=0))
    diff = (probs.double() - expected.double()).abs().max().item()
    print(f"multilabel:probs: max abs difference {diff:.3g} over {len(images)} images, "
          f"{len(predictions)} checkpoints")  # fmt: skip


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"tokens": tokens, "check": check}[command](*args)
