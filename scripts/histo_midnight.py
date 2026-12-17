"""Stage Kaiko Midnight-12k, a pathology encoder, for the histopathology pack (#362).

    python scripts/histo_midnight.py SNAPSHOT_DIR STAGING_DIR

`SNAPSHOT_DIR` is the Hub snapshot of kaiko-ai/midnight at `COMMIT` (`config.json` and
`model.safetensors`). The script writes the model folder `Midnight-12k` into `STAGING_DIR`: the
graph (`histo.Preprocess@1`, `histo.DINOv2@1`), the weights, a fidelity set of 8 synthetic
patches and the card. It then runs the original model (transformers `AutoModel` and the
torchvision transforms of its README) on the same patches and stops if the features differ by
more than the tolerance.

Built on: torch, torchvision, transformers, and the nodes of `tysirai.packs.histo`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

NAME = "Midnight-12k"
REPO = "kaiko-ai/midnight"
COMMIT = "adc6b15679c981cce6f9b018bbad09d16eeeda9f"
PAPER = (
    "Karasikov et al., Training state-of-the-art pathology foundation models with orders of "
    "magnitude less data, arXiv:2504.05186"
)
TOLERANCES = {"features": {"atol": 1e-3}}
META = {  # keys of config.json that describe the file or the backbone API, not the network
    "architectures", "model_type", "out_features", "out_indices", "stage_names",
    "torch_dtype", "transformers_version", "reshape_hidden_states", "apply_layernorm",
}  # fmt: skip


def graph(config: dict) -> dict:
    return {
        "schema": "graph/1",
        "task": "medical/histopathology/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "histo.Preprocess@1", "args": {"size": 224},
                    "inputs": {"images": "images"}},
            "enc": {"type": "histo.DINOv2@1", "args": {"config": config},
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }  # fmt: skip


def synthetic_patches(n: int = 8, size: int = 96) -> torch.Tensor:
    """RGB patches in pink and purple with round blobs and noise, PCam size (96 x 96)."""
    g = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    pink, purple = torch.tensor([0.93, 0.62, 0.78]), torch.tensor([0.42, 0.25, 0.60])
    out = []
    for _ in range(n):
        mask = torch.zeros(size, size)
        for cx, cy, r in (torch.rand(6, 3, generator=g) * torch.tensor([2, 2, 0.15]) - 1).tolist():
            mask = mask + torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.02 + abs(r)))
        mask = mask.clamp(0, 1)
        image = pink[:, None, None] * (1 - mask) + purple[:, None, None] * mask
        image = image + 0.04 * torch.randn(3, size, size, generator=g)
        out.append((image.clamp(0, 1) * 255).round().to(torch.uint8))
    return torch.stack(out).contiguous()


def original(snapshot: Path, images: torch.Tensor) -> torch.Tensor:
    """The features of the original model, as its README computes them."""
    from torchvision.transforms import v2
    from torchvision.transforms.functional import to_pil_image
    from transformers import AutoModel

    transform = v2.Compose(
        [
            v2.Resize(224),
            v2.CenterCrop(224),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),  # ToTensor, which v2 deprecates
            v2.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    model = AutoModel.from_pretrained(snapshot).eval()
    batch = torch.stack([transform(to_pil_image(image)) for image in images])
    with torch.inference_mode():
        tokens = model(batch).last_hidden_state
    return torch.cat([tokens[:, 0, :], tokens[:, 1:, :].mean(1)], dim=-1)


def check_features(ours: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference between the two feature tensors; stops unless both are finite and
    the difference is within the tolerance."""
    diff = float((ours - want).abs().max())
    finite = bool(ours.isfinite().all() and want.isfinite().all())
    if not finite or not diff <= TOLERANCES["features"]["atol"]:
        raise SystemExit("the features differ from the original model, or are not finite")
    return diff


def stage(snapshot: Path, staging: Path) -> None:
    from cxr_models import staged  # scripts/cxr_models.py, next to this script

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import histo  # noqa: F401  (registers the nodes)

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    model = GraphModel(graph({k: v for k, v in config.items() if k not in META}))
    from transformers import Dinov2Model

    # from_pretrained maps the key names of the checkpoint to those of the installed transformers
    loaded = Dinov2Model.from_pretrained(snapshot).state_dict()
    state = {f"executor.nodes.enc.net.{k}": v for k, v in loaded.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or missing:
        raise SystemExit(f"missing {missing}, unexpected {unexpected}")
    images = synthetic_patches()
    with torch.inference_mode():
        ours = model.eval()(images=images)["features"]
    want = original(snapshot, images)
    diff = check_features(ours, want)
    print(f"features {tuple(ours.shape)}, max difference to the original {diff:.2e}")
    with staged(Path(staging) / NAME) as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / "fidelity")
        make_card(
            folder,
            name=f"tysirai/{NAME}",
            version="v1",
            licenses={"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"},
            lineage={
                "paper": PAPER,
                "original_code": f"https://huggingface.co/{REPO}",
                "original_weights": f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
                "model.safetensors",
                "training_data": [{"dataset": "TCGA"}],
            },
            fidelity={"set": "fidelity", "tolerances": TOLERANCES},
            notes=[
                "An encoder: `features` is the class token of the last layer and the mean of its "
                "patch tokens, concatenated (3072 values), the classification embedding of the "
                "README of kaiko-ai/midnight. A linear probe (recipe probe/1) adds a classifier.",
                "Input: H&E patches, resized (bilinear) and center cropped to 224, normalized "
                "with mean and std 0.5, as the README.",
                "Trained on about 12,000 FFPE whole slide images of TCGA (the README).",
                f"Fidelity: the features match the original model (transformers AutoModel, "
                f"{REPO} at {COMMIT[:8]}) within {diff:.1e} on the fidelity set.",
            ],
        ).save(folder)
    print(NAME, Path(staging) / NAME)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
