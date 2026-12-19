"""Stage four patch classifiers of TIAToolbox for the histopathology pack (#362).

    python scripts/histo_tiatoolbox.py WEIGHTS_DIR STAGING_DIR

`WEIGHTS_DIR` holds `resnet18-kather100k.pth`, `resnet50-kather100k.pth`, `resnet18-pcam.pth`
and `resnet50-pcam.pth` of the Hub repository `REPO` at `COMMIT`; the bytes of each must have
the SHA-256 of `MODELS`. For each file the script writes a model folder into `STAGING_DIR`: the
graph (`histo.Preprocess@1`, `histo.ResNetClassifier@1`), the weights, a fidelity set of 8
synthetic patches and the card. It then runs the original pipeline of TIAToolbox on the same
patches, written again with the same calls (`ToTensor`, the layers of the ResNet up to `layer4`,
`AdaptiveAvgPool2d`, the linear classifier, softmax), and stops if the outputs differ by more
than the tolerance.

The Kather models output their classes in the order of TIAToolbox (`TIA_KATHER`); the graph
reorders them to the order of the protocol histo/crc (`NCT_CRC_CLASSES`).

Built on: torch, torchvision, and the nodes of `tysirai.packs.histo`.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

REPO = "TIACentre/TIAToolbox_pretrained_weights"
COMMIT = "eb2f3115704b53c8d96de18963d93d5bfc9545e6"
PAPER = (
    "Pocock et al., TIAToolbox as an end-to-end library for advanced tissue image analytics, "
    "Communications Medicine, 2022"
)
DOCS = "https://tia-toolbox.readthedocs.io/en/latest/pretrained.html"
TIA_KATHER = ("BACK", "NORM", "DEB", "TUM", "ADI", "MUC", "MUS", "STR", "LYM")
"""The `class_dict` of the Kather models in `pretrained_model.yaml` of TIAToolbox."""
TOLERANCES = {"cls:logits": {"atol": 1e-4}, "cls:probs": {"atol": 1e-5}}
LAYERS = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
MODELS = {  # file: (name, sha256, data, size)
    "resnet18-kather100k.pth": (
        "TIAToolbox-ResNet18-NCT-CRC",
        "5d80d1f7f5a547c89fae07eb38af0a3c08ee440208f7893c466a2a337cdd8f49", "kather", 224),
    "resnet50-kather100k.pth": (
        "TIAToolbox-ResNet50-NCT-CRC",
        "3b460c6cf1a52d9729066b35133ac8b5022e5b21e3ec3fbc7bfa3bb06e27ca31", "kather", 224),
    "resnet18-pcam.pth": (
        "TIAToolbox-ResNet18-PCam",
        "4d2a53cefc337d641ebf06516fb5bff31d3538f297d037e79add8c73b4b4b272", "pcam", 96),
    "resnet50-pcam.pth": (
        "TIAToolbox-ResNet50-PCam",
        "688c69753f0f07b3b2ce743e0c652f37a6c69c5abac5453ceb71f5d3a26c0152", "pcam", 96),
}  # fmt: skip


def order() -> list[int]:
    """For each class of histo/crc, the output of the Kather models that gives it."""
    from tysirai.packs.histo import NCT_CRC_CLASSES

    return [TIA_KATHER.index(name) for name in NCT_CRC_CLASSES]


def graph(arch: str, data: str, size: int) -> dict:
    kather = data == "kather"
    head: dict = {"arch": arch, "num_classes": 9 if kather else 2}
    if kather:
        head["order"] = order()
    return {
        "schema": "graph/1",
        "task": "medical/classification/multiclass",
        "inputs": {"images": "image"},
        "nodes": {  # mean 0 and std 1: ToTensor alone, the preprocessing of TIAToolbox
            "pre": {"type": "histo.Preprocess@1",
                    "args": {"size": size, "mean": [0, 0, 0], "std": [1, 1, 1]},
                    "inputs": {"images": "images"}},
            "net": {"type": "histo.ResNetClassifier@1", "args": head,
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"cls:logits": "net:logits", "cls:probs": "net:probs",
                    "cls:label": "net:label"},
    }  # fmt: skip


def checkpoint_state(path: Path, sha256: str) -> dict[str, torch.Tensor]:
    """The state dict of the file, read safely, with the key names of a torchvision ResNet."""
    from tysirai.models.safety import load_checkpoint_bytes, read_limited

    raw = read_limited(str(path))
    if (digest := hashlib.sha256(raw).hexdigest()) != sha256:
        raise SystemExit(f"{path.name}: SHA-256 {digest}, not that of the release ({sha256})")
    out = {}
    for key, value in load_checkpoint_bytes(raw, path.name).items():
        if key.startswith("feat_extract."):
            index, rest = key.removeprefix("feat_extract.").split(".", 1)
            out[f"{LAYERS[int(index)]}.{rest}"] = value
        else:
            out[key.replace("classifier.", "fc.")] = value
    return out


def original(state: dict[str, torch.Tensor], arch: str, images: torch.Tensor) -> torch.Tensor:
    """The probabilities of the CNNModel of TIAToolbox, in its own class order."""
    import torchvision
    from torch import nn
    from torchvision import transforms

    net = getattr(torchvision.models, arch)(weights=None)
    feat_extract = nn.Sequential(*list(net.children())[:-2])
    classifier = nn.Linear(state["fc.weight"].shape[1], state["fc.weight"].shape[0])
    parts = [(k.split(".", 1), v) for k, v in state.items() if not k.startswith("fc.")]
    feat_extract.load_state_dict({f"{LAYERS.index(layer)}.{rest}": v for (layer, rest), v in parts})
    classifier.load_state_dict({"weight": state["fc.weight"], "bias": state["fc.bias"]})
    feat_extract.eval()
    batch = torch.stack([transforms.ToTensor()(image.permute(1, 2, 0).numpy()) for image in images])
    with torch.inference_mode():
        gap = torch.flatten(nn.AdaptiveAvgPool2d((1, 1))(feat_extract(batch)), 1)
        return torch.softmax(classifier(gap), dim=-1)


def check_outputs(ours: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference of the probabilities; stops unless both are finite and the
    difference is within the tolerance."""
    diff = float((ours - want).abs().max())
    finite = bool(ours.isfinite().all() and want.isfinite().all())
    if not finite or not diff <= TOLERANCES["cls:probs"]["atol"]:
        raise SystemExit("the outputs differ from the original pipeline, or are not finite")
    return diff


def notes(data: str, size: int, diff: float) -> list[str]:
    if data == "kather":
        what = [
            "A ResNet trained by TIAToolbox to classify colorectal H&E patches into nine "
            "tissue classes (Kather et al., 2019), 224 x 224 at 0.5 mpp.",
            "The TIAToolbox loader of these models downloads its Kather data as "
            "kather100k-train-nonorm-subset-20k, from the release without color normalization "
            "(NCT-CRC-HE-100K-NONORM). The test set of histo/crc, CRC-VAL-HE-7K, is color "
            "normalized (Macenko), so the stain differs from the training data.",
            "The outputs follow the order of histo/crc (ADI, BACK, DEB, LYM, MUC, MUS, NORM, "
            "STR, TUM); TIAToolbox gives them as BACK, NORM, DEB, TUM, ADI, MUC, MUS, STR, LYM.",
        ]
    else:
        what = [
            "A ResNet trained by TIAToolbox to detect metastatic tissue in PatchCamelyon "
            "patches of lymph node sections (Veeling et al., 2018), 96 x 96 at 1.0 mpp.",
            "Outputs: no tumor, tumor (the order of TIAToolbox and of histo/pcam).",
        ]
    return [
        *what,
        f"Input: the RGB patch scaled to [0, 1] (ToTensor), without normalization, as the "
        f"predefined preprocessing of TIAToolbox; patches of another size are resized "
        f"(bilinear) and center cropped to {size}.",
        f"Weights: {REPO} at {COMMIT[:8]}. TIAToolbox states that the weights follow the "
        f"license of their training data: {DOCS}.",
        f"Fidelity: the probabilities match the original pipeline within {diff:.1e} on the "
        f"fidelity set.",
        "Research use only; not for diagnosis.",
    ]


def stage(weights: Path, staging: Path) -> None:
    from cxr_models import staged  # scripts/cxr_models.py, next to this script
    from histo_midnight import synthetic_patches  # scripts/histo_midnight.py

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import histo  # noqa: F401  (registers the nodes)

    staging.mkdir(parents=True, exist_ok=True)
    for file, (name, sha256, data, size) in MODELS.items():
        arch = file.split("-", 1)[0]
        state = checkpoint_state(weights / file, sha256)
        model = GraphModel(graph(arch, data, size))
        missing, unexpected = model.load_state_dict(
            {f"executor.nodes.net.net.{k}": v for k, v in state.items()}, strict=False
        )
        if unexpected or missing:
            raise SystemExit(f"{file}: missing {missing}, unexpected {unexpected}")
        images = synthetic_patches(size=size)
        with torch.inference_mode():
            ours = model.eval()(images=images)["cls:probs"]
        want = original(state, arch, images)
        if data == "kather":
            want = want[:, order()]
        diff = check_outputs(ours, want)
        print(f"{name}: probabilities {tuple(ours.shape)}, max difference {diff:.2e}")
        kather = data == "kather"
        with staged(staging / name) as partial:
            folder = model.save_pretrained(partial)
            make_fidelity_set(model, {"images": images}, folder / "fidelity")
            make_card(
                folder,
                name=f"tysirai/{name}",
                version="v1" if kather else "v2",  # v2: the PCam card names its benchmark part
                licenses={
                    "code": "Apache-2.0",
                    "weights": "CC-BY-4.0" if kather else "CC0-1.0",
                    "training_data": "CC-BY-4.0" if kather else "CC0-1.0",
                },
                lineage={
                    "paper": PAPER,
                    "original_code": "https://github.com/TissueImageAnalytics/tiatoolbox",
                    "original_weights": f"https://huggingface.co/{REPO}/resolve/{COMMIT}/{file}",
                    "training_data": [
                        {"dataset": "NCT-CRC-HE-100K-NONORM"}
                        if kather
                        else {
                            "dataset": "tysirai/PatchCamelyon-Cls@v1",
                            "benchmark": "histo/pcam-official@v1",
                            "part": "train",
                        }
                    ],
                },
                fidelity={"set": "fidelity", "tolerances": TOLERANCES},
                notes=notes(data, size, diff),
            ).save(folder)
        print(name, staging / name)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
