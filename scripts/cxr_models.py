"""Stage the TorchXRayVision models of the chest X-ray pack (#318): DenseNet-121 and ResNet-50.

    python scripts/cxr_models.py EXPORT_DIR STAGING_DIR ORIGINALS_DIR

`EXPORT_DIR` is the output of `scripts/cxr_xrv_original.py export` (run in the environment of
TorchXRayVision): per weights, the state dict of the network and its labels and calibration
thresholds. For each model of `MODELS`, the script writes a model folder into `STAGING_DIR`:
the graph (`cxr.XRVPreprocess@1`, `cxr.DenseNet121@1` or `cxr.ResNet50@1`, `cxr.Findings@1`,
at the native resolution of the network: 224, or 512 for the ResNet), the weights, a
fidelity set of 8 synthetic grayscale images and the card. `scripts/cxr_xrv_original.py check`
then runs the original library on the same images.

The weights of TorchXRayVision are under CC BY 4.0 (its LICENSE, since 2026-12-09), so they are
published with the card (v3); v1 and v2 were `rebuild` repositories (docs/guides/rebuild.md). Before
a folder is promoted, the staged weights must equal, tensor by tensor, the release file of
TorchXRayVision in `ORIGINALS_DIR`, checked by its SHA-256 (`ORIGINALS`). The DenseNet files
pickle the whole network: they are read with `module=True`, without running the classes of
TorchXRayVision. The helpers `detach`, `check_rebuild` and `keep` stay for
`scripts/cxr_chexnet.py`.

The outputs are the 14 findings of NIH ChestX-ray14 in the order of the protocol
`cxr/nih14@v1`, picked from the 18 outputs of the network, calibrated as TorchXRayVision does by
default (`op_norm`); the calibration does not change the AUROC.

Each model folder is written whole into `<name>.partial` and only then takes the place of
`<name>` (`staged`): an interrupted run leaves the previous complete folder, never weights
without their card. The other cxr staging scripts use `staged` too.

Built on: torch, safetensors, and the nodes of `tysirai.packs.cxr`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from tysirai.core.model import WEIGHTS_NAME, GraphModel
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import make_card
from tysirai.models.fidelity import check_model, make_fidelity_set
from tysirai.models.remap import MAP_NAME, rebuild
from tysirai.models.safety import MAX_PICKLE_BYTES, load_checkpoint_bytes
from tysirai.packs.cxr import NIH14_FINDINGS

PAPERS = (
    "Cohen et al., TorchXRayVision: A library of chest X-ray datasets and models, MIDL 2022, "
    "arXiv:2111.00595; Cohen et al., On the limits of cross-domain generalization in automated "
    "X-ray prediction, MIDL 2020, arXiv:2002.02497"
)
RELEASE = "https://github.com/mlmed/torchxrayvision/releases/download/v1/"
# weights name: model name, training data (TorchXRayVision `model_urls`), notes, network, size
MODELS = {
    "nih": (
        "XRV-DenseNet121-NIH-CXR",
        ["tysirai/NIH-ChestXray14-Cls"],
        "Trained on NIH ChestX-ray14 with a random patient-wise 80/20 split of TorchXRayVision "
        "(scripts/train_model.py, GroupShuffleSplit, seed 0), not the official split: images of "
        "the official test split are likely in its training data.",
        "cxr.DenseNet121@1", 224,
    ),
    "all": (
        "XRV-DenseNet121-All-CXR",
        ["tysirai/NIH-ChestXray14-Cls", "PadChest", "tysirai/CheXpert-Cls",
         "tysirai/MIMIC-CXR-JPG-Cls", "Google labels of NIH", "OpenI", "RSNA Pneumonia"],
        "Trained on NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, the Google labels, OpenI "
        "and RSNA Pneumonia with random patient-wise splits of TorchXRayVision, not the official "
        "NIH split: images of the official NIH test split are likely in its training data.",
        "cxr.DenseNet121@1", 224,
    ),
    "resnet50-res512-all": (
        "XRV-ResNet50-512-All-CXR",
        ["PadChest", "tysirai/NIH-ChestXray14-Cls", "RSNA Pneumonia", "SIIM-ACR Pneumothorax",
         "tysirai/VinDr-CXR-Cls"],
        "Trained at 512 x 512 on PadChest, NIH ChestX-ray14, RSNA Pneumonia, SIIM-ACR "
        "Pneumothorax and VinDr-CXR (model_urls of TorchXRayVision). The training script of "
        "TorchXRayVision splits the images at random by patient, not with the official NIH "
        "split: images of the official NIH test split are likely in its training data.",
        "cxr.ResNet50@1", 512,
    ),
}  # fmt: skip
# weights name: SHA-256 of the release file, and whether it pickles the whole network
ORIGINALS = {
    "nih": ("31a5475c6b1383a7edbfcaf96af9ce302eb9969cfe28b6b8b5859afc6f274fdf", True),
    "all": ("56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899", True),
    "resnet50-res512-all": (
        "7724248ef6972be85a3e0d2fabe0a561634e11eb776d51b3999682c19fc596d9",
        False,
    ),
}
# v2: v1 had no tolerance for the logits, which differ by about 1e-5 across platforms
TOLERANCES = {"multilabel:probs": {"atol": 1e-5}, "multilabel:logits": {"atol": 1e-4}}
# v3: the weights are published, under the license of TorchXRayVision
CREDIT = (
    "Weights by Joseph Paul Cohen et al. (TorchXRayVision), CC BY 4.0, "
    "https://creativecommons.org/licenses/by/4.0/. Changes: converted to safetensors and renamed "
    "under the network node of the graph; the values are unchanged."
)
REBUILD_NOTE = (
    "The weights are not published here: they are made from the file of the authors "
    "(tysirai models rebuild), whose SHA-256 the card records."
)


def graph(select: list[int], thresholds: list[float], net: str, size: int) -> dict:
    return {
        "schema": "graph/1",
        "task": "medical/classification/multilabel",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "cxr.XRVPreprocess@1", "args": {"size": size},
                    "inputs": {"images": "images"}},
            "net": {"type": net, "args": {"in_channels": 1, "num_classes": 18},
                    "inputs": {"pixels": "pre:pixels"}},
            "head": {"type": "cxr.Findings@1",
                     "args": {"select": select, "thresholds": thresholds},
                     "inputs": {"logits": "net:logits"}},
        },
        "outputs": {"multilabel:probs": "head:probs", "multilabel:logits": "head:logits"},
    }  # fmt: skip


def synthetic_images(n: int = 8) -> torch.Tensor:
    """Grayscale images with smooth shapes and noise, 320 x 288 (not square, so cropped)."""
    g = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.linspace(-1, 1, 320), torch.linspace(-1, 1, 288), indexing="ij")
    out = []
    for _ in range(n):
        cx, cy, r = (torch.rand(3, generator=g) * torch.tensor([1.2, 1.2, 0.5]) - 0.6).tolist()
        blob = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.1 + abs(r)))
        image = 0.5 * blob + 0.3 * (y + 1) / 2 + 0.05 * torch.randn(320, 288, generator=g)
        out.append((image.clamp(0, 1) * 255).round().to(torch.uint8).expand(3, -1, -1))
    return torch.stack(out).contiguous()


@contextmanager
def staged(folder: Path) -> Iterator[Path]:
    """A new folder next to `folder` that replaces it when the block ends without an error.

    The previous folder is kept as `<name>.old` during the swap; a run stopped between the two
    renames leaves it there, and the next call puts it back before anything else.
    """
    partial = folder.with_name(folder.name + ".partial")
    old = folder.with_name(folder.name + ".old")
    if old.exists() and not folder.exists():
        old.rename(folder)
    for leftover in (partial, old):
        shutil.rmtree(leftover, ignore_errors=True)
    yield partial
    if folder.exists():
        folder.rename(old)
    try:
        partial.rename(folder)
    except BaseException:
        if old.exists():
            old.rename(folder)
        raise
    shutil.rmtree(old, ignore_errors=True)


def detach(folder: Path, rules: list[dict], work: Path, key: str | None = None) -> None:
    """Turn a saved model folder into a rebuild repository before its card is made: the weights
    move to `work`, and the weight map is written."""
    (folder / WEIGHTS_NAME).replace(work / WEIGHTS_NAME)
    wmap = {"schema": "weight-map/1", **({"key": key} if key else {}), "rules": rules}
    (folder / MAP_NAME).write_text(yaml.safe_dump(wmap, sort_keys=False), encoding="utf-8")


def check_rebuild(folder: Path, originals: list[Path], work: Path) -> None:
    """`rebuild` on the original files must give the weights moved to `work` by `detach`, and
    the rebuilt model must pass the fidelity check. The rebuilt folder stays in `work` for
    `keep`, called once `staged` has promoted the repository."""
    rebuilt = work / "rebuilt"
    made = rebuild(folder, originals, out=rebuilt)
    if sha256_file(made) != sha256_file(work / WEIGHTS_NAME):
        raise SystemExit(f"{folder.name}: the rebuilt weights differ from the staged ones")
    _, report = check_model(str(folder), weights=rebuilt)
    if not report.ok:
        raise SystemExit(f"{folder.name}: fidelity fails: {[r.detail for r in report.failures]}")


def check_original(state: dict[str, torch.Tensor], original: Path, weights: str) -> None:
    """The exported state dict must be the release file of the authors, unchanged: every
    tensor, read from the same bytes whose SHA-256 is checked."""
    sha256, module = ORIGINALS[weights]
    if original.stat().st_size > MAX_PICKLE_BYTES:  # bounded, as the loader reads pickles
        raise SystemExit(f"{original.name}: larger than {MAX_PICKLE_BYTES} bytes")
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit(f"{original.name}: SHA-256 differs from the release file")
    reference = load_checkpoint_bytes(raw, original.name, module=module)
    if reference.keys() != state.keys() or any(
        not torch.equal(state[k], v) for k, v in reference.items()
    ):
        raise SystemExit(f"{weights}: the exported weights differ from {original.name}")


def keep(work: Path, kept: Path) -> None:
    """Put the weights rebuilt by `check_rebuild` in `kept`, swapped like the repository."""
    with staged(kept) as partial:
        (work / "rebuilt").replace(partial)


def stage(export: Path, staging: Path, originals: Path) -> None:
    images = synthetic_images()
    staging.mkdir(parents=True, exist_ok=True)
    for weights, (name, data, note, net, size) in MODELS.items():
        info = json.loads((export / f"{weights}.json").read_text(encoding="utf-8"))
        select = [info["labels"].index(f) for f in NIH14_FINDINGS]
        thresholds = [info["thresholds"][i] for i in select]
        model = GraphModel(graph(select, thresholds, net, size))
        exported = load_file(export / f"{weights}.safetensors")
        state = {f"executor.nodes.net.net.{k}": v for k, v in exported.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or missing:
            raise SystemExit(f"{weights}: missing {missing}, unexpected {unexpected}")
        with staged(staging / name) as partial:  # a refused export is never promoted
            check_original(exported, originals / info["file"], weights)
            folder = model.eval().save_pretrained(partial)
            make_fidelity_set(model, {"images": images}, folder / "fidelity")
            (folder / "fidelity" / "classes.json").write_text(json.dumps(list(NIH14_FINDINGS)))
            make_card(
                folder,
                name=f"tysirai/{name}",
                version="v3",
                licenses={"code": "Apache-2.0", "weights": "CC-BY-4.0", "training_data": "mixed"},
                lineage={
                    "paper": PAPERS,
                    "original_code": "https://github.com/mlmed/torchxrayvision",
                    "original_weights": RELEASE + info["file"],
                    "training_data": [{"dataset": d} for d in data],
                },
                fidelity={"set": "fidelity", "tolerances": TOLERANCES},
                notes=[note, CREDIT],
            ).save(folder)
        print(name, staging / name)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
