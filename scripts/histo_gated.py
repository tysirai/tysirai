"""Stage the gated pathology encoders for the histopathology pack (#362).

    python scripts/histo_gated.py --staging STAGING_DIR [--model NAME ...]

The five encoders are under Apache-2.0 but gated on the Hub: each user accepts the terms of the
repository. TysirAI hosts no copy of their weights: the graph loads the weights of the original
repository at a pinned commit, checked against their SHA-256 (`histo.HubTimmViT@1`,
`histo.HubDINOv2@1`), so a model folder holds the graph, the fidelity set and the card only.
Staging needs a Hugging Face token whose account has accepted the five gates.

1. `H-optimus-0`, `Virchow`, `Prov-GigaPath`: timm vision transformers. The original is the
   timm Hub model (`timm.create_model("hf-hub:...")` with the arguments of its README) and the
   torchvision transforms of the README.
2. `Hibou-B`, `Hibou-L`: DINOv2 with register tokens. The remote code of the repositories needs
   transformers < 5, so the original is a forward pass written here after their
   `modeling_dinov2.py` (`hibou_reference`), on the raw weights, with the image processor of
   their `preprocessor_config.json` (transformers `BitImageProcessor`).

The graphs run the encoder under `torch.autocast` in float16 (`DTYPE`), as the README of
H-optimus-0 recommends: in float32 the five encoders were 11 to 17 times slower on the GPU of
the runs, and float16 stays within 0.6% of float32 (the largest relative difference of the
features on 64 patches of CRC-VAL-HE-7K).
For each model the script computes the features of 8 synthetic 224 x 224 patches with the graph
in float32 and with the original, and stops if they differ by more than `PORT_ATOL`; it then
records the difference of the float16 graph, and makes the fidelity set with it.

    python scripts/histo_gated.py --staging STAGING_DIR --probe FIT_DIR --encoder NAME \
        --data crc|pcam --scores EVAL_JSON

stages a probe fitted by the recipe `probe/1` (`FIT_DIR/model`, `FIT_DIR/probe.json`) as
`<encoder>-NCT-CRC` or `<encoder>-PCam`: the model folder, its fidelity set (the same 8 patches)
and its card, with the scores of `tysirai evaluate --json` on the protocol of `--data`.

Built on: torch, torchvision, timm, transformers, safetensors, huggingface_hub, and the nodes of
`tysirai.packs.histo`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

FIDELITY = "fidelity"
DTYPE = "float16"
PORT_ATOL = 1e-3
TOLERANCES = {"features": {"atol": 0.05}}  # float16 products: the device changes the last digits
GPU_NOTE = (
    "Meant for a GPU: on a CPU, autocast in float16 was about ten times slower than float32 "
    "(timm ViT-B/16, torch 2.15), and the reduced-precision CPU kernels of torch have crashed "
    "some CPUs with an illegal instruction (#403). On a CPU, set the `dtype` of the node `enc` "
    "to float32."
)
PROBE_TOLERANCES = {"cls:logits": {"atol": 0.05}, "cls:probs": {"atol": 0.01}}
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HIBOU_NORM = ((0.7068, 0.5755, 0.722), (0.195, 0.2316, 0.1816))
HOPTIMUS_NORM = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
RESEARCH = "Research use only; not for diagnosis."


def _hibou_config(hidden: int, layers: int) -> dict[str, Any]:
    """The network keys of the `config.json` of histai/hibou-b and hibou-L."""
    return {
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": hidden // 64,
        "mlp_ratio": 4,
        "num_register_tokens": 4,
        "use_swiglu_ffn": True,
        "image_size": 224,
        "patch_size": 14,
        "layer_norm_eps": 1e-6,
        "layerscale_value": 1.0,
        "qkv_bias": True,
        "hidden_act": "gelu",
        "attention_probs_dropout_prob": 0.0,
        "hidden_dropout_prob": 0.0,
        "drop_path_rate": 0.0,
    }


HIBOU_PAPER = (
    "Nechaev et al., Hibou: A Family of Foundational Vision Transformers for Pathology, "
    "arXiv:2406.05074"
)
MODELS: dict[str, dict[str, Any]] = {
    "H-optimus-0": {
        "repository": "bioptimus/H-optimus-0",
        "revision": "c0891d98f28e4c6554bae192a6ddd71751e0c03b",
        "file": "pytorch_model.bin",
        "sha256": "bf47b8467403079798661601b6ab06533be789da48d3f8b510aaefe2fbc55cd3",
        "type": "histo.HubTimmViT@1",
        "args": {
            "arch": "vit_giant_patch14_reg4_dinov2",
            "args": {"img_size": 224, "init_values": 1e-5, "dynamic_img_size": False},
            "pool": "token",
        },
        "pre": (
            "histo.Preprocess@1",
            {"size": 224, "mean": HOPTIMUS_NORM[0], "std": HOPTIMUS_NORM[1]},
        ),
        "timm": {"init_values": 1e-5, "dynamic_img_size": False},
        "transform": {"resize": None, "crop": None, "norm": HOPTIMUS_NORM, "bicubic": False},
        "paper": "Saillard et al., H-optimus-0, Bioptimus, 2024 (software; no paper)",
        "code": "https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0",
        "training_data": "undisclosed",
        "notes": [
            "An encoder: `features` is the class token (1536 values), the output of the README "
            "of bioptimus/H-optimus-0. A linear probe (recipe probe/1) adds a classifier.",
            "Input: H&E patches of 224 x 224 at 0.5 microns per pixel, normalized with the mean "
            "and std of the README. Other sizes are resized (bilinear) and center cropped to 224; "
            "the README gives no resize.",
            "ViT-g/14 with 4 register tokens (1.1 billion parameters).",
        ],
    },
    "Virchow": {
        "repository": "paige-ai/Virchow",
        "revision": "19eebc84ae33e79f1b2d866e6ff90ae50e522f9a",
        "file": "model.safetensors",
        "sha256": "3416891b37a2349a2d9ce7ecf00b64a6277011b41351436c1ceb0abb80805408",
        "type": "histo.HubTimmViT@1",
        "args": {
            "arch": "vit_huge_patch14_224",
            "args": {
                "img_size": 224,
                "init_values": 1e-5,
                "mlp_ratio": 5.3375,
                "global_pool": "",
                "dynamic_img_size": True,
                "mlp_layer": "SwiGLUPacked",
                "act_layer": "SiLU",
            },
            "pool": "token+mean",
        },
        "pre": (
            "histo.Preprocess@1",
            {"size": 224, "mean": IMAGENET[0], "std": IMAGENET[1], "interpolation": "bicubic"},
        ),
        "timm": {"swiglu": True},
        "transform": {"resize": 224, "crop": 224, "norm": IMAGENET, "bicubic": True},
        "paper": (
            "Vorontsov et al., A foundation model for clinical-grade computational pathology "
            "and rare cancers detection, Nature Medicine 2024"
        ),
        "code": "https://huggingface.co/paige-ai/Virchow",
        "training_data": "undisclosed",
        "notes": [
            "An encoder: `features` is the class token and the mean of the patch tokens, "
            "concatenated (2560 values), the embedding of the README of paige-ai/Virchow. A "
            "linear probe (recipe probe/1) adds a classifier.",
            "Input: H&E patches, resized (bicubic) and center cropped to 224, normalized with "
            "the ImageNet mean and std, as the timm transforms of the README.",
            "ViT-H/14 with SwiGLU (632 million parameters).",
        ],
    },
    "Prov-GigaPath": {
        "repository": "prov-gigapath/prov-gigapath",
        "revision": "64f9e26c15019f2d4f6d9113c6822f88bb16b01b",
        "file": "pytorch_model.bin",
        "sha256": "877947214318afa9e011754b74bbc3894a1f480a253afc7bc8045b8321dedd63",
        "type": "histo.HubTimmViT@1",
        "args": {
            "arch": "vit_giant_patch14_dinov2",
            "args": {
                "img_size": 224,
                "in_chans": 3,
                "patch_size": 16,
                "embed_dim": 1536,
                "depth": 40,
                "num_heads": 24,
                "init_values": 1e-5,
                "mlp_ratio": 5.33334,
            },
            "pool": "token",
        },
        "pre": (
            "histo.Preprocess@2",
            {
                "resize": 256,
                "crop": 224,
                "mean": IMAGENET[0],
                "std": IMAGENET[1],
                "interpolation": "bicubic",
            },
        ),
        "timm": {},
        "transform": {"resize": 256, "crop": 224, "norm": IMAGENET, "bicubic": True},
        "paper": (
            "Xu et al., A whole-slide foundation model for digital pathology from real-world "
            "data, Nature 2024"
        ),
        "code": "https://github.com/prov-gigapath/prov-gigapath",
        "training_data": "undisclosed",
        "notes": [
            "The tile encoder of Prov-GigaPath: `features` is the class token (1536 values), the "
            "output of the README of prov-gigapath/prov-gigapath. A linear probe (recipe "
            "probe/1) adds a classifier. The slide encoder is not used.",
            "Input: H&E tiles, resized (bicubic) to 256, center cropped to 224 and normalized "
            "with the ImageNet mean and std, as the README.",
            "ViT-g with 16 x 16 patches (1.1 billion parameters).",
            "The README states research use only: any deployed use, commercial or not, is out "
            "of scope.",
        ],
    },
    "Hibou-B": {
        "repository": "histai/hibou-b",
        "revision": "7fdc8cce365ebfd9e7e60ee6ee9a8d4d59388f3c",
        "file": "model.safetensors",
        "sha256": "2121db3cac83bc9abf13a458a37b0740e2ce725609ff8d4b8e6b6c56c30c3ab6",
        "type": "histo.HubDINOv2@1",
        "args": {"config": _hibou_config(768, 12)},
        "pre": (
            "histo.Preprocess@1",
            {"size": 224, "mean": HIBOU_NORM[0], "std": HIBOU_NORM[1], "interpolation": "bicubic"},
        ),
        "paper": HIBOU_PAPER,
        "code": "https://github.com/HistAI/hibou",
        "training_data": "undisclosed",
        "notes": [
            "An encoder: `features` is the class token after the last layer norm (768 values), "
            "the `pooler_output` of the model of histai/hibou-b. A linear probe (recipe probe/1) "
            "adds a classifier.",
            "Input: H&E patches, resized (bicubic) and center cropped to 224, normalized with the "
            "mean and std of its preprocessor_config.json.",
            "ViT-B/14 with 4 register tokens and SwiGLU, built with transformers "
            "(`Dinov2WithRegistersModel`); the remote code of the repository is not used.",
        ],
    },
    "Hibou-L": {
        "repository": "histai/hibou-L",
        "revision": "31a3b9fee16554c8552cb643d311733bce8faf7c",
        "file": "model.safetensors",
        "sha256": "a63d1699448143ceccf2b7e1c4bf35b995c51f86ef8a6efb471af2eee210b79c",
        "type": "histo.HubDINOv2@1",
        "args": {"config": _hibou_config(1024, 24)},
        "pre": (
            "histo.Preprocess@1",
            {"size": 224, "mean": HIBOU_NORM[0], "std": HIBOU_NORM[1], "interpolation": "bicubic"},
        ),
        "paper": HIBOU_PAPER,
        "code": "https://github.com/HistAI/hibou",
        "training_data": "undisclosed",
        "notes": [
            "An encoder: `features` is the class token after the last layer norm (1024 values), "
            "the `pooler_output` of the model of histai/hibou-L. A linear probe (recipe probe/1) "
            "adds a classifier.",
            "Input: H&E patches, resized (bicubic) and center cropped to 224, normalized with the "
            "mean and std of its preprocessor_config.json.",
            "ViT-L/14 with 4 register tokens and SwiGLU, built with transformers "
            "(`Dinov2WithRegistersModel`); the remote code of the repository is not used.",
        ],
    },
}


def graph(name: str, dtype: str = DTYPE) -> dict[str, Any]:
    spec = MODELS[name]
    pre_type, pre_args = spec["pre"]
    node = {
        "model": spec["repository"],
        "revision": spec["revision"],
        "file": spec["file"],
        "sha256": spec["sha256"],
        **spec["args"],
        "dtype": dtype,
    }
    return {
        "schema": "graph/1",
        "task": "medical/histopathology/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {
                "type": pre_type,
                "args": {k: list(v) if isinstance(v, tuple) else v for k, v in pre_args.items()},
                "inputs": {"images": "images"},
            },
            "enc": {"type": spec["type"], "args": node, "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }


def _pinned(name: str) -> Path:
    from tysirai.hosts.pinned import fetch_hub

    spec = MODELS[name]
    return fetch_hub(spec["repository"], spec["revision"], spec["file"], spec["sha256"])


def original_timm(name: str, images: torch.Tensor) -> torch.Tensor:
    """The features of the timm Hub model with the transforms of its README."""
    import timm
    from timm.layers import SwiGLUPacked
    from torchvision import transforms
    from torchvision.transforms.functional import to_pil_image

    spec = MODELS[name]
    extra = dict(spec["timm"])
    if extra.pop("swiglu", False):
        extra.update(mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    hub = f"hf-hub:{spec['repository']}@{spec['revision']}"
    model = timm.create_model(hub, pretrained=True, **extra).eval()
    t = spec["transform"]
    mode = transforms.InterpolationMode.BICUBIC if t["bicubic"] else None
    steps: list[Any] = []
    if t["resize"]:
        steps += [
            transforms.Resize(t["resize"], interpolation=mode),
            transforms.CenterCrop(t["crop"]),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(*t["norm"])]
    transform = transforms.Compose(steps)
    batch = torch.stack([transform(to_pil_image(image)) for image in images])
    with torch.inference_mode():
        out = model(batch)
    if spec["args"]["pool"] == "token+mean":  # Virchow: (B, 257, D) tokens
        return torch.cat([out[:, 0], out[:, 1:].mean(1)], dim=-1)
    return out


def hibou_reference(state: dict[str, torch.Tensor], x: torch.Tensor, heads: int) -> torch.Tensor:
    """`pooler_output` of `Dinov2ModelWithRegisters` of the `modeling_dinov2.py` of histai/hibou-b
    (commit 7fdc8cce), on 224 x 224 inputs (no position interpolation), from its raw weights:
    patch embedding, class token and position embeddings, the register tokens after the class
    token, pre-norm blocks with layer scale and the SwiGLU `silu(x1) * x2`, the final layer norm,
    the class token."""
    import torch.nn.functional as F

    def w(key: str) -> torch.Tensor:
        return state[key]

    e = F.conv2d(
        x,
        w("embeddings.patch_embeddings.projection.weight"),
        w("embeddings.patch_embeddings.projection.bias"),
        stride=14,
    )
    e = e.flatten(2).transpose(1, 2)
    n = len(x)
    h = torch.cat([w("embeddings.cls_token").expand(n, -1, -1), e], 1)
    h = h + w("embeddings.position_embeddings")
    h = torch.cat([h[:, :1], w("embeddings.register_tokens").expand(n, -1, -1), h[:, 1:]], 1)
    layers = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("encoder.layer."))
    dim = h.shape[-1]
    head = dim // heads
    for i in range(layers):
        p = f"encoder.layer.{i}."
        y = F.layer_norm(h, (dim,), w(p + "norm1.weight"), w(p + "norm1.bias"), 1e-6)
        q, k, v = (
            F.linear(
                y, w(f"{p}attention.attention.{m}.weight"), w(f"{p}attention.attention.{m}.bias")
            )
            .view(n, -1, heads, head)
            .transpose(1, 2)
            for m in ("query", "key", "value")
        )
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(head), -1) @ v
        a = F.linear(
            a.transpose(1, 2).reshape(n, -1, dim),
            w(p + "attention.output.dense.weight"),
            w(p + "attention.output.dense.bias"),
        )
        h = h + w(p + "layer_scale1.lambda1") * a
        y = F.layer_norm(h, (dim,), w(p + "norm2.weight"), w(p + "norm2.bias"), 1e-6)
        x1, x2 = F.linear(y, w(p + "mlp.weights_in.weight"), w(p + "mlp.weights_in.bias")).chunk(
            2, -1
        )
        out = F.linear(
            F.silu(x1) * x2, w(p + "mlp.weights_out.weight"), w(p + "mlp.weights_out.bias")
        )
        h = h + w(p + "layer_scale2.lambda1") * out
    return F.layer_norm(h, (dim,), w("layernorm.weight"), w("layernorm.bias"), 1e-6)[:, 0]


def original_hibou(name: str, images: torch.Tensor) -> torch.Tensor:
    """`hibou_reference` on the pixels of the image processor of the repository."""

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import BitImageProcessor

    spec = MODELS[name]
    path = hf_hub_download(
        spec["repository"], "preprocessor_config.json", revision=spec["revision"]
    )
    keys = {
        "do_resize",
        "size",
        "resample",
        "do_center_crop",
        "crop_size",
        "do_rescale",
        "rescale_factor",
        "do_normalize",
        "image_mean",
        "image_std",
        "do_convert_rgb",
    }
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    processor = BitImageProcessor(**{k: v for k, v in config.items() if k in keys})
    pixels = processor([image.permute(1, 2, 0).numpy() for image in images], return_tensors="pt")
    state = load_file(_pinned(name))
    with torch.inference_mode():
        return hibou_reference(
            state, pixels["pixel_values"], spec["args"]["config"]["num_attention_heads"]
        )


def check_features(ours: torch.Tensor, want: torch.Tensor, atol: float = PORT_ATOL) -> float:
    diff = float((ours - want).abs().max())
    if not bool(ours.isfinite().all() and want.isfinite().all()) or not diff <= atol:
        raise SystemExit("the features differ from the original model, or are not finite")
    return diff


def stage(name: str, staging: Path) -> None:
    from cxr_models import staged  # scripts/cxr_models.py, next to this script
    from histo_midnight import synthetic_patches  # scripts/histo_midnight.py

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import histo  # noqa: F401  (registers the nodes)

    spec = MODELS[name]
    images = synthetic_patches(size=224)
    hibou = spec["type"] == "histo.HubDINOv2@1"
    # the original first: it is freed before the graph loads its own copy of the weights
    want = original_hibou(name, images) if hibou else original_timm(name, images)
    model = GraphModel(graph(name)).eval()
    encoder = model.executor.node("enc")
    with torch.inference_mode():
        encoder.dtype = "float32"  # the port, without autocast
        ours = model(images=images)["features"]
        encoder.dtype = DTYPE
        half = model(images=images)["features"]
    diff = check_features(ours, want)
    half_diff = check_features(half, want, TOLERANCES["features"]["atol"])
    print(
        f"{name}: features {tuple(ours.shape)}, max difference to the original {diff:.2e}, "
        f"{half_diff:.2e} in {DTYPE}"
    )
    reference = (
        f"a forward pass written after the modeling_dinov2.py of {spec['repository']}, whose "
        "remote code needs transformers < 5, with its image processor"
        if hibou
        else f"timm hf-hub:{spec['repository']} and the transforms of the README"
    )
    with staged(Path(staging) / name) as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / FIDELITY)
        make_card(
            folder,
            name=f"tysirai/{name}",
            version="v1",
            licenses={
                "code": "Apache-2.0",
                "weights": "Apache-2.0",
                "training_data": spec["training_data"],
            },
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": f"https://huggingface.co/{spec['repository']}/resolve/"
                f"{spec['revision']}/{spec['file']}",
                "training_data": spec["training_data"],
            },
            fidelity={"set": FIDELITY, "tolerances": TOLERANCES},
            external=[
                {
                    "repository": spec["repository"],
                    "revision": spec["revision"],
                    "license": "Apache-2.0",
                }
            ],
            notes=[
                *spec["notes"],
                f"The weights are not hosted by TysirAI: the graph loads {spec['file']} of "
                f"{spec['repository']} at {spec['revision'][:8]} and checks its SHA-256. The "
                "repository is gated: accept its terms on the Hub and set a Hugging Face token.",
                f"The encoder runs under torch.autocast in {DTYPE} (the weights stay float32), "
                "as the README of H-optimus-0 recommends; set the `dtype` of the node `enc` to "
                "float32 to run it without autocast.",
                GPU_NOTE,
                f"Fidelity: on 8 synthetic 224 x 224 patches the features match the original "
                f"({reference}) within {diff:.1e} in float32 and {half_diff:.1e} in {DTYPE}. The "
                f"fidelity set is made in {DTYPE}, with a tolerance of "
                f"{TOLERANCES['features']['atol']} for the products in {DTYPE} on other devices.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print(name, Path(staging) / name)


RECIPES = {
    "H-optimus-0": "hoptimus0",
    "Virchow": "virchow",
    "Prov-GigaPath": "gigapath",
    "Hibou-B": "hibou-b",
    "Hibou-L": "hibou-l",
}
DATA: dict[str, dict[str, Any]] = {
    "crc": {
        "suffix": "NCT-CRC",
        "dataset": "tysirai/NCT-CRC-HE-Cls@v1",
        "benchmark": "histo/nct-crc-official@v1",
        "license": "CC-BY-4.0",
        "test": "CRC-VAL-HE-7K",
        "protocol": "histo/crc@v1",
        "val": [],
        "holdout": 0.1,
        "target": "the nine tissue classes of NCT-CRC-HE",
        "train": "trained on NCT-CRC-HE-100K ({rows:,} patches); C chosen by {metric} on a 10% "
        "holdout of it",
        "metrics": ("balanced_accuracy", "accuracy", "f1_macro"),
    },
    "pcam": {
        "suffix": "PCam",
        "dataset": "tysirai/PatchCamelyon-Cls@v1",
        "benchmark": "histo/pcam-official@v1",
        "license": "CC0-1.0",
        "test": "PCam",
        "protocol": "histo/pcam@v1",
        "val": ["valid"],
        "holdout": None,
        "target": "the metastatic tissue in the center of a PCam patch (2 classes)",
        "train": "trained on the PCam train split ({rows:,} patches); C chosen by {metric} on the "
        "official valid split",
        "metrics": ("accuracy", "auroc", "balanced_accuracy"),
    },
}


METRIC_NAMES = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "f1_macro": "macro F1",
    "auroc": "AUROC",
}


def scores_note(data: str, result: dict[str, Any]) -> str:
    """The test scores of `tysirai evaluate --json`, primary metric with its interval first."""
    spec = DATA[data]
    row = result["datasets"][spec["test"]]
    first, *rest = spec["metrics"]
    low, high = row[f"{first}_interval"]
    text = ", ".join(f"{METRIC_NAMES[m]} {row[m]:.3f}" for m in rest if m in row)
    return (
        f"{spec['test']} (protocol {spec['protocol']}): {METRIC_NAMES[first]} {row[first]:.3f} "
        f"(95% interval {low:.3f} to {high:.3f}), {text}."
    )


def check_fit(record: dict[str, Any], graph: dict[str, Any], encoder: str, data: str) -> None:
    """Stop unless the fit (its `probe.json` and its saved graph) is of the recipe of `encoder`
    on `data`: the train and val splits and the holdout the card note states, the classes, and
    the repository of the encoder in the graph."""
    recipe, part = record["recipe"], DATA[data]
    splits = {
        side: [(s["dataset"], s["split"]) for s in recipe["data"][side]]
        for side in ("train", "val")
    }
    want = {
        "train": [(part["dataset"], "train")],
        "val": [(part["dataset"], s) for s in part["val"]],
    }
    classes = 9 if data == "crc" else 2
    # the probe uses the holdout only without val splits; with them it keeps its default
    holdout = None if recipe["data"]["val"] else recipe.get("holdout")
    if splits != want or recipe["classes"] != classes or holdout != part["holdout"]:
        raise SystemExit(
            f"the fit was trained on {splits} with holdout {holdout} "
            f"({recipe['classes']} classes), not as the {data} recipe"
        )
    repository = graph.get("nodes", {}).get("enc", {}).get("args", {}).get("model")
    if repository != MODELS[encoder]["repository"]:
        raise SystemExit(f"the fit is of the encoder {repository}, not {encoder}")


def stage_probe(fit: Path, encoder: str, data: str, scores: Path, staging: Path) -> None:
    import shutil

    from cxr_models import staged
    from histo_midnight import synthetic_patches

    from tysirai.core.model import GraphModel
    from tysirai.eval.evaluator import model_identity
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import histo  # noqa: F401  (registers the nodes)
    from tysirai.runs.store import RunStore

    spec, part = MODELS[encoder], DATA[data]
    record = json.loads((fit / "probe.json").read_text(encoding="utf-8"))
    check_fit(record, json.loads((fit / "model" / "config.json").read_text("utf-8")), encoder, data)
    result = json.loads(scores.read_text(encoding="utf-8"))
    if result.get("protocol") != part["protocol"]:
        raise SystemExit(f"{scores} is not a run of {part['protocol']}")
    run = RunStore().get(str(result.get("id")))
    if run is None:
        raise SystemExit(f"the run {result.get('id')} of {scores} is not in the run store")
    if run.record["identity"].get("limit") is not None:
        raise SystemExit(f"the run {run.id} scored only the first samples of each dataset")
    name = f"{encoder}-{part['suffix']}"
    recipe = f"src/tysirai/packs/histo/recipes/{RECIPES[encoder]}-{data}-v1.yaml"
    with staged(Path(staging) / name) as partial:
        shutil.copytree(fit / "model", partial, ignore=shutil.ignore_patterns("training.json"))
        model = GraphModel.from_pretrained(partial).eval()
        if run.record["identity"]["model"] != model_identity(model):
            raise SystemExit(f"the run {run.id} scored another model than {fit / 'model'}")
        make_fidelity_set(model, {"images": synthetic_patches(size=224)}, partial / FIDELITY)
        make_card(
            partial,
            name=f"tysirai/{name}",
            version="v1",
            licenses={
                "code": "Apache-2.0",
                "weights": "Apache-2.0",
                "training_data": part["license"],
            },
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": f"https://huggingface.co/{spec['repository']}/resolve/"
                f"{spec['revision']}/{spec['file']}",
                "training_data": [
                    {
                        "dataset": f"undisclosed pretraining slides of {spec['repository']}",
                        "role": "pretrain",
                    },
                    {
                        "dataset": part["dataset"],
                        "role": "train",
                        "benchmark": part["benchmark"],
                        "part": "train",
                    },
                ],
            },
            fidelity={
                "set": FIDELITY,
                "tolerances": PROBE_TOLERANCES,
            },
            external=[
                {
                    "repository": spec["repository"],
                    "revision": spec["revision"],
                    "license": "Apache-2.0",
                }
            ],
            notes=[
                f"The encoder tysirai/{encoder}@v1 (unchanged) and a linear head for "
                f"{part['target']}, fitted by the TysirAI recipe probe/1: {recipe}.",
                "Head: scikit-learn logistic regression on standardized features (the "
                f"standardization folded into the head), C = {record['C']:g}, "
                + part["train"].format(
                    rows=record["train_rows"], metric=METRIC_NAMES[record["select"]["metric"]]
                )
                + ". The encoder is frozen.",
                scores_note(data, result),
                f"The weights of the encoder are not hosted by TysirAI: the graph loads "
                f"{spec['file']} of {spec['repository']} at {spec['revision'][:8]} and checks "
                "its SHA-256. The repository is gated: accept its terms on the Hub and set a "
                "Hugging Face token. The model folder holds the linear head only.",
                GPU_NOTE,
                RESEARCH,
            ],
        ).save(partial)
        check_card(partial)
    print(name, Path(staging) / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--staging", required=True, help="folder of the model folders")
    parser.add_argument("--model", action="append", choices=sorted(MODELS), help="only this one")
    parser.add_argument("--probe", type=Path, help="a fit of the recipe probe/1 to stage")
    parser.add_argument("--encoder", choices=sorted(MODELS), help="the encoder of --probe")
    parser.add_argument("--data", choices=sorted(DATA), help="the protocol of --probe")
    parser.add_argument("--scores", type=Path, help="tysirai evaluate --json of --probe")
    options = parser.parse_args()
    if options.probe is not None:
        if not (options.encoder and options.data and options.scores):
            parser.error("--probe needs --encoder, --data and --scores")
        stage_probe(
            options.probe, options.encoder, options.data, options.scores, Path(options.staging)
        )
        return
    for name in options.model or list(MODELS):
        stage(name, Path(options.staging))


if __name__ == "__main__":
    main()
