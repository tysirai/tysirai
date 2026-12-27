"""Stage the retina encoders of the retina pack (#400).

    python scripts/retina_encoders.py --staging STAGING_DIR --originals ORIGINALS [--model NAME ...]

1. `FLAIR`: the image encoder of FLAIR (Apache-2.0), hosted: its weights are in the model folder
   (`retina.FLAIRPreprocess@1`, `retina.FLAIRVision@1`).
2. `RETFound-MAE-CFP` and `RETFound-DINOv2-MEH`: the RETFound encoders (CC BY-NC 4.0, gated
   repositories). TysirAI hosts no copy of their weights: the graph loads the checkpoint of the
   original repository at a pinned commit, checked against its SHA-256 (`retina.RETFound@1`), so
   the model folder holds the graph, the fidelity set and the card only. Staging needs a Hugging
   Face token whose account has accepted the two gates.
3. `UrFound` (MIT): its checkpoint has the RETFound format and uses `retina.RETFound@1`, loaded
   from its repository in the same way.
4. `DINOv2-ViT-L` and `ViT-L-IN21k`: baselines that saw no retina image (Apache-2.0), the timm
   checkpoints of DINOv2 ViT-L/14 (LVD-142M) and of a supervised ViT-L/16 (ImageNet-21k, then
   ImageNet-1k). Loaded from their timm repositories at a pinned commit (`histo.HubTimmViT@1`; the
   ImageNet classifier is left out), as UrFound. Their original is timm itself, loading the same
   file with `pretrained=True`.

The original of each model is its own code, copied unchanged into ORIGINALS: `flair/model.py`
(github.com/jusiro/FLAIR), `retfound/models_vit.py` and `retfound/pos_embed.py`
(github.com/rmaphoh/RETFound), `urfound/models_vit.py` (github.com/yukkai/UrFound). Each file is
pinned to a commit and its SHA-256 (`UPSTREAM`), and refused before it runs when it differs. FLAIR
runs `VisionModel` and `FLAIRModel.preprocess_image` of `model.py`; RETFound and UrFound run their
`models_vit.py` with the loading of their `main_finetune.py` (key cleaning, `interpolate_pos_embed`,
`load_state_dict(strict=False)`) and their evaluation transform (Resize 256 bicubic, CenterCrop 224,
ImageNet mean and std). The script computes the features of 8 synthetic images of 256 x 320 with the
graph and with the original, and stops if they differ by more than `PORT_ATOL`. Every encoder
but FLAIR takes the same input: Resize 256 bicubic, CenterCrop 224, ImageNet mean and std.

    python scripts/retina_encoders.py --staging STAGING_DIR --probe FIT_DIR --encoder NAME \
        --data idrid-dr|idrid-dme|rfmid-risk|rfmid --scores EVAL_JSON

stages a probe fitted by a recipe of `src/tysirai/packs/retina/recipes/` (`FIT_DIR/model`,
`FIT_DIR/probe.json`) as `<encoder>-IDRiD-DR`, `-IDRiD-DME`, `-RFMiD-Risk` or `-RFMiD`: the model
folder, its fidelity set (the same 8 images) and its card, with the scores of
`tysirai evaluate --json` on the protocol of `--data` (a run of the run store). The card names
the training data of the encoder that a board compares with its test set (`PRETRAINED_ON`):
FLAIR and UrFound were pretrained on the RFMiD images, test split included, so their RFMiD
boards mark the overlap.

Built on: torch, torchvision, timm, safetensors, numpy, PIL, huggingface_hub, and the nodes of
`tysirai.packs.retina`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import types
from pathlib import Path
from typing import Any

import torch

FIDELITY = "fidelity"
# The upstream files the script runs, each at a pinned commit with its SHA-256: a file in
# ORIGINALS whose hash differs is refused before it runs (#416).
UPSTREAM = {
    "flair/model.py": (
        "jusiro/FLAIR",
        "04c2fd5478bfb422d398744e2bcf559298b156b0",
        "flair/modeling/model.py",
        "f64121aeb3ecf65e7a76b5e5eb3e09006b13057b14684c9213c8351df6eb3d46",
    ),
    "retfound/models_vit.py": (
        "rmaphoh/RETFound",
        "409f7b6167c2febd3cde29f8d6338d9137e59b47",
        "models_vit.py",
        "f5a91312fcbac14141405d24a92ac3a95e2573e98260bbd3c5b044792edd2f75",
    ),
    "retfound/pos_embed.py": (
        "rmaphoh/RETFound",
        "f0425f5526f0aebb35bfbf2159aa35922a5c5c0b",
        "util/pos_embed.py",
        "313da4d9178b59c429907cde34ab584409f1e20d9fa8f9d113642610d9548c09",
    ),
    "urfound/models_vit.py": (
        "yukkai/UrFound",
        "c1039899652d9ecce9c7b3a9481c01f628847dfb",
        "finetune/models_vit.py",
        "aac8cc98fe3296cc63306182736a4bc17528e4b1d2c3727dd2330d45f8d049f9",
    ),
}
PORT_ATOL = 1e-3
TOLERANCES = {"features": {"atol": 1e-3}}  # float32: the device changes the last digits
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
RESEARCH = "Research use only; not for diagnosis."
RETFOUND_PAPER = (
    "Zhou et al., A foundation model for generalizable disease detection from retinal images, "
    "Nature 622, 2023"
)
NON_COMMERCIAL = (
    "Non-commercial: the code and the weights of RETFound are under CC BY-NC 4.0 (the LICENSE of "
    "github.com/rmaphoh/RETFound and the README of the repository). The repository is gated: "
    "accept its terms on the Hub and set a Hugging Face token."
)

MODELS: dict[str, dict[str, Any]] = {
    "FLAIR": {
        "repository": "jusiro2/FLAIR",
        "revision": "5f6bdd0a068353dc41a896ba3abdd7c0f6d35938",
        "file": "model.safetensors",
        "license": "Apache-2.0",
        "paper": "Silva-Rodriguez et al., A Foundation Language-Image Model of the Retina (FLAIR): "
        "encoding expert knowledge in text supervision, Medical Image Analysis 99, 103357, 2025",
        "code": "https://github.com/jusiro/FLAIR",
        "training_data": "the public fundus datasets of the FLAIR paper",
        "data_license": "various (the public datasets of the FLAIR paper)",
        "notes": [
            "The image encoder of FLAIR: a ResNet-50 without its classifier, L2 normalized, a "
            "linear projection to 512 without bias, L2 normalized. The text encoder "
            "(Bio_ClinicalBERT) is left out, so the model gives the 512 image embedding.",
            "Preprocessing as FLAIRModel.preprocess_image: intensities in [0, 1], the longer side "
            "resized to 512 (bilinear, antialiasing), zeros padded to the right and the bottom.",
        ],
    },
    "RETFound-MAE-CFP": {
        "repository": "YukunZhou/RETFound_mae_natureCFP",
        "revision": "556830f78214f0e8da35af965292ac5a3180ac47",
        "file": "RETFound_mae_natureCFP.pth",
        "sha256": "e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485",
        "key": "model",
        "arch": "vit_large_patch16_224",
        "args": {"global_pool": "avg"},
        "license": "CC-BY-NC-4.0",
        "paper": RETFOUND_PAPER,
        "code": "https://github.com/rmaphoh/RETFound",
        "training_data": "the color fundus photographs of the RETFound paper",
        "data_license": "not public",
        "notes": [
            "RETFound pretrained with a masked autoencoder on color fundus photographs: a "
            "ViT-L/16; the features are the mean of the patch tokens, then fc_norm (the "
            "global_pool of RETFound), 1,024. The checkpoint has no fc_norm: it keeps its initial "
            "values (weight one, bias zero), as at the start of fine-tuning in RETFound.",
            NON_COMMERCIAL,
        ],
    },
    "RETFound-DINOv2-MEH": {
        "repository": "YukunZhou/RETFound_dinov2_meh",
        "revision": "6dff4c76632983267a6ae3000f7852b1f8667d9c",
        "file": "RETFound_dinov2_meh.pth",
        "sha256": "a3feeaf69b44a0baa0934162d06b11ca517d1ca71a8459e04ef72c287d4e7124",
        "key": "teacher",
        "arch": "vit_large_patch14_dinov2",
        "args": {"img_size": 224},
        "license": "CC-BY-NC-4.0",
        "paper": RETFOUND_PAPER,
        "code": "https://github.com/rmaphoh/RETFound",
        "training_data": "a part of the AlzEye data (the README of the repository)",
        "data_license": "not public",
        "notes": [
            "RETFound pretrained with DINOv2: a ViT-L/14 (the teacher of the checkpoint); the "
            "position embedding of 518 x 518 is interpolated (bicubic) to 224 x 224 as in "
            "RETFound; the features are the class token after the last norm, 1,024.",
            NON_COMMERCIAL,
        ],
    },
    "UrFound": {
        "repository": "yyyyk/UrFound",
        "revision": "44c2700f9225518259cc18d1e3246478f20af8d0",
        "file": "urfound_mm.pth",
        "sha256": "8a26bf1a64d449d30fe6fc5faabea48431aa6c15a743d324b8e16271109942e3",
        "key": "model",
        "arch": "vit_base_patch16_224",
        "args": {"global_pool": "avg"},
        "license": "MIT",
        "paper": "Yu et al., UrFound: Towards Universal Retinal Foundation Models via "
        "Knowledge-Guided Masked Modeling, MICCAI 2024",
        "code": "https://github.com/yukkai/UrFound",
        "training_data": "the pretraining datasets of FLAIR (the README of the repository)",
        "data_license": "various (the public datasets of the FLAIR paper)",
        "notes": [
            "UrFound: a ViT-B/16 pretrained by knowledge-guided masked modeling; its checkpoint "
            "has the format of RETFound. The features are the mean of the patch tokens, then "
            "fc_norm (the global_pool of its fine-tuning code), 768; fc_norm keeps its initial "
            "values. The text encoder of the checkpoint is left out.",
            "The weights are not hosted by TysirAI: the graph loads the checkpoint of the "
            "repository at its commit and checks its SHA-256.",
        ],
    },
}


BASELINE = (
    "A baseline that saw no retina image: it shows what the retina pretraining of the other "
    "encoders adds."
)
MODELS["DINOv2-ViT-L"] = {
    "repository": "timm/vit_large_patch14_dinov2.lvd142m",
    "revision": "4741e1cafbf45415e77074bb0cb42dba76c8684a",
    "file": "model.safetensors",
    "sha256": "0424a5d1b515278cba3c6640ccbeaacc41de59d3a93df0dd5e494285eea2b355",
    "arch": "vit_large_patch14_dinov2",
    "args": {"dynamic_img_size": True},
    "license": "Apache-2.0",
    "paper": "Oquab et al., DINOv2: Learning Robust Visual Features without Supervision, TMLR 2024",
    "code": "https://github.com/facebookresearch/dinov2",
    "training_data": "LVD-142M (natural images)",
    "data_license": "not public",
    "notes": [
        "DINOv2 ViT-L/14 (timm checkpoint of LVD-142M): the position embedding of 518 x 518 is "
        "interpolated by timm to the 224 x 224 input at each call (dynamic_img_size); the "
        "features are the class token after the last norm, 1,024.",
        BASELINE,
    ],
}
MODELS["ViT-L-IN21k"] = {
    "repository": "timm/vit_large_patch16_224.augreg_in21k_ft_in1k",
    "revision": "0930ab3308b84cb2ae091a4a80703c459412a4c7",
    "file": "model.safetensors",
    "sha256": "109390825a5bada2864f1b74445a63d29c51ef079c349644bc98996c452f6cf1",
    "arch": "vit_large_patch16_224",
    "args": {},
    "drop_head": True,
    "license": "Apache-2.0",
    "paper": "Steiner et al., How to train your ViT? Data, Augmentation, and Regularization in "
    "Vision Transformers, TMLR 2022",
    "code": "https://github.com/google-research/vision_transformer",
    "training_data": "ImageNet-21k, then ImageNet-1k (natural images)",
    "data_license": "ImageNet terms of access",
    "notes": [
        "A supervised ViT-L/16 (timm checkpoint, AugReg, ImageNet-21k then ImageNet-1k): the "
        "ImageNet classifier is left out; the features are the class token after the last "
        "norm, 1,024.",
        BASELINE,
    ],
}
TIMM_BASELINES = ("DINOv2-ViT-L", "ViT-L-IN21k")


def graph(name: str) -> dict[str, Any]:
    spec = MODELS[name]
    if name == "FLAIR":
        pre = {"type": "retina.FLAIRPreprocess@1", "args": {"size": 512}}
        enc = {"type": "retina.FLAIRVision@1", "args": {"dim": 512}}
    else:
        pre = {
            "type": "histo.Preprocess@2",
            "args": {
                "resize": 256,
                "crop": 224,
                "mean": list(IMAGENET[0]),
                "std": list(IMAGENET[1]),
                "interpolation": "bicubic",
            },
        }
        keys: tuple[str, ...] = ("file", "sha256", "arch", "args")
        if name in TIMM_BASELINES:
            enc_type = "histo.HubTimmViT@1"
            keys += ("drop_head",) if spec.get("drop_head") else ()
        else:
            enc_type, keys = "retina.RETFound@1", (*keys, "key")
        enc = {
            "type": enc_type,
            "args": {
                "model": spec["repository"],
                "revision": spec["revision"],
                **{k: spec[k] for k in keys},
            },
        }
    return {
        "schema": "graph/1",
        "task": "medical/retina/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {**pre, "inputs": {"images": "images"}},
            "enc": {**enc, "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }


def synthetic_images(count: int = 8, height: int = 256, width: int = 320) -> torch.Tensor:
    """`(count, 3, height, width)` uint8: smooth random images (noise on a 16 x 16 grid,
    resized bilinear), not square, so the FLAIR padding is exercised."""
    generator = torch.Generator().manual_seed(0)
    small = torch.rand(count, 3, height // 16, width // 16, generator=generator)
    big = torch.nn.functional.interpolate(small, size=(height, width), mode="bilinear")
    return (big * 255).round().to(torch.uint8)


def _hub_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    spec = MODELS[name]
    return Path(hf_hub_download(spec["repository"], spec["file"], revision=spec["revision"]))


def _flair_original(originals: Path) -> dict[str, Any]:
    """`ProjectionLayer`, `VisionModel` and `preprocess_image` of FLAIR's `model.py`, run as
    written (the rest of the module needs the text encoder and the package of FLAIR)."""
    import numpy as np
    import torchvision

    tree = ast.parse(_checked(originals, "flair/model.py").decode("utf-8"))
    namespace: dict[str, Any] = {"torch": torch, "torchvision": torchvision, "np": np}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("ProjectionLayer", "VisionModel"):
            exec(compile(ast.Module([node], []), "model.py", "exec"), namespace)
        if isinstance(node, ast.ClassDef) and node.name == "FLAIRModel":
            pre = next(
                f
                for f in node.body
                if isinstance(f, ast.FunctionDef) and f.name == "preprocess_image"
            )
            exec(compile(ast.Module([pre], []), "model.py", "exec"), namespace)
    return namespace


def original(name: str, images: torch.Tensor, originals: Path, device: str) -> torch.Tensor:
    """The features of the original code of `name` on `images` `(B, 3, H, W)` uint8."""
    from tysirai.models.safety import load_checkpoint

    spec = MODELS[name]
    if name == "FLAIR":
        from safetensors.torch import load_file

        flair = _flair_original(originals)
        flair["device"] = device
        state = load_file(_hub_file(name))
        prefix = "vision_model."
        net = flair["VisionModel"](vision_type="resnet_v1", pretrained=False, proj_dim=512)
        net.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
        )
        net = net.to(device).eval()
        size = types.SimpleNamespace(image_size=512)
        with torch.inference_mode():
            pixels = torch.cat(
                [
                    flair["preprocess_image"](size, image.permute(1, 2, 0).numpy().copy())
                    for image in images
                ]
            )
            return net(pixels).cpu()

    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(*IMAGENET),
        ]
    )

    def pixels() -> torch.Tensor:
        return torch.stack(
            [transform(Image.fromarray(image.permute(1, 2, 0).numpy())) for image in images]
        ).to(device)

    if name in TIMM_BASELINES:
        import timm

        # timm loads its own checkpoint (pretrained=True) and drops the classifier (num_classes=0)
        net = timm.create_model(
            spec["arch"],
            pretrained=True,
            pretrained_cfg_overlay={"file": str(_hub_file(name)), "custom_load": False},
            num_classes=0,
            **spec["args"],
        )
        with torch.inference_mode():
            return net.to(device).eval()(pixels()).cpu()

    folder = originals / ("urfound" if name == "UrFound" else "retfound")
    vit = _module(originals, f"{folder.name}/models_vit.py", f"{name}_models_vit")
    # the restricted loader of TysirAI: the training arguments of the MAE checkpoints
    # (argparse.Namespace) are read as empty stand-ins, never run
    checkpoint = load_checkpoint(_hub_file(name), key=spec["key"], module=True, max_bytes=5 << 30)
    checkpoint = {
        k.replace("backbone.", "").replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2."): v
        for k, v in checkpoint.items()
    }
    if name == "RETFound-DINOv2-MEH":
        import timm

        net = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m", pretrained=False, img_size=224, num_classes=0
        )
    elif name == "UrFound":
        net = vit.vit_base_patch16(img_size=224, num_classes=0, global_pool=True)
    else:
        net = vit.RETFound_mae(img_size=224, num_classes=0, global_pool=True)
    # the fine-tuning code of UrFound calls the same function, a no-op for its 14 x 14 grid
    pos_embed = _module(originals, "retfound/pos_embed.py", "retfound_pos_embed")
    pos_embed.interpolate_pos_embed(net, checkpoint)
    missing = net.load_state_dict(checkpoint, strict=False).missing_keys
    if any(not k.startswith("fc_norm.") for k in missing):
        raise SystemExit(f"{name}: the original loading misses {missing}")
    net = net.to(device).eval()
    with torch.inference_mode():
        if name == "RETFound-DINOv2-MEH":
            return net(pixels()).cpu()
        return (
            net.forward_features(pixels()).reshape(len(images), -1).cpu()
        )  # (B, 1, D) in RETFound


def _checked(originals: Path, file: str) -> bytes:
    """The bytes of an upstream file of ORIGINALS, refused unless they are the pinned version."""
    repository, commit, path, sha256 = UPSTREAM[file]
    data = (originals / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(
            f"{file} is not the pinned upstream file; copy it unchanged from "
            f"https://raw.githubusercontent.com/{repository}/{commit}/{path}"
        )
    return data


def _module(originals: Path, file: str, name: str) -> types.ModuleType:
    """Run the checked bytes themselves: the import loader would reopen the file (or a .pyc)."""
    code = compile(_checked(originals, file), file, "exec")
    module = types.ModuleType(name)
    exec(code, module.__dict__)
    return module


def check_features(ours: torch.Tensor, want: torch.Tensor, atol: float = PORT_ATOL) -> float:
    diff = float((ours - want).abs().max())
    if not bool(ours.isfinite().all() and want.isfinite().all()) or not diff <= atol:
        raise SystemExit("the features differ from the original model, or are not finite")
    return diff


def stage(name: str, staging: Path, originals: Path, device: str) -> None:
    from cxr_models import staged  # scripts/cxr_models.py, next to this script

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import retina  # noqa: F401  (registers the nodes)

    spec = MODELS[name]
    images = synthetic_images()
    want = original(name, images, originals, device)  # first: freed before the graph loads
    torch.cuda.empty_cache()
    model = GraphModel(graph(name)).eval()
    if name == "FLAIR":
        from safetensors.torch import load_file

        state = load_file(_hub_file(name))
        encoder = model.executor.node("enc")
        prefix = "vision_model.model."
        encoder.net.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
        )
        encoder.projection.weight.data.copy_(
            state["vision_model.projection_head_vision.projection.weight"]
        )
    model.to(device)
    with torch.inference_mode():
        ours = model(images=images.to(device))["features"].cpu()
    diff = check_features(ours, want)
    print(f"{name}: features {tuple(ours.shape)}, max difference to the original {diff:.2e}")
    model.to("cpu")
    hosted = name == "FLAIR"
    weights_url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/"
    reference = (
        "VisionModel and FLAIRModel.preprocess_image of the model.py of FLAIR"
        if hosted
        else "timm, loading the same file with pretrained=True, with the same transform"
        if name in TIMM_BASELINES
        else "the models_vit.py and the checkpoint loading of the fine-tuning code of "
        + ("UrFound" if name == "UrFound" else "RETFound")
        + ", with its evaluation transform"
    )
    with staged(Path(staging) / name) as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / FIDELITY)
        external = (
            []
            if hosted
            else [
                {
                    "repository": spec["repository"],
                    "revision": spec["revision"],
                    "license": spec["license"],
                }
            ]
        )
        make_card(
            folder,
            name=f"tysirai/{name}",
            version="v1",
            licenses={
                "code": spec["license"],
                "weights": spec["license"],
                "training_data": spec["data_license"],
            },
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": weights_url + spec["file"],
                "training_data": [{"dataset": spec["training_data"], "role": "pretrain"}],
            },
            fidelity={"set": FIDELITY, "tolerances": TOLERANCES},
            external=external or None,
            notes=[
                *spec["notes"],
                f"Fidelity: on 8 synthetic 256 x 320 images the features match the original "
                f"({reference}) within {diff:.1e}.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print(name, Path(staging) / name)


# The catalog datasets in the pretraining data of an encoder, from its own code or README:
# FLAIR, local_data/prepare_partitions.py (the same file at the commit of UPSTREAM) reads the
# three splits of RFMiD and the training images of the IDRiD grading set; UrFound, table 1 of its
# README, lists RFMiD (3,170 images) and no IDRiD set. The RETFound cards name neither.
IDRID_TRAIN = {
    "dataset": "tysirai/IDRiD-Cls@v1",
    "role": "pretrain",
    "benchmark": "retina/idrid-official@v1",
    "part": "train",
}
PRETRAINED_ON: dict[str, list[dict[str, str]]] = {
    "FLAIR": [{"dataset": "tysirai/RFMiD-Cls@v1", "role": "pretrain"}, IDRID_TRAIN],
    "UrFound": [{"dataset": "tysirai/RFMiD-Cls@v1", "role": "pretrain"}],
}
RECIPES = {
    "RETFound-MAE-CFP": "retfound-mae",
    "RETFound-DINOv2-MEH": "retfound-dinov2",
    "FLAIR": "flair",
    "UrFound": "urfound",
    "DINOv2-ViT-L": "dinov2-vitl",
    "ViT-L-IN21k": "vitl-in21k",
}
IDRID = {
    "dataset": "tysirai/IDRiD-Cls@v1",
    "benchmark": "retina/idrid-official@v1",
    "test": "IDRiD",
    "val": [],
    "holdout": 0.1,
    "train": "fitted on the {rows:,} images of the official IDRiD training split; C chosen by "
    "{metric} on {held} of them (seed {seed}), the official split having no validation part",
    "metrics": ("quadratic_kappa", "accuracy", "balanced_accuracy", "f1_macro"),
}
RFMID = {
    "dataset": "tysirai/RFMiD-Cls@v1",
    "benchmark": "retina/rfmid-official@v1",
    "test": "RFMiD",
    "val": ["valid"],
    "holdout": None,
    "train": "fitted on the {rows:,} images of the official RFMiD training split; C chosen by "
    "{metric} on the official validation split",
}
DATA: dict[str, dict[str, Any]] = {
    "idrid-dr": {
        **IDRID,
        "suffix": "IDRiD-DR",
        "column": "dr_grade",
        "protocol": "retina/idrid-dr@v1",
        "classes": 5,
        "target": "the diabetic retinopathy grade of IDRiD (0 to 4)",
    },
    "idrid-dme": {
        **IDRID,
        "suffix": "IDRiD-DME",
        "column": "dme_grade",
        "protocol": "retina/idrid-dme@v1",
        "classes": 3,
        "target": "the risk of diabetic macular edema of IDRiD (grade 0 to 2)",
    },
    "rfmid-risk": {
        **RFMID,
        "suffix": "RFMiD-Risk",
        "column": "disease_risk",
        "protocol": "retina/rfmid-risk@v1",
        "classes": 2,
        "target": "the disease risk of RFMiD (normal or abnormal)",
        "metrics": ("auroc", "accuracy", "balanced_accuracy", "f1_macro"),
    },
    "rfmid": {
        **RFMID,
        "suffix": "RFMiD",
        "column": "diseases",
        "protocol": "retina/rfmid@v1",
        "classes": 28,
        "target": "the 28 disease labels of RFMiD (one logistic regression per label)",
        "metrics": ("auroc_mean",),
    },
}
METRIC_NAMES = {
    "quadratic_kappa": "quadratic kappa",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "f1_macro": "macro F1",
    "auroc": "AUROC",
    "auroc_mean": "mean AUROC",
}
# float32 encoder and head: the device changes the last digits of the features (TOLERANCES)
PROBE_TOLERANCES = {
    "cls:logits": {"atol": 0.01},
    "cls:probs": {"atol": 0.001},
    "multilabel:logits": {"atol": 0.01},
    "multilabel:probs": {"atol": 0.001},
}


def scores_note(data: str, result: dict[str, Any]) -> str:
    """The test scores of `tysirai evaluate --json`, primary metric with its interval first."""
    spec = DATA[data]
    row = result["datasets"][spec["test"]]
    first, *rest = spec["metrics"]
    low, high = row[f"{first}_interval"]
    text = "".join(f", {METRIC_NAMES[m]} {row[m]:.3f}" for m in rest if m in row)
    return (
        f"{spec['test']} test split (protocol {spec['protocol']}): {METRIC_NAMES[first]} "
        f"{row[first]:.3f} (95% interval {low:.3f} to {high:.3f}){text}."
    )


def check_fit(record: dict[str, Any], fitted: dict[str, Any], encoder: str, data: str) -> None:
    """Stop unless the fit (its `probe.json` and its saved graph) is of the recipe of `encoder`
    on `data`: the train and val splits, the holdout, the target and classes, and the encoder
    graph."""
    recipe, part = record["recipe"], DATA[data]
    splits = {
        side: [(s["dataset"], s["split"]) for s in recipe["data"][side]]
        for side in ("train", "val")
    }
    want = {
        "train": [(part["dataset"], "train")],
        "val": [(part["dataset"], s) for s in part["val"]],
    }
    # the probe uses the holdout only without val splits; with them it keeps its default
    holdout = None if recipe["data"]["val"] else recipe.get("holdout")
    target = (recipe["data"].get("media", "image"), recipe["data"].get("target"))
    if (
        splits != want
        or recipe["classes"] != part["classes"]
        or holdout != part["holdout"]
        or recipe.get("holdout_group") is not None
        or target != ("image", part["column"])
    ):
        raise SystemExit(
            f"the fit was trained on {splits} with holdout {holdout} "
            f"(group {recipe.get('holdout_group')}), target {target}, {recipe['classes']} "
            f"classes: not as the {data} recipe"
        )
    ours = {k: fitted["nodes"][k] for k in ("pre", "enc")}
    theirs = graph(encoder)["nodes"]
    if any(
        ours[k]["type"] != theirs[k]["type"] or ours[k].get("args", {}) != theirs[k]["args"]
        for k in ours
    ):
        raise SystemExit(f"the fit is not of the encoder {encoder}")


def stage_probe(fit: Path, encoder: str, data: str, scores: Path, staging: Path) -> None:
    import json
    import shutil

    from cxr_models import staged

    from tysirai.core.model import GraphModel
    from tysirai.eval.evaluator import model_identity
    from tysirai.eval.protocol import load_protocol
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import retina  # noqa: F401  (registers the nodes)
    from tysirai.runs.store import RunStore, canonical_hash

    spec, part = MODELS[encoder], DATA[data]
    record = json.loads((fit / "probe.json").read_text(encoding="utf-8"))
    fitted = json.loads((fit / "model" / "config.json").read_text(encoding="utf-8"))
    check_fit(record, fitted, encoder, data)
    result = json.loads(scores.read_text(encoding="utf-8"))
    if result.get("protocol") != part["protocol"]:
        raise SystemExit(f"{scores} is not a run of {part['protocol']}")
    run = RunStore().get(str(result.get("id")))
    if run is None:
        raise SystemExit(f"the run {result.get('id')} of {scores} is not in the run store")
    if run.record["identity"].get("limit") is not None:
        raise SystemExit(f"the run {run.id} scored only the first samples of each dataset")
    # the content of the protocol, not only its name, as the board checks it
    if run.record["identity"]["protocol"].get("sha256") != canonical_hash(
        load_protocol(part["protocol"]).identity()
    ):
        raise SystemExit(f"the run {run.id} scored another content of {part['protocol']}")
    name = f"{encoder}-{part['suffix']}"
    recipe = f"src/tysirai/packs/retina/recipes/{RECIPES[encoder]}-{data}-v1.yaml"
    validation = [
        {"dataset": part["dataset"], "role": "validation", "benchmark": part["benchmark"],
         "part": split}
        for split in part["val"]
    ]  # fmt: skip
    hosted = encoder == "FLAIR"
    with staged(Path(staging) / name) as partial:
        shutil.copytree(fit / "model", partial, ignore=shutil.ignore_patterns("training.json"))
        model = GraphModel.from_pretrained(partial).eval()
        if run.record["identity"]["model"] != model_identity(model):
            raise SystemExit(f"the run {run.id} scored another model than {fit / 'model'}")
        make_fidelity_set(model, {"images": synthetic_images()}, partial / FIDELITY)
        make_card(
            partial,
            name=f"tysirai/{name}",
            version="v1",
            licenses={
                "code": spec["license"],
                "weights": spec["license"],
                "training_data": f"{spec['data_license']}; CC-BY-4.0 ({part['test']})",
            },
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": f"https://huggingface.co/{spec['repository']}/resolve/"
                f"{spec['revision']}/{spec['file']}",
                "training_data": [
                    {"dataset": spec["training_data"], "role": "pretrain"},
                    *PRETRAINED_ON.get(encoder, []),
                    {
                        "dataset": part["dataset"],
                        "role": "train",
                        "benchmark": part["benchmark"],
                        "part": "train",
                    },
                    *validation,
                ],
            },
            fidelity={
                "set": FIDELITY,
                "tolerances": {
                    k: v for k, v in PROBE_TOLERANCES.items() if k in model.document.outputs
                },
            },
            external=None
            if hosted
            else [
                {
                    "repository": spec["repository"],
                    "revision": spec["revision"],
                    "license": spec["license"],
                }
            ],
            notes=[
                f"The encoder tysirai/{encoder}@v1 (unchanged) and a linear head for "
                f"{part['target']}, fitted by the TysirAI recipe probe/1: {recipe}.",
                "Head: scikit-learn logistic regression on standardized features (the "
                f"standardization folded into the head), C = {record['C']:g}, "
                + part["train"].format(
                    rows=record["train_rows"],
                    metric=METRIC_NAMES[record["select"]["metric"]],
                    held=record["select"]["rows"],
                    seed=record["recipe"]["seed"],
                )
                + ". The encoder is frozen.",
                scores_note(data, result),
                *(
                    ["The weights of the encoder are in the model folder (Apache-2.0)."]
                    if hosted
                    else [
                        f"The weights of the encoder are not hosted by TysirAI: the graph loads "
                        f"{spec['file']} of {spec['repository']} at {spec['revision'][:8]} and "
                        "checks its SHA-256. The model folder holds the linear head only."
                    ]
                ),
                *[n for n in spec["notes"] if n == NON_COMMERCIAL],
                *(
                    [
                        "Test overlap: the encoder was pretrained on the RFMiD images, test split "
                        "included (see the training data), so its RFMiD scores are not those of a "
                        "model that never saw the test images."
                    ]
                    if encoder in PRETRAINED_ON and data.startswith("rfmid")
                    else []
                ),
                RESEARCH,
            ],
        ).save(partial)
        check_card(partial)
    print(name, Path(staging) / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--originals", type=Path, help="the upstream files (encoders only)")
    parser.add_argument("--model", action="append", choices=sorted(MODELS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probe", type=Path, help="a fit of a retina probe/1 recipe to stage")
    parser.add_argument("--encoder", choices=sorted(MODELS), help="the encoder of --probe")
    parser.add_argument("--data", choices=sorted(DATA), help="the protocol of --probe")
    parser.add_argument("--scores", type=Path, help="tysirai evaluate --json of --probe")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))  # cxr_models
    if args.probe is not None:
        if not (args.encoder and args.data and args.scores):
            parser.error("--probe needs --encoder, --data and --scores")
        stage_probe(args.probe, args.encoder, args.data, args.scores, args.staging)
        return
    if args.originals is None:
        parser.error("staging the encoders needs --originals")
    for name in args.model or list(MODELS):
        stage(name, args.staging, args.originals, args.device)


if __name__ == "__main__":
    main()
