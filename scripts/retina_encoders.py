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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--model", action="append", choices=sorted(MODELS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))  # cxr_models
    for name in args.model or list(MODELS):
        stage(name, args.staging, args.originals, args.device)


if __name__ == "__main__":
    main()
