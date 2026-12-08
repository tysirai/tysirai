"""Runners of the original code, for the `reference` stage of `str_models.py`.

A runner is `runner(src, checkpoint, device) -> predict`: `src` is the folder of the original
code (`ORIGINAL_SRC`, never stored), `checkpoint` the original weight file, `device` where the
model runs (CPU for the fidelity sets). `predict(images)` takes a batch `(B, 3, H, W)`, or a
list of `(3, H, W)`, with values in [0, 255] (the fidelity inputs, or benchmark images), and
returns the graph outputs that the fidelity set compares, `{output: list}`, computed by the
original model and decoding.
Only the resizing comes from TysirAI (`str.ImageProcessor@1`), so the check covers the network
and the decoding.

The PARSeq code needs timm 0.4.12 (its requirements.txt), first on the path; its training
libraries are replaced by stand-ins (`_training_stubs`).

Built on: torch, transformers (the slow GPT-2 and BERT tokenizers of MGP-STR), timm 0.4.12
(PARSeq and its ABINet), the original code.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
BERT = ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594")


def _cumprod_last(p: torch.Tensor) -> float:
    return float(p.cumprod(dim=0)[-1]) if p.numel() else 0.0


Predict = Callable[[torch.Tensor | list[torch.Tensor]], dict[str, Any]]


def _pixels(process: Any, images: torch.Tensor | list[torch.Tensor], device: str) -> torch.Tensor:
    """The processed batch; a list of images of different sizes is processed image by image."""
    if isinstance(images, list):
        return torch.cat([process(images=t[None])["pixels"] for t in images]).to(device)
    return process(images=images)["pixels"].to(device)


def mgp_str(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """MGP-STR-Base: `modules/mgp_str.py` of OCR/MGP-STR, and the fused decoding of its
    `test_final.py` (the answer of the most confident head, strictly above the previous one)."""
    from transformers import BertTokenizer, GPT2Tokenizer

    from tysirai.models.safety import load_checkpoint
    from tysirai.packs.str.nodes.processing import ImageProcessor

    sys.path.insert(0, str(src))
    mgp = importlib.import_module("modules.mgp_str")
    model = mgp.MGPSTR(
        batch_max_length=27, img_size=(32, 128), patch_size=4, embed_dim=768, depth=12,
        num_heads=12, mlp_ratio=4, qkv_bias=True, num_classes=38, in_chans=3,
    )  # fmt: skip
    model.reset_classifier(38)
    state = load_checkpoint(checkpoint)
    model.load_state_dict({k.removeprefix("module.mgp_str."): v for k, v in state.items()})
    model.eval().to(device)
    bpe = GPT2Tokenizer.from_pretrained(GPT2[0], revision=GPT2[1])
    wp = BertTokenizer.from_pretrained(BERT[0], revision=BERT[1])
    character = ["[GO]", "[s]", *"0123456789abcdefghijklmnopqrstuvwxyz"]
    process = ImageProcessor(image_size=(32, 128), channels_size=3, resize_method="bicubic")

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            _, char, bpe_logits, wp_logits = model(pixels, is_eval=True)
        return {"text:labels": _mgp_fuse(character, bpe, wp, char, bpe_logits, wp_logits)}

    return predict


def _mgp_fuse(
    character: list[str], bpe: Any, wp: Any, char: torch.Tensor, bpe_logits: torch.Tensor,
    wp_logits: torch.Tensor,
) -> list[str]:  # fmt: skip
    """The fused answers of `test_final.py` (most confident head, strictly above the last)."""

    def head(logits: torch.Tensor) -> tuple[list[list[int]], torch.Tensor]:
        return logits.argmax(-1)[:, 1:].tolist(), torch.softmax(logits, 2).amax(2)[:, 1:]

    (ci, cp), (bi, bp), (wi, wpp) = head(char), head(bpe_logits), head(wp_logits)
    labels = []
    for n in range(len(ci)):
        best, answer = 0.0, ""
        c = "".join(character[i] for i in ci[n])
        cut = c.find("[s]")
        candidates = [(c[:cut], cp[n][: cut + 1])]
        b = bpe.decode(bi[n])
        k = bi[n].index(2) if 2 in bi[n] else -1
        candidates.append((b[: b.find("#")], bp[n][: k + 1]))
        w = "".join(wp.decode(wi[n]).split())
        k = wi[n].index(102) if 102 in wi[n] else -1
        candidates.append((w[: w.find("[SEP]")], wpp[n][: k + 1]))
        for text, probs in candidates:
            score = _cumprod_last(probs)
            if score > best:
                best, answer = score, text
        labels.append(answer)
    return labels


def _missing(module: str) -> bool:
    """Neither installed nor already replaced by a stand-in (a second runner in one process)."""
    return module not in sys.modules and importlib.util.find_spec(module) is None


_LIGHTNING_ALLOWED = {
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("collections", "OrderedDict"), ("builtins", "dict"), ("builtins", "set"),
    ("builtins", "list"), ("builtins", "tuple"),
}  # fmt: skip


def training_checkpoint(path: Path) -> dict[str, Any]:
    """A training checkpoint of PyTorch Lightning (CLIP4STR) or MMEngine (MAERec), which
    `torch.load(weights_only=True)` refuses (it also holds the optimizer, the hyperparameters
    or the message hub). The unpickler resolves only the tensor
    rebuild functions, the storages and plain containers; every other name becomes an inert
    stand-in, so no pickled code runs. The `state_dict` is checked to hold only tensors."""
    import pickle
    import types

    class Inert:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __call__(self, *args: Any, **kwargs: Any) -> Inert:
            return Inert()

        def __setstate__(self, state: Any) -> None:
            pass

        def __setitem__(self, key: Any, value: Any) -> None:
            pass

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if (module, name) in _LIGHTNING_ALLOWED:
                return super().find_class(module, name)
            if module == "torch" and name.endswith("Storage"):  # dtype markers of storages
                return getattr(torch, name)
            return Inert  # a class: NEWOBJ needs a type

    restricted = types.ModuleType("pickle")
    restricted.Unpickler = Unpickler  # type: ignore[attr-defined]
    # the legacy (non-ZIP) format reads its header with `load`: restricted too
    restricted.load = lambda file, **kwargs: Unpickler(file, **kwargs).load()  # type: ignore[attr-defined]
    data = torch.load(path, map_location="cpu", weights_only=False, pickle_module=restricted)
    state = data["state_dict"]
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError(f"{path.name}: the state_dict holds values other than tensors")
    return dict(data)


def training_state(path: Path) -> dict[str, torch.Tensor]:
    """The `state_dict` of a training checkpoint (`training_checkpoint`)."""
    return dict(training_checkpoint(path)["state_dict"])


def _training_stubs() -> None:
    """Stand-ins for the training libraries that the PARSeq code imports at module level
    (pytorch_lightning 1.4, nltk): the test-time forward pass uses only `save_hyperparameters`
    and `device` of `LightningModule`, so they replace any installed version (pytorch_lightning
    2 no longer has the names the code imports)."""
    import types

    from torch import nn

    if True:  # one block, so the stand-ins stay together

        class LightningModule(nn.Module):
            def save_hyperparameters(self, *args: Any, **kwargs: Any) -> None:
                pass

            @property
            def device(self) -> torch.device:
                return next(self.parameters()).device

            _device = device  # the private name that CLIP4STR reads

        pl = types.ModuleType("pytorch_lightning")
        pl.LightningModule = LightningModule  # type: ignore[attr-defined]
        pl.__path__ = []  # a package, so its submodules import
        utilities = types.ModuleType("pytorch_lightning.utilities")
        utilities.rank_zero_info = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        types_ = types.ModuleType("pytorch_lightning.utilities.types")
        types_.EPOCH_OUTPUT = types_.STEP_OUTPUT = Any  # type: ignore[attr-defined]
        saving = types.ModuleType("pytorch_lightning.core.saving")
        saving.ModelIO = object  # type: ignore[attr-defined]  # Lightning checkpoints only
        sys.modules.update(
            {
                "pytorch_lightning": pl,
                "pytorch_lightning.utilities": utilities,
                "pytorch_lightning.utilities.types": types_,
                "pytorch_lightning.core": types.ModuleType("pytorch_lightning.core"),
                "pytorch_lightning.core.saving": saving,
            }
        )
    if _missing("pkg_resources"):  # CLIP4STR: only its `packaging`
        import packaging.version

        resources = types.ModuleType("pkg_resources")
        resources.packaging = packaging  # type: ignore[attr-defined]
        sys.modules["pkg_resources"] = resources
    if _missing("nltk"):
        nltk = types.ModuleType("nltk")
        nltk.edit_distance = None  # type: ignore[attr-defined]  # used for metrics only
        sys.modules["nltk"] = nltk


def _strhub_model(src: Path, checkpoint: Path, model: str, experiment: str | None = None) -> Any:
    """A model of baudm/parseq built as its `hubconf.py` does, with the released weights; needs
    timm 0.4.12 (the version of its requirements.txt)."""
    import yaml

    from tysirai.models.safety import load_checkpoint

    _training_stubs()
    sys.path.insert(0, str(src))
    config = yaml.safe_load((src / "configs" / "main.yaml").read_text())["model"]
    config.update(yaml.safe_load((src / "configs/charset/94_full.yaml").read_text())["model"])
    config.update(yaml.safe_load((src / f"configs/model/{model}.yaml").read_text()))
    if experiment:
        path = src / f"configs/experiment/{experiment}.yaml"
        config.update(yaml.safe_load(path.read_text())["model"])
    module, _, name = config.pop("_target_").rpartition(".")
    system = getattr(importlib.import_module(module), name)(**config)
    system.load_state_dict(load_checkpoint(checkpoint))
    return system.eval()


def parseq(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """PARSeq of baudm/parseq v1.0.0, decoded as its `read.py`: bicubic 32 x 128, normalized
    to [-1, 1], autoregressive decoding with one refinement, `tokenizer.decode` of the softmax."""
    from tysirai.packs.str.nodes.processing import ImageProcessor

    model = _strhub_model(src, checkpoint, "parseq").to(device)
    process = ImageProcessor(
        image_size=(32, 128), channels_size=3, resize_method="bicubic", normalize=[0.5, 0.5]
    )

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            labels, _ = model.tokenizer.decode(model(pixels).softmax(-1))
        return {"text:labels": labels}

    return predict


def _old_decoder_layers(model: Any) -> None:
    """The ABINet decoder layers have no `self_attn`, which `nn.TransformerDecoder` of recent
    PyTorch reads, and take fewer arguments than it passes: give them both (no change to the
    computation)."""
    import inspect
    import types

    for module in model.modules():
        if type(module).__name__ == "TransformerDecoderLayer" and not hasattr(module, "self_attn"):
            object.__setattr__(module, "self_attn", types.SimpleNamespace(batch_first=False))
            accepted = inspect.signature(module.forward).parameters
            forward = module.forward
            module.forward = lambda *a, _f=forward, _p=accepted, **k: _f(  # type: ignore[method-assign]
                *a, **{n: v for n, v in k.items() if n in _p}
            )


def abinet(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """ABINet of baudm/parseq v1.0.0 (run as a black box), as `parseq`: bicubic 32 x 128,
    normalized to [-1, 1], the logits of the last alignment, `tokenizer.decode` of the softmax."""
    from tysirai.packs.str.nodes.processing import ImageProcessor

    model = _strhub_model(src, checkpoint, "abinet")
    _old_decoder_layers(model)
    model = model.to(device)
    process = ImageProcessor(
        image_size=(32, 128), channels_size=3, resize_method="bicubic", normalize=[0.5, 0.5]
    )

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            labels, _ = model.tokenizer.decode(model(pixels).softmax(-1))
        return {"text:labels": labels}

    return predict


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class _AbinetConfig:
    """The options of FangShancheng/ABINet's `Config`; unset options read as None, as there."""

    def __init__(self, **options: Any) -> None:
        self.__dict__.update(options)

    def __getattr__(self, name: str) -> None:
        return None


def abinet_original(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """ABINet of FangShancheng/ABINet (run as a black box): `ABINetIterModel` with the options
    of `configs/train_abinet.yaml` (three iterations, 36 characters), the test transform of the
    repository (RGB, cv2 bilinear 32 x 128, [0, 1], ImageNet statistics; `bilinear_cv2` here),
    and the text of the last alignment cut at the first null, as its `CharsetMapper`. The model
    files import torch through `from fastai.vision import *` (fastai v1, which does not install
    on current Python); those names are given by a stand-in module."""
    import types

    from torch import nn
    from torch.nn import functional

    from tysirai.models.safety import load_checkpoint
    from tysirai.packs.str.nodes.processing import ImageProcessor

    vision = types.ModuleType("fastai.vision")
    names = {"torch": torch, "nn": nn, "F": functional, "Tensor": torch.Tensor}
    names |= {"tensor": torch.tensor, "ifnone": lambda a, b: b if a is None else a}
    vision.__dict__.update(names)
    vision.__all__ = list(names)  # type: ignore[attr-defined]
    fastai = types.ModuleType("fastai")
    fastai.vision = vision  # type: ignore[attr-defined]
    sys.modules["fastai"], sys.modules["fastai.vision"] = fastai, vision
    if _missing("matplotlib"):  # utils.py imports it for its plots only
        plots = types.ModuleType("matplotlib")
        plots.__path__ = []  # type: ignore[attr-defined]
        plots.colors = types.ModuleType("matplotlib.colors")  # type: ignore[attr-defined]
        plots.pyplot = types.ModuleType("matplotlib.pyplot")  # type: ignore[attr-defined]
        sys.modules.update(
            {
                "matplotlib": plots,
                "matplotlib.colors": plots.colors,
                "matplotlib.pyplot": plots.pyplot,
            }  # type: ignore[attr-defined]
        )
    sys.path.insert(0, str(src))
    iterative = importlib.import_module("modules.model_abinet_iter")
    config = _AbinetConfig(
        dataset_charset_path=str(src / "data" / "charset_36.txt"),
        dataset_max_length=25,
        model_iter_size=3,
        model_vision_attention="position",
        model_vision_backbone="transformer",
        model_vision_backbone_ln=3,
        model_vision_loss_weight=1.0,
        model_language_num_layers=4,
        model_language_loss_weight=1.0,
        model_language_detach=True,
        model_language_use_self_attn=False,
        model_alignment_loss_weight=1.0,
        export=False,
    )
    model = iterative.ABINetIterModel(config).eval()
    model.load_state_dict(load_checkpoint(checkpoint, key="model"), strict=True)
    model = model.to(device)
    charset = model.alignment.charset
    process = ImageProcessor(
        image_size=(32, 128),
        channels_size=3,
        resize_method="bilinear_cv2",
        normalize=[IMAGENET_MEAN, IMAGENET_STD],
    )

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            logits = model(_pixels(process, images, device))[0]["logits"]
        labels = [
            charset.get_text(o.argmax(dim=1), padding=False, trim=False).split(charset.null_char)[0]
            for o in logits
        ]
        return {"text:labels": labels}

    return predict


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def clip4str(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """CLIP4STR of VamosC/CLIP4STR 1.0.0 (`VL4STR`), built with the hyperparameters of the
    checkpoint and decoded as its `test.py` without the charset adapter: bicubic 224 x 224,
    normalized with the CLIP statistics, `tokenizer.decode` of the softmax of the cross-modal
    decoder. The CLIP model is built from the checkpoint (`clip.model.build_model`) instead of
    the separate OpenAI file that `clip.load` reads; the checkpoint replaces its weights."""
    from tysirai.packs.str.nodes.processing import ImageProcessor

    _training_stubs()
    sys.path.insert(0, str(src))
    clip = importlib.import_module("strhub.clip.clip")
    system = importlib.import_module("strhub.models.vl_str.system")
    data = training_checkpoint(checkpoint)
    state = data["state_dict"]
    clip_state = {k[11:]: v for k, v in state.items() if k.startswith("clip_model.")}
    clip.load = lambda name, device="cpu", **kwargs: (clip.build_model(dict(clip_state)), None)
    hparams = dict(data["hyper_parameters"])
    hparams["clip_pretrained"] = str(checkpoint)  # must exist; clip.load is replaced above
    model = system.VL4STR(**hparams)
    model.load_state_dict(state)
    model = model.eval().to(device)
    process = ImageProcessor(
        image_size=(224, 224), channels_size=3, resize_method="bicubic",
        normalize=[CLIP_MEAN, CLIP_STD],
    )  # fmt: skip

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            labels, _ = model.tokenizer.decode(model(pixels).softmax(-1))
        return {"text:labels": labels}

    return predict


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _load_source(name: str, path: Path) -> Any:
    """Import one file of the original code as module `name` (its package must exist)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _mmocr_stubs(root: Path) -> None:
    """Stand-ins for the parts of mmengine and MMOCR that the MAERec files import: the
    registries (the decorators return the class; `build` makes the GELU of the decoder
    layers), `BaseModule`, `ModuleList`, `list_from_file`, the data sample class, and the base
    classes of the decoder and the postprocessor (the dictionary of the decoder, and the
    padding index that the postprocessor skips)."""
    import types

    from torch import nn

    class Registry:
        def register_module(self, *args: Any, **kwargs: Any) -> Callable[[Any], Any]:
            return lambda cls: cls

        def build(self, cfg: dict[str, Any]) -> nn.Module:
            if cfg.get("type") not in ("mmengine.GELU", "GELU"):
                raise ValueError(f"no stand-in for {cfg!r}")
            return nn.GELU()

    class BaseModule(nn.Module):
        def __init__(self, *args: Any, init_cfg: Any = None, **kwargs: Any) -> None:
            super().__init__()

    def module(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = []  # type: ignore[attr-defined]  # a package, so submodules import
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    registry = Registry()
    module("mmengine")
    module("mmengine.model", BaseModule=BaseModule, ModuleList=nn.ModuleList)
    for name in ("mmocr", "mmocr.models", "mmocr.models.textrecog"):
        module(name)
    module("mmocr.registry", MODELS=registry, TASK_UTILS=registry)
    module("mmocr.structures", TextRecogDataSample=object)
    module(
        "mmocr.utils",
        list_from_file=lambda path, **kw: [
            line.rstrip("\n\r") for line in Path(path).read_text(encoding="utf-8").splitlines()
        ],
    )
    base = root / "mmocr" / "models"
    common = module("mmocr.models.common")
    module("mmocr.models.common.modules")
    modules = _load_source(
        "mmocr.models.common.modules.transformer_module",
        base / "common" / "modules" / "transformer_module.py",
    )
    sys.modules["mmocr.models.common.modules"].__dict__.update(vars(modules))
    layers = _load_source(
        "mmocr.models.common.layers", base / "common" / "layers" / "transformer_layers.py"
    )
    module("mmocr.models.common.dictionary")
    dictionary = _load_source(
        "mmocr.models.common.dictionary.dictionary",
        base / "common" / "dictionary" / "dictionary.py",
    )
    sys.modules["mmocr.models.common.dictionary"].Dictionary = dictionary.Dictionary  # type: ignore[attr-defined]
    common.PositionalEncoding = modules.PositionalEncoding  # type: ignore[attr-defined]
    common.TFDecoderLayer = layers.TFDecoderLayer  # type: ignore[attr-defined]

    class BaseDecoder(nn.Module):
        def __init__(self, dictionary: Any = None, max_seq_len: int = 40, **kwargs: Any) -> None:
            super().__init__()
            args = {k: v for k, v in dictionary.items() if k != "type"}
            self.dictionary = sys.modules["mmocr.models.common.dictionary"].Dictionary(**args)
            self.max_seq_len = max_seq_len

    class BaseTextRecogPostprocessor:
        def __init__(self, dictionary: Any) -> None:
            self.dictionary = dictionary
            self.ignore_indexes = [dictionary.padding_idx]  # ignore_chars=['padding']

    module("mmocr.models.textrecog.decoders")
    module("mmocr.models.textrecog.decoders.base", BaseDecoder=BaseDecoder)
    module("mmocr.models.textrecog.postprocessors")
    module(
        "mmocr.models.textrecog.postprocessors.base",
        BaseTextRecogPostprocessor=BaseTextRecogPostprocessor,
    )
    module("mmocr.models.common.backbones")


def maerec(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """MAERec-B of Mountchicken/Union14M (`mmocr-dev-1.x`): the ViT backbone, `MAERecDecoder`
    (all `max_seq_len` steps of its `forward_test`) and `AttentionPostprocessor`, with the
    settings of `configs/textrecog/maerec/maerec_b_union14m.py`, on stand-ins for mmengine
    and the MMOCR registries (`_mmocr_stubs`). The images are processed as the MMOCR test
    pipeline: BGR, resized bilinearly to 32 x 128 without antialiasing, normalized with the
    ImageNet statistics."""
    from tysirai.packs.str.nodes.processing import ImageProcessor

    root = src / "mmocr-dev-1.x"
    _mmocr_stubs(root)
    models = root / "mmocr" / "models"
    vit = _load_source("mmocr.models.common.backbones.vit", models / "common/backbones/vit.py")
    decoders = _load_source(
        "mmocr.models.textrecog.decoders.maerec_decoder",
        models / "textrecog/decoders/maerec_decoder.py",
    )
    post = _load_source(
        "mmocr.models.textrecog.postprocessors.attn_postprocessor",
        models / "textrecog/postprocessors/attn_postprocessor.py",
    )
    backbone = vit.VisionTransformer(
        img_size=(32, 128), patch_size=4, embed_dim=768, depth=12, num_heads=12,
        mlp_ratio=4.0, qkv_bias=True, pretrained=None,
    )  # fmt: skip
    dictionary = {
        "dict_file": str(root / "dicts" / "english_digits_symbols_space.txt"),
        "with_padding": True, "with_unknown": True, "same_start_end": True,
        "with_start": True, "with_end": True,
    }  # fmt: skip
    decoder = decoders.MAERecDecoder(
        n_layers=6, d_embedding=768, n_head=8, d_model=768, d_inner=3072, d_k=96, d_v=96,
        max_seq_len=48, dictionary=dictionary,
    )  # fmt: skip
    state = training_state(checkpoint)
    for part, prefix in ((backbone, "backbone."), (decoder, "decoder.")):
        part.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        part.eval().to(device)
    postprocessor = post.AttentionPostprocessor(decoder.dictionary)
    process = ImageProcessor(
        image_size=(32, 128), channels_size=3, resize_method="bilinear_cv2",
        channel_order="bgr", normalize=[IMAGENET_MEAN, IMAGENET_STD],
    )  # fmt: skip

    class Sample(dict):  # the data sample of MMOCR: valid_ratio 1 (resized, not padded)
        pass

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            samples = [Sample(valid_ratio=1.0) for _ in range(pixels.shape[0])]
            probs = decoder.forward_test(backbone(pixels), None, samples)
        labels = []
        for p in probs:
            index, _ = postprocessor.get_single_prediction(p)
            labels.append(decoder.dictionary.idx2str(index))
        return {"text:labels": labels}

    return predict
