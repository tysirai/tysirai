"""Image models of `transformers` and `timm`, as their repositories give them (#1159, #1160).

1. `cls.LibraryImages@1`: the preparation of the images, with all its settings in the graph.
2. `cls.LibraryClassifier@1`: pixels to logits, probabilities and the class.
3. `cls.LibraryEncoder@1`: pixels to features, also from a classifier without its head.
4. `cls.LibraryImageText@1`: pixels and texts to normalized embeddings, with CLIP or SigLIP (#1169).

`settings` of the networks is the `config.json` of the repository, and `source` says where the
weights come from: `{host, repository, commit, files}` with the SHA-256 of each weight file. With
`weights: source` they stay outside the graph, and the node gets the files through `hosts/` when it
first runs. With `weights: inside` they are weights of the node, as those of any other, so the model
can be saved with them and trained. No code of a repository is run.

Built on: transformers, timm, torch.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Iterable, Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.hosts.outside import PICKLE
from tysirai.nodes.heads import LinearHead
from tysirai.nodes.hub import DTYPES
from tysirai.nodes.images import _outputs

__all__ = [
    "LibraryClassifier",
    "LibraryEncoder",
    "LibraryImageText",
    "LibraryImages",
    "MissingWeightsError",
    "class_names",
    "image_processor",
    "plain_settings",
    "processor_backend",
]

LIBRARIES = ("timm", "transformers")
IMAGE_TEXT = ("clip", "siglip")
"""The model types of `cls.LibraryImageText@1`. The fixed sizes of SigLIP 2 are `siglip` too."""
_WEIGHTS = (".safetensors", ".bin")
BACKENDS = ("torchvision", "pil")
_PLACEHOLDER = re.compile(r"LABEL_\d+")


class MissingWeightsError(ValueError):
    """The files have no weights for a part of the network."""

    def __init__(self, names: list[str]) -> None:
        super().__init__(f"the files have no weights for {names[:4]} of this network")
        self.names = names


def class_names(library: str, settings: Mapping[str, Any]) -> list[str] | None:
    """The names of the classes in the order of the outputs, exactly as `config.json` has them;
    None when it has none, or only placeholders (`LABEL_0`)."""
    if library == "timm":
        names = settings.get("label_names")
        return [str(n) for n in names] if isinstance(names, list) and names else None
    labels = settings.get("id2label")
    if not isinstance(labels, Mapping) or not labels:
        return None
    by_index = {int(i): str(name) for i, name in labels.items()}
    if sorted(by_index) != list(range(len(by_index))):
        return None
    found = [by_index[i] for i in range(len(by_index))]
    return None if all(_PLACEHOLDER.fullmatch(n) for n in found) else found


def _check_library(library: str) -> str:
    if library not in LIBRARIES:
        raise ValueError(f"library must be one of {list(LIBRARIES)}, not {library!r}")
    return library


def plain_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Settings as JSON gives them back: lists for tuples, numbers for the modes of PIL."""
    found: dict[str, Any] = json.loads(json.dumps(dict(settings), default=int))
    return found


def processor_backend(processor: Any) -> str:
    """The backend of an image processor of `transformers`."""
    names = {base.__name__ for base in type(processor).__mro__}
    for name, backend in (("TorchvisionBackend", "torchvision"), ("PilBackend", "pil")):
        if name in names:
            return backend
    raise ValueError(f"{type(processor).__name__} has no backend that is known here")


@register_node("cls.LibraryImages@1")
class LibraryImages(Node):
    """Images `(B, 3, H, W)` uint8, or a list of images of different sizes, to the pixels that a
    model of `library` was trained on.

    For `transformers`, `settings` is the complete `preprocessor_config.json`, the defaults of the
    library included, and `backend` the code that applies it: `torchvision` and `pil` give slightly
    different pixels. For `timm`, `settings` are the arguments of its `create_transform`, which
    works on PIL images. An installed version that reads the settings in another way is refused."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "S", "T")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self, library: str, settings: dict[str, Any], backend: str = "torchvision"
    ) -> None:
        super().__init__()
        self.library = _check_library(library)
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {list(BACKENDS)}, not {backend!r}")
        if library == "timm" and backend != "pil":
            raise ValueError("backend: the transforms of timm work on PIL images, so it is 'pil'")
        self.settings, self.backend = dict(settings), backend
        self._made: Any = None

    def _prepare(self) -> Any:
        if self._made is None:
            timm = self.library == "timm"
            self._made = self._timm() if timm else self._transformers()
        return self._made

    def _timm(self) -> Any:
        from timm.data import create_transform

        apply = create_transform(**self.settings)
        return lambda images: torch.stack([apply(image) for image in map(_picture, images)])

    def _transformers(self) -> Any:
        processor = image_processor(self.settings, self.backend)
        now = plain_settings(processor.to_dict())
        wanted = plain_settings(self.settings)
        if other := sorted(k for k in now.keys() | wanted.keys() if now.get(k) != wanted.get(k)):
            k = other[0]
            raise ValueError(
                f"the installed transformers reads the image settings in another way: {k} is "
                f"{now.get(k)!r}, not {wanted.get(k)!r}"
            )

        def apply(images: list[torch.Tensor]) -> torch.Tensor:
            given: Any = images if self.backend == "torchvision" else [i.numpy() for i in images]
            found = processor(images=given, return_tensors="pt", input_data_format="channels_first")
            if extra := sorted(set(found) - {"pixel_values"}):
                raise ValueError(f"this image processor also gives {extra}, which no node reads")
            pixels: torch.Tensor = found["pixel_values"]
            return pixels

        return apply

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]  # a tensor, or a list of images of different sizes
        device = images.device if isinstance(images, torch.Tensor) else images[0].device
        # on the CPU, so a GPU gives the same pixels
        pixels = self._prepare()([image.detach().cpu() for image in images])
        return {"pixels": pixels.to(device)}


def _picture(image: torch.Tensor) -> Any:
    from PIL import Image

    return Image.fromarray(image.permute(1, 2, 0).numpy())


def image_processor(
    settings: Mapping[str, Any], backend: str, model_type: str | None = None
) -> Any:
    """The image processor of `transformers` with these settings, without code of a repository.
    Older files do not name their class: then `model_type` of the `config.json` gives it."""
    from transformers import AutoImageProcessor

    with tempfile.TemporaryDirectory() as folder:  # the public way in: a folder with the file
        text = json.dumps(plain_settings({k: v for k, v in settings.items() if k != "auto_map"}))
        (Path(folder) / "preprocessor_config.json").write_text(text, encoding="utf-8")
        if model_type is not None:
            text = json.dumps({"model_type": model_type})
            (Path(folder) / "config.json").write_text(text, encoding="utf-8")
        return AutoImageProcessor.from_pretrained(
            folder, backend=backend, local_files_only=True, trust_remote_code=False
        )


def installed(library: str) -> str:
    """The name and the version of the installed library."""
    return f"{library} {version(library)}"


def check_settings(library: str, settings: Mapping[str, Any]) -> None:
    """Refuse the settings of a network that the nodes cannot make."""
    if settings.get("quantization_config"):
        raise ValueError("a quantized image model is not supported")
    if library != "timm":
        return
    from inspect import signature

    import timm

    name, args = settings.get("architecture"), dict(settings.get("model_args") or {})
    if not isinstance(name, str) or ":" in name or "/" in name or not timm.is_model(name):
        raise ValueError(f"the installed timm has no architecture {name!r}")
    # these load files or weights; the others are arguments of the network
    if refused := sorted(set(args) & set(signature(timm.create_model).parameters)):
        raise ValueError(f"model_args: {refused} are not arguments of a network")


class _Library(Node):
    """A network of `transformers` or `timm` from the settings of its repository."""

    kind: ClassVar[str] = "external"
    fetches: ClassVar[bool] = True  # its files, when `weights` is `source`
    anchor: torch.Tensor
    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}

    def __init__(
        self,
        library: str,
        settings: dict[str, Any],
        source: dict[str, Any],
        weights: str = "source",
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.library = _check_library(library)
        if weights not in ("source", "inside"):
            raise ValueError(f"weights must be 'source' or 'inside', not {weights!r}")
        if weights == "source" and not {"repository", "commit", "files"} <= set(source):
            raise ValueError("source needs repository, commit and files when the weights are there")
        if weights == "source" and source.get("host") != "huggingface":
            raise ValueError(f"source.host must be 'huggingface', not {source.get('host')!r}")
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {list(DTYPES)}, not {dtype!r}")
        check_settings(library, settings)
        self.settings, self.source, self.weights = dict(settings), dict(source), weights
        self.dtype = dtype
        self.register_buffer("anchor", torch.empty(0), persistent=False)  # follows .to(device)
        self._loaded: torch.nn.Module | None = None  # kept out of the modules: not saved
        self.net: torch.nn.Module | None = None
        if weights == "inside":
            self.net = self._network().float()

    def _network(self) -> torch.nn.Module:
        """The network from its settings, with new weights."""
        if self.library == "timm":
            return self._timm()
        net: torch.nn.Module = self._auto().from_config(_config(self.settings), **self._options())
        return net

    def _timm(self, num_classes: int | None = None) -> torch.nn.Module:
        import timm

        args = dict(self.settings.get("model_args") or {})
        classes = self.settings.get("num_classes") if num_classes is None else num_classes
        net: torch.nn.Module = timm.create_model(
            self.settings["architecture"],
            pretrained=False,
            pretrained_cfg=dict(self.settings.get("pretrained_cfg") or {}),
            **{**args, "num_classes": classes},
        )
        return net

    def _auto(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def _options(self) -> dict[str, Any]:
        """Arguments of the class of `transformers` beside its settings."""
        return {}

    def read(self, folder: Path) -> torch.nn.Module:
        """The network with the weights of `folder`, all of them: a weight that the files do not
        have is an error, where the library would draw it at random."""
        if self.library == "timm":
            net = self._network()
            given = self._kept(_tensors(folder, self.source["files"]))
            missing, other = net.load_state_dict(given, strict=False)
            if missing:
                raise MissingWeightsError(sorted(missing))
            if other:
                raise ValueError(f"the files have weights that this network has not: {other[:4]}")
            return net.float().eval()
        kind = self._auto()
        where: dict[str, Any] = {"pretrained_model_name_or_path": str(folder)}
        if PICKLE in self.source["files"]:  # the library gets the tensors, never the file
            with torch.device("meta"):  # its class, from the settings: no memory for weights
                kind = type(self._network())
            where = {
                "pretrained_model_name_or_path": None,
                "state_dict": _tensors(folder, self.source["files"]),
            }
        net, about = kind.from_pretrained(
            **where,
            config=_config(self.settings),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            use_kernels=False,  # layers from other repositories of the Hub (#1230)
            output_loading_info=True,
            **self._options(),
        )
        if lost := sorted([*about["missing_keys"], *(str(k[0]) for k in about["mismatched_keys"])]):
            raise MissingWeightsError(lost)
        found: torch.nn.Module = net.float().eval()
        return found

    def take(self, folder: Path) -> None:
        """Read the weights from `folder`, which is known to hold the files of `source`."""
        with torch.inference_mode(False):  # normal tensors, even when called for inference
            net = self.read(folder)
        if self.net is not None:
            self.net.load_state_dict(net.state_dict())
        else:
            object.__setattr__(self, "_loaded", net)

    def _kept(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The tensors of a timm file that this network reads."""
        return tensors

    def load(self) -> torch.nn.Module:
        """The network, built once, on the device of the node."""
        if self.net is not None:
            return self.net
        if self._loaded is None:
            from tysirai.hosts.outside import fetch_source

            self.take(fetch_source(self.source))
        loaded = self._loaded
        assert loaded is not None
        if next(loaded.parameters()).device != self.anchor.device:
            loaded.to(self.anchor.device)
        return loaded

    def with_weights(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        source = {**self.source, "saved_with": installed(self.library)}
        if self.net is not None:
            return {"source": source}, self.state_dict()
        state = {f"net.{k}": v for k, v in self.load().state_dict().items()}
        return {"weights": "inside", "source": source}, state

    @property
    def version_hint(self) -> str | None:
        """For an error of weights that do not fit: a library can rename them."""
        wrote, here = self.source.get("saved_with"), installed(self.library)
        return None if wrote in (None, here) else f"saved with {wrote}, and {here} is installed"

    def external_size(self) -> dict[str, int]:
        if self.net is not None:  # counted as every other weight
            return {"parameters": 0, "weights_bytes": 0}
        net = self.load()
        return {
            "parameters": sum(p.numel() for p in net.parameters()),
            "weights_bytes": sum(t.numel() * t.element_size() for t in net.state_dict().values()),
        }

    def autocast(self) -> Any:
        dtype = getattr(torch, self.dtype)
        return torch.autocast(
            self.anchor.device.type, dtype=dtype, enabled=dtype is not torch.float32
        )


def _config(settings: Mapping[str, Any]) -> Any:
    """The settings as a configuration of `transformers`; the code that `auto_map` names is not
    read."""
    from transformers import AutoConfig

    kept = {k: v for k, v in settings.items() if k != "auto_map"}
    return AutoConfig.for_model(**kept)


def _tensors(folder: Path, files: Iterable[str]) -> dict[str, torch.Tensor]:
    """The tensors of the weight `files` of a folder."""
    from tysirai.models.safety import load_checkpoint  # a pickle file is scanned, and never run

    found: dict[str, torch.Tensor] = {}
    for name in files:
        if name.endswith(_WEIGHTS):  # the others are the files of a tokenizer
            found.update(load_checkpoint(folder / name))
    return found


@register_node("cls.LibraryClassifier@1")
class LibraryClassifier(_Library):
    """An image classifier of `transformers` or `timm`. `class_names` are its classes as its
    settings name them, or None; `source` says where it comes from. With `dtype` `float16` or
    `bfloat16` it runs under autocast; the weights and the outputs are float32."""

    outputs: ClassVar[dict[str, Port]] = LinearHead.outputs

    @classmethod
    def resolve_sizes(cls, args: Mapping[str, Any]) -> dict[str, int]:
        settings = args.get("settings") or {}
        labels = settings.get("id2label")
        count = settings.get("num_classes") if args.get("library") == "timm" else len(labels or ())
        return {"C": count} if isinstance(count, int) and count > 0 else {}

    @property
    def class_names(self) -> list[str] | None:
        return class_names(self.library, self.settings)

    def _auto(self) -> Any:
        from transformers import AutoModelForImageClassification

        return AutoModelForImageClassification

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net = self.load()
        with self.autocast():
            pixels = inputs["pixels"].to(self.anchor.device)
            logits = net(pixels) if self.library == "timm" else net(pixel_values=pixels).logits
        return _outputs(logits.float(), self.wanted)


@register_node("cls.LibraryEncoder@1")
class LibraryEncoder(_Library):
    """The features of an image model of `transformers` or `timm`, also of a classifier, whose
    head is left out.

    `pool` says what `features` is: `pooler`, the pooled output of the library, or `token`, the
    class token of the last layer, for a model of `transformers` whose files have no weights for
    its pooler. `tokens` are the vectors of the last layer, for a model that has them."""

    outputs: ClassVar[dict[str, Port]] = {
        "features": Tensor("B", "F", semantic="features"),
        "tokens": Tensor("B", "N", "F", optional=True),
    }

    def __init__(
        self,
        library: str,
        settings: dict[str, Any],
        source: dict[str, Any],
        weights: str = "source",
        dtype: str = "float32",
        pool: str = "pooler",
    ) -> None:
        if pool not in ("pooler", "token"):
            raise ValueError(f"pool must be 'pooler' or 'token', not {pool!r}")
        if library == "timm" and pool != "pooler":
            raise ValueError("pool: timm gives the pooled output, so it is 'pooler'")
        self.pool = pool
        super().__init__(library, settings, source, weights, dtype)

    def _auto(self) -> Any:
        from transformers import AutoModel

        return AutoModel

    def has_pool(self) -> bool:
        """Whether the network gives the output that `pool` names."""
        if self.library == "timm":
            return True
        net: Any = self.load()
        if self.pool == "token":
            return any(name.endswith("cls_token") for name in net.state_dict())
        size = net.config.image_size if hasattr(net.config, "image_size") else 224
        height, width = size if isinstance(size, (list, tuple)) else (size, size)
        with torch.inference_mode():
            found = net(pixel_values=torch.zeros(1, 3, height, width, device=self.anchor.device))
        return getattr(found, "pooler_output", None) is not None

    def _options(self) -> dict[str, Any]:
        return {"add_pooling_layer": False} if self.pool == "token" else {}

    def _timm(self, num_classes: int | None = None) -> torch.nn.Module:
        return super()._timm(0)

    def _kept(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        head = (self.settings.get("pretrained_cfg") or {}).get("classifier") or ()
        names = (head,) if isinstance(head, str) else tuple(head)
        return {k: v for k, v in tensors.items() if not k.startswith(tuple(f"{n}." for n in names))}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net: Any = self.load()
        with self.autocast():
            pixels = inputs["pixels"].to(self.anchor.device)
            if self.library == "timm":
                last = net.forward_features(pixels)
                features = net.forward_head(last, pre_logits=True)
            else:
                found = net(pixel_values=pixels)
                last = found.last_hidden_state
                features = last[:, 0] if self.pool == "token" else found.pooler_output
        out: dict[str, Any] = {"features": features.float().flatten(1)}
        if "tokens" in self.wanted and last.ndim == 3:
            out["tokens"] = last.float()
        return out


@register_node("cls.LibraryImageText@1")
class LibraryImageText(_Library):
    """The embeddings of images and of texts in the common space of a CLIP or SigLIP model of
    `transformers`, each of length 1, so their product is the cosine. Either input may be left out,
    and the number of texts need not be that of the images.

    `source.files` also has the files of the tokenizer. The texts are prepared as in the training of
    the model: SigLIP reads every text padded to its full length, and in lower case when its
    tokenizer settings say so; without this it gives other embeddings and no error. A text that is
    longer than the model reads is an error."""

    inputs: ClassVar[dict[str, Port]] = {
        "pixels": Tensor("B", 3, "H", "W", optional=True),
        "texts": Text("B", optional=True),
    }
    outputs: ClassVar[dict[str, Port]] = {
        "images": Tensor("B", "D", semantic="features", optional=True),
        "texts": Tensor("B", "D", semantic="features", optional=True),
    }

    def __init__(
        self,
        library: str,
        settings: dict[str, Any],
        source: dict[str, Any],
        weights: str = "source",
        dtype: str = "float32",
    ) -> None:
        kind = settings.get("model_type")
        if library != "transformers" or kind not in IMAGE_TEXT:
            raise ValueError(f"a model of transformers of a type in {list(IMAGE_TEXT)}, not {kind}")
        super().__init__(library, settings, source, weights, dtype)
        self._files: dict[str, bytes] = {}  # of the tokenizer
        self._tokenizer: Any = None

    def _auto(self) -> Any:
        from transformers import AutoModel

        return AutoModel

    def take(self, folder: Path) -> None:
        super().take(folder)
        self._read_files(folder)

    def _read_files(self, folder: Path) -> None:
        names = [name for name in self.source["files"] if not name.endswith(_WEIGHTS)]
        self._files = {name: (folder / name).read_bytes() for name in names}
        self._tokenizer = None

    @property
    def _place(self) -> str:
        """The folder of the tokenizer in a saved model. Two nodes never share one with other
        contents, since its name comes from the contents."""
        named = {k: v for k, v in self.source["files"].items() if not k.endswith(_WEIGHTS)}
        text = json.dumps(named, sort_keys=True) + json.dumps(self.source.get("repository"))
        return f"tokenizer-{hashlib.sha256(text.encode()).hexdigest()[:12]}"

    def save_files(self, folder: Path) -> list[str]:
        return self.save_all_files(folder) if self.weights == "inside" else []

    def save_all_files(self, folder: Path) -> list[str]:
        self.load()
        (folder / self._place).mkdir(parents=True, exist_ok=True)
        for name, data in self._files.items():
            (folder / self._place / name).write_bytes(data)
        return [f"{self._place}/{name}" for name in self._files]

    def load_files(self, folder: Path) -> None:
        if self.weights == "inside":
            self._read_files(folder / self._place)

    def tokens(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """What the text encoder reads for `texts`."""
        if isinstance(texts, str) or not texts:
            raise ValueError("texts must be a list with one text or more")
        net: Any = self.load()
        if self._tokenizer is None:
            self._tokenizer = _read_tokenizer(self._files)
        limit = net.config.text_config.max_position_embeddings
        full = {"padding": "max_length", "max_length": limit}
        padding = full if self.settings["model_type"] == "siglip" else {"padding": True}
        about = json.loads(self._files.get("tokenizer_config.json", b"{}"))
        if about.get("do_lower_case"):  # the class that SigLIP 2 names ignores it
            texts = [text.lower() for text in texts]
        made = self._tokenizer(list(texts), truncation=False, **padding)
        if (longest := max(map(len, made["input_ids"]))) > limit:
            text = max(texts, key=lambda t: len(self._tokenizer(t)["input_ids"]))
            raise ValueError(f"a text has {longest} tokens, the model reads {limit}: {text!r}")
        return {k: torch.tensor(v, device=self.anchor.device) for k, v in made.items()}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net: Any = self.load()
        found: dict[str, Any] = {}
        with self.autocast():
            if "pixels" in inputs:
                pixels = inputs["pixels"].to(self.anchor.device)
                found["images"] = net.get_image_features(pixel_values=pixels).pooler_output
            if "texts" in inputs:
                found["texts"] = net.get_text_features(**self.tokens(inputs["texts"])).pooler_output
        return {k: v.float() / v.float().norm(p=2, dim=-1, keepdim=True) for k, v in found.items()}


def _read_tokenizer(files: Mapping[str, bytes]) -> Any:
    """The tokenizer of `transformers` from its files, without code of a repository."""
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as folder:
        for name, data in files.items():
            (Path(folder) / name).write_bytes(data)
        return AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
