"""Reference outputs of the DTR STR modules, for the tests of the `str.*` nodes.

The DTR (DeepTextRecognition) source is not distributed with TysirAI. Set `DTR_SRC` to the
`DeepTextRecognition` package folder (or to the folder that contains it) and run this script
in an environment that has DTR's dependencies (transformers, torchvision, ...) and TysirAI:

    DTR_SRC=... python scripts/str_reference.py            # writes tests/fixtures/str/
    DTR_SRC=... python scripts/str_reference.py --full     # compares at full size, prints

The default mode builds each DTR module with small arguments, fills its weights with a fixed
pattern (`pattern_state`, also in tests/unit/test_str_nodes.py), runs it in eval mode on
fixed random inputs, and writes one `.safetensors` file per case: the inputs (`input.<port>`),
the weights when they are small (`state.<key>`), and the outputs (`output.<port>`); the node
type, the arguments and the text outputs are JSON in the metadata.

`--full` builds every module of the 7 CLOVA-family DTR configurations (tests/fixtures/dtr/)
with its real arguments, runs DTR's modules one after the other on random images, runs our
node on the same input, and prints the largest absolute difference per module.

Built on: torch, safetensors.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "str"
CONFIGS = ROOT / "tests" / "fixtures" / "dtr"
CLOVA = [
    "CRNN-STR",
    "ResNet-CTC-STR",
    "VGG-CTC-STR",
    "VGG-BiLSTM-CTC-STR",
    "TPS-ResNet-BiLSTM-CTC-STR",
    "TPS-ResNet-BiLSTM-Attn-STR",
    "TPS-ResNet-BiLSTM-Attn-CS-STR",
]
MAX_STORED = 100_000
"""Weights of a case are written to the fixture only up to this number of values."""

DTR_CLASSES = {
    "ImageProcessor": "processors.base_processor",
    "PermuteModule": "modules",
    "SqueezeModule": "modules",
    "AdaptiveAvgPoolModule": "modules",
    "CustomCNNv1": "models.custom.cnn_v1",
    "VGGModel": "models.vgg",
    "ResNetModel": "models.resnet",
    "TPSModel": "models.transformation.tps",
    "BiLSTMModel": "models.bilstm",
    "TextRecognitionAttentionModel": "models.attn",
    "CTCTokenizer": "tokenizers.ctc",
    "AttentionTokenizer": "tokenizers.attn",
}
COMPUTED = ("GridGenerator.",)
"""Buffers computed by the module itself: never filled with the pattern."""


def pattern_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Deterministic weights for every floating-point entry of `state` (integer arithmetic,
    then one division: identical on every platform). Keys are taken in sorted order."""
    out = {}
    for i, key in enumerate(sorted(state)):
        t = state[key]
        if not t.is_floating_point():
            out[key] = t.clone()
            continue
        k = ((torch.arange(t.numel(), dtype=torch.int64) * 7919 + 31 * i) % 1009).double()
        if key.endswith("running_var"):
            v = 0.5 + k / 1009
        else:
            v = (k - 504) / 504
            v = v / math.sqrt(t[0].numel()) if t.dim() >= 2 else v * 0.5
        out[key] = v.reshape(t.shape).to(t.dtype)
    return out


def import_dtr() -> Callable[[str], type]:
    src = os.environ.get("DTR_SRC")
    if not src:
        sys.exit("set DTR_SRC to the DeepTextRecognition package folder")
    path = Path(src)
    sys.path.insert(0, str(path.parent if (path / "__init__.py").is_file() else path))

    def get(name: str) -> type:
        module = importlib.import_module(f"DeepTextRecognition.{DTR_CLASSES[name]}")
        return getattr(module, name)

    return get


def build_ours(name: str, args: dict[str, Any]) -> torch.nn.Module:
    from tysirai.core.registry import REGISTRY

    return REGISTRY.resolve(f"str.{name}@1").build(args).eval()


def fill(dtr: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Fill the DTR module with the pattern (computed buffers kept); return its state."""
    state = dtr.state_dict()
    filled = pattern_state({k: v for k, v in state.items() if not k.startswith(COMPUTED)})
    dtr.load_state_dict({**state, **filled})
    return dtr.state_dict()


def run_dtr(name: str, dtr: Any, inputs: dict[str, torch.Tensor]) -> Any:
    (x,) = inputs.values()
    with torch.no_grad():
        if name == "ImageProcessor":  # DTR processes only the first image of a 4D tensor
            return dtr(list(x))
        return dtr(x)


CASES: list[tuple[str, str, dict[str, Any], dict[str, Any], Callable[[], dict[str, Any]]]] = [
    # case, DTR class, DTR-only arguments, arguments, inputs
    (
        "image_processor_gray",
        "ImageProcessor",
        {"padding": "none"},
        {"image_size": [8, 12], "channels_size": 1, "normalize": [0.5, 0.5]},
        lambda: {"images": torch.randint(0, 256, (2, 3, 10, 15)).float()},
    ),
    (
        "image_processor_rgb",
        "ImageProcessor",
        {"padding": "left"},
        {"image_size": [9, 7], "channels_size": 3, "resize_method": "bicubic"},
        lambda: {"images": torch.rand(2, 3, 11, 13)},
    ),
    (
        "permute",
        "PermuteModule",
        {},
        {"dims": [0, 3, 1, 2]},
        lambda: {"x": torch.randn(2, 3, 4, 5)},
    ),
    ("squeeze", "SqueezeModule", {}, {"dim": 3}, lambda: {"x": torch.randn(2, 3, 4, 1)}),
    (
        "adaptive_avg_pool",
        "AdaptiveAvgPoolModule",
        {},
        {"output_size": [None, 1]},
        lambda: {"x": torch.randn(2, 3, 4, 5)},
    ),
    (
        "custom_cnn_v1",
        "CustomCNNv1",
        {},
        {"nc": 1, "nh": 8, "leakyRelu": False},
        lambda: {"images": torch.randn(1, 1, 32, 16)},
    ),
    (
        "vgg",
        "VGGModel",
        {},
        {"variant": "DTRB", "input_channel": 1, "output_channel": 16},
        lambda: {"images": torch.randn(2, 1, 32, 20)},
    ),
    (
        "resnet",
        "ResNetModel",
        {},
        {"variant": "DTRB", "input_channel": 1, "output_channel": 16},
        lambda: {"images": torch.randn(2, 1, 32, 20)},
    ),
    (
        "tps",
        "TPSModel",
        {},
        {"F": 6, "I_size": [16, 24], "I_r_size": [8, 12], "I_channel_num": 1},
        lambda: {"images": torch.randn(2, 1, 16, 24)},
    ),
    (
        "bilstm",
        "BiLSTMModel",
        {},
        {"input_size": 6, "hidden_sizes": [5, 4], "output_size": 3},
        lambda: {"features": torch.randn(2, 7, 6)},
    ),
    (
        "bilstm_sequence_first",
        "BiLSTMModel",
        {},
        {"input_size": 6, "hidden_sizes": [5], "output_size": 3, "use_sequence_first": True},
        lambda: {"features": torch.randn(7, 2, 6)},
    ),
    (
        "attention",
        "TextRecognitionAttentionModel",
        {},
        {"input_size": 6, "hidden_size": 5, "num_classes": 7},
        lambda: {"features": torch.randn(2, 9, 6)},
    ),
    (
        "ctc_tokenizer",
        "CTCTokenizer",
        {},
        {"characters": ["a", "b", "c", "d"], "max_length": 25},
        lambda: {"logits": torch.randn(3, 12, 5)},
    ),
    (
        "attention_tokenizer",
        "AttentionTokenizer",
        {},
        {"characters": "abcd", "max_length": 25},
        lambda: {"logits": torch.randn(3, 30, 6)},
    ),
    (
        "attention_tokenizer_short",
        "AttentionTokenizer",
        {},
        {"characters": "abcd", "max_length": 4},
        lambda: {"logits": torch.randn(3, 30, 6)},
    ),
]


def write_fixtures(get: Callable[[str], type]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for case, cls, dtr_only, args, make_inputs in CASES:
        torch.manual_seed(0)
        dtr = get(cls).from_dict({**args, **dtr_only}).eval()
        state = fill(dtr)
        inputs = make_inputs()
        result = run_dtr(cls, dtr, inputs)
        ours = build_ours(cls, args)
        port = next(iter(ours.outputs))
        tensors = {f"input.{k}": v.contiguous().clone() for k, v in inputs.items()}
        stored = sum(v.numel() for v in state.values())
        for key, value in state.items():
            if stored <= MAX_STORED or key.startswith(COMPUTED):
                tensors[f"state.{key}"] = value.contiguous().clone()
        meta = {"type": f"str.{cls}@1", "args": json.dumps(args)}
        if isinstance(result, torch.Tensor):
            tensors[f"output.{port}"] = result.contiguous().clone()
        else:
            meta["text"] = json.dumps({port: result})
        save_file(tensors, str(OUT / f"{case}.safetensors"), metadata=meta)
        print(f"{case}: {sum(v.numel() for v in tensors.values())} values")


def compare_full(get: Callable[[str], type]) -> None:
    from tysirai.core.compat.dtr import from_dtr

    for model in CLOVA:
        config = json.loads((CONFIGS / f"{model}.json").read_text(encoding="utf-8"))
        doc = from_dtr(config).document
        torch.manual_seed(0)
        values: dict[str, Any] = {"images": torch.randint(0, 256, (2, 3, 40, 130)).float()}
        for name in config["order"]:
            module, route = config["modules"][name], config["routing"][name]
            x = values[route["inputs"][0]]
            cls = module["type"].rsplit(".", 1)[1]
            dtr_args = module["config"]["args"]
            if module["type"].startswith("torch.nn."):
                torch.manual_seed(1)
                layer = getattr(torch.nn, cls)(**dtr_args).eval()
                with torch.no_grad():
                    values[route["outputs"][0]] = layer(x)
                continue
            dtr = get(cls).from_dict(dict(dtr_args)).eval()
            ours = build_ours(cls, doc.nodes[name].args)
            note = ""
            if list(dtr.state_dict()) or list(ours.state_dict()):
                computed = {k: v for k, v in ours.state_dict().items() if k.startswith(COMPUTED)}
                state = fill(dtr)
                if computed:
                    gap = max((computed[k] - state[k]).abs().max().item() for k in computed)
                    note = f" (computed buffers differ by {gap:.3g})"
                ours.load_state_dict(state)
            expected = run_dtr(cls, dtr, {"x": x})
            with torch.no_grad():
                got = next(iter(ours(**{next(iter(ours.inputs)): x}).values()))
            values[route["outputs"][0]] = expected
            if isinstance(expected, torch.Tensor):
                diff = (got - expected).abs().max().item() if got.shape == expected.shape else None
                print(f"{model:32} {name:20} {cls:30} max |diff| = {diff}{note}")
            else:
                print(f"{model:32} {name:20} {cls:30} same text = {got == expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="compare the 7 models at full size")
    get = import_dtr()
    if parser.parse_args().full:
        compare_full(get)
    else:
        write_fixtures(get)


if __name__ == "__main__":
    main()
