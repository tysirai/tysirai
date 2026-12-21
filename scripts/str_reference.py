"""Reference outputs of the DTR STR modules, for the tests of the `str.*` nodes.

The DTR (DeepTextRecognition) source is not distributed with TysirAI. Set `DTR_SRC` to the
`DeepTextRecognition` package folder (or to the folder that contains it) and run this script
in an environment that has DTR's dependencies (transformers, timm, torchvision, ...) and
TysirAI:

    DTR_SRC=... python scripts/str_reference.py            # writes tests/fixtures/str/
    DTR_SRC=... python scripts/str_reference.py --full     # compares at full size, prints

The default mode builds each DTR module with small arguments, fills its weights with a fixed
pattern (`pattern_state`, also in tests/unit/test_str_nodes.py), runs it in eval mode on
fixed random inputs, and writes one `.safetensors` file per case: the inputs (`input.<port>`,
or `input.<port>.<i>` for a list), the weights when they are small (`state.<key>`), and the
outputs (`output.<port>`, or `output.<port>.<i>`); the node type, the arguments, the text
outputs and the outputs that are `None` are JSON in the metadata.

`--full` builds every module of the 12 DTR configurations (tests/fixtures/dtr/) with its real
arguments, runs DTR's modules one after the other on random images, runs our node on the same
inputs, and prints the largest absolute difference per module.

DTR is run as it computes, with four exceptions where the node is documented to differ
(docs/packs/str/index.md): MORN is run in MORAN's test mode (DTR ran its training mode, which is
random); the SRN decoder is run on one image at a time (DTR mixed the images of a batch); the
confidences of DAN are stacked into one tensor; the scores of ASRN keep the batch axis,
`(B, steps, K)` (DTR packed them, `(B * steps, K)`, and its tokenizer takes them packed).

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
    "ASTERTPSModel": "models.transformation.aster_tps",
    "ASTERSequenceModelingWrapper": "models.attn",
    "ASTERTokenizer": "tokenizers.aster",
    "ResNet45Model": "models.resnet",
    "CAMModel": "models.attention",
    "DTDModel": "models.attention",
    "DANTokenizer": "tokenizers.dan",
    "CustomMORNModel": "models.custom",
    "CustomASRNModel": "models.custom",
    "AttentionTokenizerModel": "models.custom",
    "MAEEncoderModel": "models.lmim",
    "TransformerEncoderv1": "models.custom",
    "SRNDecoder": "models.custom",
    "SRNTokenizer": "tokenizers.srn",
}
COMPUTED = (
    "GridGenerator.",
    "pos_embed",
    "position_enc.",
    "GSRM.transformer_units.position_enc.",
    "morn.h_list",
    "morn.w_list",
)
"""Fixed buffers and embeddings computed by the module itself: never filled with the pattern;
the tests compare ours with DTR's."""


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


def build_dtr(get: Callable[[str], type], name: str, args: dict[str, Any]) -> Any:
    """A DTR module, built as DTR's pipeline builds it."""
    cls: Any = get(name)
    if name == "ASTERSequenceModelingWrapper":
        nested = args["model"]
        inner = get("TextRecognitionAttentionModel")
        return cls(model=inner.from_dict(dict(nested["config"]["args"]))).eval()
    if hasattr(cls, "from_dict"):
        return cls.from_dict(dict(args)).eval()
    return cls(**args).eval()


def build_ours(name: str, args: dict[str, Any]) -> torch.nn.Module:
    from tysirai.core.registry import REGISTRY

    return REGISTRY.resolve(f"str.{name}@1").build(args).eval()


def fill(dtr: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Fill the DTR module with the pattern (computed buffers kept); return its state."""
    state = dtr.state_dict()
    filled = pattern_state({k: v for k, v in state.items() if not k.startswith(COMPUTED)})
    dtr.load_state_dict({**state, **filled})
    return dtr.state_dict()


def run_dtr(name: str, dtr: Any, inputs: list[Any], args: dict[str, Any]) -> Any:
    """DTR's output, with the documented exceptions (see the module docstring)."""
    with torch.no_grad():
        if name == "ImageProcessor":  # DTR processes only the first image of a 4D tensor
            return dtr(list(inputs[0]))
        if name == "CustomMORNModel":  # MORAN's test mode, not DTR's random training mode
            return dtr.morn(inputs[0], test=True, enhance=args.get("enhance", 0))
        if name == "SRNDecoder":  # one image at a time
            single = [dtr(x.unsqueeze(0)) for x in inputs[0]]
            return (
                torch.cat([s[0] for s in single]),
                torch.stack([s[1] for s in single]),
                torch.cat([s[2] for s in single]),
            )
        if name == "AttentionTokenizerModel":  # DTR takes the scores packed
            return dtr(inputs[0].reshape(-1, inputs[0].size(-1)))
        if name == "CustomASRNModel":  # keep the batch axis
            scores = dtr(*inputs)
            return scores.reshape(inputs[0].size(0), -1, scores.size(-1))
        return dtr(*inputs)


def as_outputs(result: Any, ports: list[str]) -> dict[str, Any]:
    """DTR's result as our output ports."""
    if len(ports) == 1:
        return {ports[0]: result}
    out = {}
    for port, value in zip(ports, result, strict=True):
        if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            value = torch.stack(value)  # DAN's confidences
        out[port] = value
    return out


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
    # Part 2: ASTER, DAN, MORAN, LMIM, SRN.
    (
        "aster_tps",
        "ASTERTPSModel",
        {},
        {"F": 6, "I_size": [16, 24], "I_r_size": [8, 12], "I_channel_num": 1},
        lambda: {"images": torch.randn(2, 1, 16, 24)},
    ),
    (
        "resnet_aster",
        "ResNetModel",
        {},
        {"variant": "ASTER", "input_channel": 3, "n_group": 1, "with_lstm": True},
        lambda: {"images": torch.randn(1, 3, 32, 16)},
    ),
    (
        "aster_decoder",
        "ASTERSequenceModelingWrapper",
        {},
        {
            "model": {
                "type": "DeepTextRecognition.TextRecognitionAttentionModel",
                "config": {
                    "args": {
                        "attention_dim": 4,
                        "hidden_size": 5,
                        "input_size": 6,
                        "max_length": 25,
                        "num_classes": 7,
                        "variant": "ASTER",
                    }
                },
            }
        },
        lambda: {"features": torch.randn(2, 9, 6)},
    ),
    (
        "aster_tokenizer",
        "ASTERTokenizer",
        {},
        {"characters": ["a", "b", "c", "EOS", "PADDING", "UNKNOWN"], "max_length": 25},
        lambda: {"probabilities": torch.randn(3, 12, 7).softmax(-1)},
    ),
    (
        "resnet45",
        "ResNet45Model",
        {},
        {
            "strides": [[1, 1], [2, 2], [1, 1], [2, 2], [1, 1], [1, 1]],
            "compress_layer": False,
            "return_multiscale": True,
        },
        lambda: {"images": torch.randn(2, 1, 16, 24)},
    ),
    (
        "resnet45_compress",
        "ResNet45Model",
        {},
        {
            "strides": [1, 2, 1, [2, 1], 1, 1],
            "compress_layer": True,
            "return_multiscale": False,
        },
        lambda: {"images": torch.randn(1, 1, 12, 8)},
    ),
    (
        "cam",
        "CAMModel",
        {},
        {"scales": [[4, 8, 16], [8, 4, 8], [16, 4, 8]], "maxT": 5, "depth": 4, "num_channels": 6},
        lambda: {
            "features": [
                torch.randn(2, 4, 8, 16),
                torch.randn(2, 8, 4, 8),
                torch.randn(2, 16, 4, 8),
            ]
        },
    ),
    (
        "dtd",
        "DTDModel",
        {},
        {"nclass": 6, "nchannel": 8, "dropout": 0.3},
        lambda: {
            "features": [torch.randn(3, 4, 4, 8), torch.randn(3, 8, 4, 8)],
            "attention": torch.rand(3, 7, 4, 8),
        },
    ),
    (
        "dan_tokenizer",
        "DANTokenizer",
        {},
        {"characters": ["a", "b", "c", "d"], "case_sensitive": False},
        lambda: {"predictions": torch.randn(9, 7), "lengths": torch.tensor([3.0, 1.0, 5.0])},
    ),
    (
        "morn",
        "CustomMORNModel",
        {},
        {"nc": 1, "targetH": 16, "targetW": 24, "enhance": 1},
        lambda: {"images": torch.randn(2, 1, 20, 30)},
    ),
    (
        "morn_enhance0",
        "CustomMORNModel",
        {},
        {"nc": 1, "targetH": 16, "targetW": 24, "enhance": 0},
        lambda: {"images": torch.randn(2, 1, 20, 30)},
    ),
    (
        "asrn",
        "CustomASRNModel",
        {},
        {"imgH": 32, "nc": 1, "nclass": 5, "nh": 6, "BidirDecoder": True},
        lambda: {"images": torch.randn(2, 1, 32, 16)},
    ),
    (
        "asrn_tokenizer",
        "AttentionTokenizerModel",
        {},
        {"characters": ["a", "b", " ", "$"], "separator": ":", "max_length": 5},
        lambda: {"logits": torch.randn(3, 5, 4)},
    ),
    (
        "mae_encoder",
        "MAEEncoderModel",
        {},
        {
            "img_size": [8, 16],
            "patch_size": 4,
            "in_chans": 3,
            "embed_dim": 8,
            "depth": 2,
            "num_heads": 2,
            "mlp_ratio": 2.0,
            "norm_layer_eps": 1e-6,
        },
        lambda: {"images": torch.randn(2, 3, 8, 16)},
    ),
    (
        "bilstm_lmim",
        "BiLSTMModel",
        {},
        {
            "input_size": 6,
            "hidden_sizes": [5, 5],
            "output_size": 3,
            "bidirectional": True,
            "dropout": 0.1,
            "num_layers": 2,
        },
        lambda: {"features": torch.randn(2, 7, 6)},
    ),
    (
        "transformer_encoder",
        "TransformerEncoderv1",
        {},
        {
            "n_layers": 2,
            "n_head": 2,
            "d_k": 3,
            "d_v": 3,
            "d_model": 512,
            "d_inner": 12,
            "dropout": 0.1,
            "n_position": 7,
        },
        lambda: {"features": torch.randn(2, 5, 512)},
    ),
    (
        "srn_decoder",
        "SRNDecoder",
        {},
        {"n_position": 5, "N_max_character": 4, "n_class": 6},
        lambda: {"features": torch.randn(3, 5, 512)},
    ),
    (
        "srn_tokenizer",
        "SRNTokenizer",
        {},
        {"characters": "abcd", "max_length": 25, "pad_token": 4},
        lambda: {"logits": torch.randn(4, 6, 6)},
    ),
]


def _flatten(prefix: str, port: str, value: Any, tensors: dict[str, torch.Tensor]) -> None:
    if isinstance(value, list | tuple):
        for i, item in enumerate(value):
            tensors[f"{prefix}.{port}.{i}"] = item.contiguous().clone()
    else:
        tensors[f"{prefix}.{port}"] = value.contiguous().clone()


def write_fixtures(get: Callable[[str], type], only: set[str] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for case, cls, dtr_only, args, make_inputs in CASES:
        if only and case not in only:
            continue
        torch.manual_seed(0)
        dtr = build_dtr(get, cls, {**args, **dtr_only})
        state = fill(dtr)
        inputs = make_inputs()
        result = run_dtr(cls, dtr, list(inputs.values()), args)
        ours = build_ours(cls, args)
        outputs = as_outputs(result, list(ours.outputs))
        tensors: dict[str, torch.Tensor] = {}
        for port, value in inputs.items():
            _flatten("input", port, value, tensors)
        stored = sum(v.numel() for v in state.values())
        for key, value in state.items():
            if stored <= MAX_STORED or key.startswith(COMPUTED):
                tensors[f"state.{key}"] = value.contiguous().clone()
        meta = {"type": f"str.{cls}@1", "args": json.dumps(args)}
        texts, nones = {}, []
        for port, value in outputs.items():
            if value is None:
                nones.append(port)
            elif isinstance(value, list) and all(isinstance(v, str) for v in value):
                texts[port] = value
            else:
                _flatten("output", port, value, tensors)
        if texts:
            meta["text"] = json.dumps(texts)
        if nones:
            meta["none"] = json.dumps(nones)
        save_file(tensors, str(OUT / f"{case}.safetensors"), metadata=meta)
        print(f"{case}: {sum(v.numel() for v in tensors.values())} values")


def _diff(got: Any, expected: Any) -> Any:
    if expected is None:
        return "both None" if got is None else "ours is not None"
    if isinstance(expected, list | tuple):
        if expected and isinstance(expected[0], str):
            return f"same text = {list(got) == list(expected)}"
        return max(_diff(g, e) for g, e in zip(got, expected, strict=True))
    if got.shape != expected.shape:
        return f"shapes {tuple(got.shape)} and {tuple(expected.shape)}"
    return (got.float() - expected.float()).abs().max().item()


def compare_full(get: Callable[[str], type]) -> None:
    from tysirai.core.compat.dtr import from_dtr

    for path in sorted(CONFIGS.glob("*.json")):
        model = path.stem
        config = json.loads(path.read_text(encoding="utf-8"))
        doc = from_dtr(config).document
        torch.manual_seed(0)
        values: dict[str, Any] = {"images": torch.randint(0, 256, (2, 3, 40, 130)).float()}
        for name in config["order"]:
            module, route = config["modules"][name], config["routing"][name]
            xs = [values[ref] for ref in route["inputs"]]
            cls = module["type"].rsplit(".", 1)[1]
            dtr_args = module["config"]["args"]
            if module["type"].startswith("torch.nn."):
                torch.manual_seed(1)
                layer = getattr(torch.nn, cls)(**dtr_args).eval()
                with torch.no_grad():
                    values[route["outputs"][0]] = layer(xs[0])
                continue
            dtr = build_dtr(get, cls, dict(dtr_args))
            ours = build_ours(cls, doc.nodes[name].args)
            note = ""
            if list(dtr.state_dict()) or list(ours.state_dict()):
                computed = {k: v for k, v in ours.state_dict().items() if k.startswith(COMPUTED)}
                state = fill(dtr)
                if computed:
                    gap = max((computed[k] - state[k]).abs().max().item() for k in computed)
                    note = f" (computed buffers differ by {gap:.3g})"
                ours.load_state_dict(state)
            expected = as_outputs(run_dtr(cls, dtr, xs, doc.nodes[name].args), list(ours.outputs))
            with torch.no_grad():
                got = ours(**dict(zip(ours.inputs, xs, strict=False)))
            for label, port in zip(route["outputs"], ours.outputs, strict=False):
                values[label] = expected[port]
            diffs = {port: _diff(got[port], expected[port]) for port in expected}
            print(f"{model:32} {name:20} {cls:30} max |diff| = {diffs}{note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="compare the 12 models at full size")
    parser.add_argument("--case", action="append", help="write only this case (repeatable)")
    options = parser.parse_args()
    get = import_dtr()
    if options.full:
        compare_full(get)
    else:
        write_fixtures(get, set(options.case or []))


if __name__ == "__main__":
    main()
