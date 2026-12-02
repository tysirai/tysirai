"""The `str.*` nodes against the outputs of the DTR modules they port.

The fixtures in tests/fixtures/str/ are written by scripts/str_reference.py from the DTR
source: inputs, weights (small cases) and DTR's outputs. Weights that are too large to store
(CustomCNNv1, the localization network of TPS) are a fixed pattern, regenerated here by
`pattern_state`, the same function as in the script.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open

from tysirai.core.compat.dtr import from_dtr, weight_map
from tysirai.core.model import GraphModel
from tysirai.core.registry import REGISTRY
from tysirai.models.remap import WeightMap, apply_map

FIXTURES = Path(__file__).parent.parent / "fixtures" / "str"
CASES = sorted(FIXTURES.glob("*.safetensors"))
DTR_CONFIGS = Path(__file__).parent.parent / "fixtures" / "dtr"
CLOVA = [
    "CRNN-STR",
    "ResNet-CTC-STR",
    "VGG-CTC-STR",
    "VGG-BiLSTM-CTC-STR",
    "TPS-ResNet-BiLSTM-CTC-STR",
    "TPS-ResNet-BiLSTM-Attn-STR",
    "TPS-ResNet-BiLSTM-Attn-CS-STR",
]
TYPES = [
    "ImageProcessor",
    "CustomCNNv1",
    "VGGModel",
    "ResNetModel",
    "TPSModel",
    "BiLSTMModel",
    "TextRecognitionAttentionModel",
    "CTCTokenizer",
    "AttentionTokenizer",
    "PermuteModule",
    "SqueezeModule",
    "AdaptiveAvgPoolModule",
]
COMPUTED = ("GridGenerator.",)
TOLERANCES: dict[str, dict[str, float]] = {
    # TPS computes sampling coordinates through a matrix product, then interpolates the
    # image there: float32 rounding that differs between CPUs moves the sample points, and
    # the differences reach about 1.4e-5 (Windows and Linux CI), above the float32 default.
    "tps": {"rtol": 1e-4, "atol": 1e-4},
}
"""Wider tolerances for some cases; the others use torch's float32 defaults."""


def pattern_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Same as `pattern_state` in scripts/str_reference.py."""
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


def read_case(path: Path) -> tuple[dict[str, str], dict[str, dict[str, torch.Tensor]]]:
    groups: dict[str, dict[str, torch.Tensor]] = {"input": {}, "state": {}, "output": {}}
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        for key in f.keys():  # noqa: SIM118 - safe_open has no __iter__
            group, _, name = key.partition(".")
            groups[group][name] = f.get_tensor(key)
    return meta, groups


def test_every_type_is_registered_by_the_entry_point() -> None:
    names = REGISTRY.names()
    for name in TYPES:
        assert f"str.{name}@1" in names


def test_fixtures_are_small() -> None:
    assert CASES
    assert sum(p.stat().st_size for p in CASES) < 2_000_000


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_node_matches_dtr(path: Path) -> None:
    meta, data = read_case(path)
    node = REGISTRY.resolve(meta["type"]).build(json.loads(meta["args"])).eval()
    state = node.state_dict()
    if state:
        stored = data["state"]
        assert set(stored) <= set(state)
        for key in stored:
            if key.startswith(COMPUTED):  # our own computation of the fixed TPS matrices
                torch.testing.assert_close(state[key], stored[key])  # float32 tolerances
        missing = {k: v for k, v in state.items() if k not in stored and not k.startswith(COMPUTED)}
        node.load_state_dict({**state, **pattern_state(missing), **stored})
    with torch.no_grad():
        result = node(**data["input"])
    if "text" in meta:
        assert result == json.loads(meta["text"])
    else:
        assert set(result) == set(data["output"])
        for port, expected in data["output"].items():
            torch.testing.assert_close(result[port], expected, **TOLERANCES.get(path.stem, {}))


def test_image_processor_keeps_every_image_and_the_device() -> None:
    node = REGISTRY.resolve("str.ImageProcessor@1").build(
        {"image_size": [4, 6], "channels_size": 1}
    )
    images = torch.stack([torch.zeros(3, 5, 5), torch.ones(3, 5, 5)])
    out = node(images=images)["pixels"]
    assert out.shape == (2, 1, 4, 6) and out.device == images.device
    assert out[0].max() == 0 and out[1].min() == 1


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"image_size": [32], "channels_size": 1}, "image_size"),
        ({"image_size": [32, 100], "channels_size": 2}, "channels_size"),
        ({"image_size": [32, 100], "channels_size": 1, "normalize": [[0.5], [0.5]]}, "normalize"),
        ({"image_size": [32, 100], "channels_size": 1, "resize_method": "bilinear_cv2"}, "resize"),
    ],
)
def test_image_processor_rejects_options_that_are_not_ported(
    args: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        REGISTRY.resolve("str.ImageProcessor@1").build(args)


@pytest.mark.parametrize("name", ["VGGModel", "ResNetModel"])
def test_only_the_dtrb_variant_is_ported(name: str) -> None:
    with pytest.raises(ValueError, match="only 'DTRB'"):
        REGISTRY.resolve(f"str.{name}@1").build({"variant": "ASTER"})


def test_bilstm_without_hidden_sizes() -> None:
    node = REGISTRY.resolve("str.BiLSTMModel@1").build(
        {"input_size": 4, "hidden_sizes": [], "output_size": 3}
    )
    assert len(node.lstms) == 1
    assert node(features=torch.randn(2, 5, 4))["features"].shape == (2, 5, 3)


def _converted(model: str) -> Any:
    config = json.loads((DTR_CONFIGS / f"{model}.json").read_text(encoding="utf-8"))
    return from_dtr(config).document


@pytest.mark.parametrize("model", ["CRNN-STR", "TPS-ResNet-BiLSTM-Attn-STR"])
def test_converted_model_runs(model: str) -> None:
    torch.manual_seed(0)
    net = GraphModel(_converted(model)).eval()
    with torch.no_grad():
        out = net(images=torch.rand(2, 3, 40, 120))
    labels = out["text:labels"]
    assert isinstance(labels, list) and len(labels) == 2
    assert all(isinstance(text, str) for text in labels)


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("TYSIRAI_HF_TEST") != "1", reason="set TYSIRAI_HF_TEST=1")
@pytest.mark.parametrize("model", CLOVA)
def test_checkpoint_keys_match_the_converted_model(model: str) -> None:
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(f"Bekhouche/{model}")
    dtypes = {"F32": torch.float32, "I64": torch.int64}
    dtr = {
        key: torch.empty(info.shape, dtype=dtypes[info.dtype], device="meta")
        for file in meta.files_metadata.values()
        for key, info in file.tensors.items()
    }
    doc = _converted(model)
    renamed = apply_map(dtr, WeightMap.parse(weight_map(doc)))
    with torch.device("meta"):
        ours = GraphModel(doc).executor.state_dict()
    assert set(renamed) == set(ours)
    for key, tensor in renamed.items():
        assert tuple(tensor.shape) == tuple(ours[key].shape), key


def test_attention_tokenizer_stops_at_the_end_class() -> None:
    node = REGISTRY.resolve("str.AttentionTokenizer@1").build(
        {"characters": ["[s]", "a"], "max_length": 5}
    )
    logits = torch.nn.functional.one_hot(torch.tensor([[2, 3, 1, 3, 3, 3]]), 4).float()
    assert node(logits=logits)["labels"] == ["[s]a"]  # the literal "[s]" is a character
