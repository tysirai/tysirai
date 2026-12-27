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
import sys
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
OTHERS = ["ASTER-STR", "DAN-STR", "LMIM-STR", "MORAN-STR", "ResNet-TEncoder-SRN-STR"]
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
    "ASTERTPSModel",
    "ASTERSequenceModelingWrapper",
    "ASTERTokenizer",
    "ResNet45Model",
    "CAMModel",
    "DTDModel",
    "DANTokenizer",
    "CustomMORNModel",
    "CustomASRNModel",
    "AttentionTokenizerModel",
    "MAEEncoderModel",
    "TransformerEncoderv1",
    "SRNDecoder",
    "SRNTokenizer",
]
COMPUTED = (
    "GridGenerator.",
    "pos_embed",
    "position_enc.",
    "GSRM.transformer_units.position_enc.",
    "morn.h_list",
    "morn.w_list",
)
"""Fixed buffers and embeddings that the node computes itself: compared with DTR's."""
NOT_DTR_INIT = ("padding_matrix",)
"""Computed buffers whose initial value differs from DTR's on purpose (ASTER's TPS padding is
zero, as in aster.pytorch and the checkpoint); the fixture's values are loaded."""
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


def read_case(path: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Metadata, and the tensors by group (`input`, `state`, `output`). An input or output
    stored as `<port>.<i>` is a list of tensors."""
    groups: dict[str, dict[str, Any]] = {"input": {}, "state": {}, "output": {}}
    lists: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        for key in f.keys():  # noqa: SIM118 - safe_open has no __iter__
            group, _, name = key.partition(".")
            port, _, index = name.rpartition(".")
            if group != "state" and index.isdigit():
                lists.setdefault((group, port), {})[int(index)] = f.get_tensor(key)
            else:
                groups[group][name] = f.get_tensor(key)
    for (group, port), items in lists.items():
        groups[group][port] = [items[i] for i in sorted(items)]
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
            if key.startswith(COMPUTED) and not key.endswith(NOT_DTR_INIT):
                torch.testing.assert_close(state[key], stored[key])  # float32 tolerances
        missing = {k: v for k, v in state.items() if k not in stored and not k.startswith(COMPUTED)}
        node.load_state_dict({**state, **pattern_state(missing), **stored})
    with torch.no_grad():
        result = node(**data["input"])
    texts = json.loads(meta.get("text", "{}"))
    nones = json.loads(meta.get("none", "[]"))
    assert set(result) == set(data["output"]) | set(texts) | set(nones)
    for port, expected in texts.items():
        assert result[port] == expected
    for port in nones:
        assert result[port] is None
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


@pytest.mark.parametrize("keep_ratio", [False, True])
def test_image_processor_takes_a_list_of_sizes_as_each_image_alone(keep_ratio: bool) -> None:
    build = REGISTRY.resolve("str.ImageProcessor@1").build
    node = build({"image_size": [8, 20], "channels_size": 3, "keep_ratio": keep_ratio})
    sizes = [(16, 10), (9, 40), (8, 20)]
    images = [torch.randint(0, 256, (3, h, w), dtype=torch.uint8) for h, w in sizes]
    out = node(images=images)["pixels"]  # one call for a batch of mixed sizes (the evaluator)
    alone = torch.cat([node(images=i[None])["pixels"] for i in images])
    assert out.shape == (3, 3, 8, 20)
    torch.testing.assert_close(out, alone, rtol=0, atol=0)
    with pytest.raises(ValueError, match="list of images"):
        node(images=[])


def test_an_str_graph_takes_a_batch_of_mixed_sizes_in_one_call() -> None:
    import json
    from importlib.resources import files

    from tysirai.core.graph import Graph

    for path in files("tysirai.packs.str").joinpath("graphs").iterdir():
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert Graph.build(doc.get("graph", doc)).accepts_ragged("images"), path.name


def test_image_processor_normalizes_per_channel() -> None:
    build = REGISTRY.resolve("str.ImageProcessor@1").build
    images = torch.rand(2, 3, 4, 6)
    args = {"image_size": [4, 6], "channels_size": 3}
    plain = build(args)(images=images)["pixels"]
    same = build({**args, "normalize": [[0.5] * 3, [0.5] * 3]})(images=images)["pixels"]
    torch.testing.assert_close(
        same, build({**args, "normalize": [0.5, 0.5]})(images=images)["pixels"]
    )
    out = build({**args, "normalize": [[0.1, 0.2, 0.3], [0.5, 0.25, 2.0]]})(images=images)["pixels"]
    mean = torch.tensor([0.1, 0.2, 0.3]).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.25, 2.0]).view(1, 3, 1, 1)
    torch.testing.assert_close(out, (plain - mean) / std)


@pytest.mark.parametrize("method", ["bilinear", "bilinear_cv2"])
@pytest.mark.parametrize(("width", "resized"), [(10, 5), (11, 6)])  # 8 * 11 / 16 = 5.5 rounds up
def test_image_processor_keep_ratio_pads_with_the_last_column(
    method: str, width: int, resized: int
) -> None:
    build = REGISTRY.resolve("str.ImageProcessor@1").build
    args = {"image_size": [8, 20], "channels_size": 3, "resize_method": method}
    narrow = torch.randint(0, 256, (1, 3, 16, width), dtype=torch.uint8)
    out = build({**args, "keep_ratio": True})(images=narrow)["pixels"]
    alone = build({**args, "image_size": [8, resized]})(images=narrow)["pixels"]
    assert out.shape == (1, 3, 8, 20)
    torch.testing.assert_close(out[..., :resized], alone)
    torch.testing.assert_close(out[..., resized:], alone[..., -1:].expand(-1, -1, -1, 20 - resized))
    wide = torch.randint(0, 256, (1, 3, 8, 40), dtype=torch.uint8)  # wider than the input
    torch.testing.assert_close(
        build({**args, "keep_ratio": True})(images=wide)["pixels"],
        build(args)(images=wide)["pixels"],
    )


def test_image_processor_keep_ratio_width_rounds_up_and_is_at_least_one() -> None:
    build = REGISTRY.resolve("str.ImageProcessor@1").build
    node = build({"image_size": [8, 20], "channels_size": 1, "keep_ratio": True})
    tall = torch.zeros(1, 1, 400, 3)
    tall[..., 0] = 1.0
    out = node(images=tall)["pixels"]  # ceil(8 * 3 / 400) = 1 column, then padding
    assert out.shape == (1, 1, 8, 20) and torch.equal(out, out[..., :1].expand_as(out))


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"image_size": [32, 100], "channels_size": 1, "keep_ratio": "yes"}, "keep_ratio"),
        ({"image_size": [32], "channels_size": 1}, "image_size"),
        ({"image_size": [32, 100], "channels_size": 2}, "channels_size"),
        (
            {"image_size": [32, 100], "channels_size": 1, "normalize": [[0.5, 0.5], 0.5]},
            "normalize",
        ),
        ({"image_size": [32, 100], "channels_size": 1, "normalize": [True, 0.5]}, "normalize"),
        ({"image_size": [32, 100], "channels_size": 1, "resize_method": "area"}, "resize"),
    ],
)
def test_image_processor_rejects_options_that_are_not_ported(
    args: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        REGISTRY.resolve("str.ImageProcessor@1").build(args)


@pytest.mark.parametrize(("name", "variant"), [("VGGModel", "ASTER"), ("ResNetModel", "FPN")])
def test_variants_that_are_not_ported(name: str, variant: str) -> None:
    with pytest.raises(ValueError, match="only 'DTRB'"):
        REGISTRY.resolve(f"str.{name}@1").build({"variant": variant})


def test_bilstm_without_hidden_sizes() -> None:
    node = REGISTRY.resolve("str.BiLSTMModel@1").build(
        {"input_size": 4, "hidden_sizes": [], "output_size": 3}
    )
    assert len(node.lstms) == 1
    assert node(features=torch.randn(2, 5, 4))["features"].shape == (2, 5, 3)


def _converted(model: str) -> Any:
    config = json.loads((DTR_CONFIGS / f"{model}.json").read_text(encoding="utf-8"))
    return from_dtr(config).document


@pytest.mark.parametrize("model", ["CRNN-STR", "TPS-ResNet-BiLSTM-Attn-STR", *OTHERS])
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
@pytest.mark.parametrize("model", CLOVA + OTHERS)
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


def test_srn_decoder_computes_each_image_on_its_own() -> None:
    torch.manual_seed(0)
    node = REGISTRY.resolve("str.SRNDecoder@1").build(
        {"n_position": 5, "N_max_character": 4, "n_class": 6}
    )
    node.eval()
    x = torch.randn(3, 5, 512)
    with torch.no_grad():
        batch = node(features=x)
        single = [node(features=x[i : i + 1]) for i in range(3)]
    for port, value in batch.items():
        assert value.shape == (3, 4, 6)
        torch.testing.assert_close(value, torch.cat([s[port] for s in single]))


def test_dan_tokenizer_outputs_a_confidence_per_image() -> None:
    node = REGISTRY.resolve("str.DANTokenizer@1").build({"characters": ["a", "b"]})
    # classes: 0 end, 1 "a", 2 "b", 3 EOS, 4 PAD; image 1: "ab", end; image 2: "b", EOS, "a"
    rows = torch.tensor([1, 2, 0, 2, 3, 1])
    scores = 10 * torch.nn.functional.one_hot(rows, 5).float()
    out = node(predictions=scores, lengths=torch.tensor([3.0, 3.0]))
    assert out["labels"] == ["ab", "b"]
    assert out["probabilities"].shape == (2,)


def test_asrn_tokenizer_cuts_at_the_end_and_strips() -> None:
    node = REGISTRY.resolve("str.AttentionTokenizerModel@1").build(
        {"characters": ["a", " ", "$"], "max_length": 4}
    )
    rows = torch.tensor([1, 0, 2, 0, 0, 0, 1, 1])  # " a$a" and "aa  "
    logits = torch.nn.functional.one_hot(rows, 3).float().reshape(2, 4, 3)
    assert node(logits=logits)["labels"] == ["a", "aa"]


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("CustomMORNModel", {"nc": 1, "targetH": 16, "targetW": 24, "enhance": -1}, "enhance"),
        ("CustomASRNModel", {"imgH": 48, "nc": 1, "nclass": 5, "nh": 6}, "one of"),
        (
            "CustomASRNModel",
            {"imgH": 32, "nc": 1, "nclass": 5, "nh": 6, "max_length": 0},
            "max_length must be positive",
        ),
        ("AttentionTokenizerModel", {"max_length": 0}, "max_length must be positive"),
        ("CustomMORNModel", {"nc": 1, "targetH": 15, "targetW": 24}, "at least 16"),
        ("CustomMORNModel", {"nc": 1, "targetH": 16, "targetW": 8}, "at least 16"),
        ("CAMModel", {"scales": [[512, 8, 6]], "maxT": 5, "depth": 4, "num_channels": 6}, "odd"),
        ("CAMModel", {"scales": [[512, 8, 5]], "maxT": 5, "depth": 2, "num_channels": 6}, "odd"),
        ("DTDModel", {"nclass": 5, "nchannel": 3}, "even"),
        ("CAMModel", {"scales": [[4, 8, 16]], "maxT": 5, "depth": 3, "num_channels": 6}, "even"),
        ("ResNet45Model", {"strides": [1, 1, 1]}, "6 entries"),
        ("ResNetModel", {"variant": "ASTER", "input_channel": 1}, "3 channels"),
        (
            "ASTERSequenceModelingWrapper",
            {"model": {"type": "X.TextRecognitionAttentionModel", "config": {"args": {}}}},
            "variant 'ASTER'",
        ),
    ],
)
def test_invalid_arguments(name: str, args: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        REGISTRY.resolve(f"str.{name}@1").build(args)


def test_aster_tps_padding_is_zero_and_the_identity_keeps_the_centre() -> None:
    node = REGISTRY.resolve("str.ASTERTPSModel@1").build({"F": 4, "I_r_size": [3, 3]}).eval()
    assert torch.equal(node.GridGenerator.padding_matrix, torch.zeros(3, 2))
    points = node.LocalizationNetwork.stn_fc2.bias.detach().view(1, -1, 2)
    grid = node.GridGenerator.build_P_prime(points)
    assert grid[0, 1, 1].abs().max() < 1e-4  # the centre of the output samples the centre


def test_cam_fpn_kernel_for_a_ratio_of_four() -> None:
    node = REGISTRY.resolve("str.CAMModel@1").build(
        {"scales": [[4, 8, 8], [6, 2, 8]], "maxT": 3, "depth": 2, "num_channels": 5}
    )
    assert node.fpn[0][0].kernel_size == (5, 3)
    features = [torch.randn(1, 4, 8, 8), torch.randn(1, 6, 2, 8)]
    assert node.eval()(features=features)["attention"].shape == (1, 3, 2, 8)


def _dtd() -> Any:
    torch.manual_seed(0)
    return REGISTRY.resolve("str.DTDModel@1").build({"nclass": 5, "nchannel": 4}).eval()


def test_dtd_accepts_non_contiguous_attention() -> None:
    node = _dtd()
    feature = torch.randn(1, 4, 2, 3)
    attention = torch.rand(1, 6, 3, 2).transpose(2, 3)  # (1, 6, 2, 3), not contiguous
    with torch.no_grad():
        got = node(features=feature, attention=attention)
        expected = node(features=feature, attention=attention.contiguous())
    for port in ("predictions", "lengths"):
        torch.testing.assert_close(got[port], expected[port])


def test_dtd_rejects_attention_on_another_grid() -> None:
    with pytest.raises(ValueError, match="grid of the features"):
        _dtd()(features=torch.randn(1, 4, 2, 3), attention=torch.rand(1, 6, 3, 2))


def test_asrn_tokenizer_rejects_another_number_of_steps() -> None:
    node = REGISTRY.resolve("str.AttentionTokenizerModel@1").build({"max_length": 25})
    with pytest.raises(ValueError, match=r"\(B, 25, K\)"):
        node(logits=torch.randn(2, 20, 37))


def test_moran_graph_gives_one_label_per_image() -> None:
    torch.manual_seed(0)
    net = GraphModel(_converted("MORAN-STR")).eval()
    with torch.no_grad():
        out = net(images=torch.rand(3, 3, 32, 100))
    assert len(out["text:labels"]) == 3


def test_srn_tokenizer_keeps_the_literal_end_class_as_dtr() -> None:
    node = REGISTRY.resolve("str.SRNTokenizer@1").build(
        {"characters": "0123456789abcdefghijklmnopqrstuvwxyz", "max_length": 25}
    )
    logits = torch.nn.functional.one_hot(torch.tensor([[0, 37, 1, 36, 2]]), 38).float()
    assert node(logits=logits)["labels"] == ["0[s]1"]  # stopped by class 36 only


# shortcut: CPU bfloat16 is an illegal instruction on some Windows runners of CI (as in
# test_histo_pack.py); checked on Linux, rerun on Windows when fixed
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(sys.platform == "win32", reason="CPU bfloat16 crashes"),
        ),
    ],
)
def test_image_processor_2_gives_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    from importlib.resources import files

    images = torch.randint(0, 256, (2, 3, 40, 90), dtype=torch.uint8)
    args = {"image_size": [32, 100], "channels_size": 1}
    first = REGISTRY.resolve("str.ImageProcessor@1").build(args)
    second = REGISTRY.resolve("str.ImageProcessor@2").build(args)
    assert second.state_dict() == {}  # nothing new in the model files
    expected = first(images=images)["pixels"]
    assert torch.equal(second(images=images)["pixels"], expected)  # float32 as version 1
    pixels = second.to(dtype)(images=images)["pixels"]
    assert pixels.dtype == dtype and torch.equal(pixels, expected.to(dtype))
    assert first.to(dtype)(images=images)["pixels"].dtype == torch.float32  # @1 unchanged
    doc = json.loads(files("tysirai.packs.str").joinpath("graphs/pbbn-p4b2-ctc.json").read_text())
    graph = doc.get("graph", doc)
    for node in graph["nodes"].values():
        if node["type"] == "str.ImageProcessor@1":
            node["type"] = "str.ImageProcessor@2"
    model = GraphModel(doc).eval().to(dtype)
    with torch.no_grad():
        assert len(model(images=images)["text:labels"]) == 2
