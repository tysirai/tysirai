"""CheXzero in the chest X-ray pack, on synthetic inputs and small CLIP models: the
preprocessing, the ensemble of prompt pairs, and the weight map of scripts/cxr_chexzero.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.models.remap import WeightMap, apply_map
from tysirai.packs.cxr.nodes import CheXzeroPreprocess, CLIPPairsEnsemble

pytest.importorskip("transformers")
pytest.importorskip("torchvision")

SCRIPT = Path(__file__).parents[2] / "scripts" / "cxr_chexzero.py"
_spec = importlib.util.spec_from_file_location("cxr_chexzero", SCRIPT)
assert _spec is not None and _spec.loader is not None
cxr_chexzero = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cxr_chexzero)

WIDTH, TEXT, EMBED, PATCH, IMAGE = 64, 32, 16, 32, 64
SMALL = {
    "text_config": {"hidden_act": "quick_gelu", "hidden_size": TEXT, "intermediate_size": 64,
                    "num_attention_heads": 2, "num_hidden_layers": 1, "eos_token_id": 49407},
    "vision_config": {"hidden_act": "quick_gelu", "hidden_size": WIDTH, "intermediate_size": 128,
                      "num_attention_heads": 2, "num_hidden_layers": 1, "image_size": IMAGE,
                      "patch_size": PATCH},
    "projection_dim": EMBED,
}  # fmt: skip
TOKENS = [[49406, 10, 49407], [49406, 11, 10, 49407], [49406, 12, 49407], [49406, 11, 12, 49407]]


def test_the_image_is_fitted_into_a_black_square_then_normalized() -> None:
    images = torch.full((1, 3, 16, 32), 200, dtype=torch.uint8)  # wide: the height is padded
    pixels = CheXzeroPreprocess(fit=32, size=32, mean=100.0, std=50.0)(images=images)["pixels"]
    assert pixels.shape == (1, 3, 32, 32)
    assert torch.equal(pixels[0, 0], pixels[0, 1]) and torch.equal(pixels[0, 0], pixels[0, 2])
    column = pixels[0, 0, :, 16]
    assert torch.allclose(column[:8], torch.tensor(-2.0)) and torch.allclose(
        column[24:], torch.tensor(-2.0)
    )
    assert torch.allclose(column[8:24], torch.tensor(2.0), atol=0.05)  # 200 after Lanczos
    resized = CheXzeroPreprocess(fit=32, size=16, mean=100.0, std=50.0)(images=images)["pixels"]
    assert resized.shape == (1, 3, 16, 16)


def test_the_ensemble_averages_the_softmax_of_each_pair_over_its_members() -> None:
    torch.manual_seed(0)
    node = CLIPPairsEnsemble(TOKENS, members=2, scale=3.0, config=SMALL).eval()
    pixels = torch.randn(2, 3, IMAGE, IMAGE)
    with torch.no_grad():
        probs = node(pixels=pixels)["probs"]
        want = []
        for member in node.members:
            image = member.visual_projection(member.vision_model(pixel_values=pixels).pooler_output)
            text = member.text_projection(member.text_model(input_ids=node.ids).pooler_output)
            image, text = (torch.nn.functional.normalize(x, dim=-1) for x in (image, text))
            similarity = 3.0 * image @ text.T  # (B, 2 K): positive, negative of each class
            pairs = similarity.view(2, -1, 2).softmax(-1)[..., 0]
            want.append(pairs)
    assert probs.shape == (2, 2)
    torch.testing.assert_close(probs, torch.stack(want).mean(0))
    assert node.ids[1].tolist()[:5] == [49406, 11, 10, 49407, 0]  # padded with 0


def test_the_prompt_embeddings_are_made_again_after_new_weights() -> None:
    torch.manual_seed(0)
    node = CLIPPairsEnsemble(TOKENS, members=1, config=SMALL).eval()
    pixels = torch.randn(1, 3, IMAGE, IMAGE)
    with torch.no_grad():
        before = node(pixels=pixels)["probs"]
        assert node._text is not None  # kept in eval mode
        state = node.state_dict()
        key = "members.0.text_projection.weight"
        state[key] = torch.randn_like(state[key])
        node.load_state_dict(state)
        after = node(pixels=pixels)["probs"]
    assert not torch.allclose(before, after)


def test_the_prompt_embeddings_are_cached_only_for_plain_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    node = CLIPPairsEnsemble(TOKENS, members=1, config=SMALL).eval()
    pixels = torch.randn(1, 3, IMAGE, IMAGE)
    for _ in range(2):  # a cached graph would fail on the second backward
        node(pixels=pixels)["probs"].sum().backward()
    assert node._text is None
    # autocast is faked: bfloat16 on the CPU is an illegal instruction on some CI runners
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: True)
    with torch.no_grad():
        node(pixels=pixels)
    assert node._text is None  # embeddings made under autocast are not kept
    monkeypatch.undo()
    with torch.no_grad():
        assert node(pixels=pixels)["probs"].dtype == torch.float32
    assert node._text is not None


def test_a_tiny_fit_keeps_both_sides_of_the_image() -> None:
    images = torch.full((1, 3, 16, 32), 200, dtype=torch.uint8)
    pixels = CheXzeroPreprocess(fit=1, size=4, mean=100.0, std=50.0)(images=images)["pixels"]
    assert pixels.shape == (1, 3, 4, 4)


def test_tokens_must_come_in_pairs_that_fit_the_context() -> None:
    with pytest.raises(ValueError, match="pair of prompts"):
        CLIPPairsEnsemble(TOKENS[:3], members=1, config=SMALL)
    with pytest.raises(ValueError, match="pair of prompts"):
        CLIPPairsEnsemble([[1] * 78, [2]], members=1, config=SMALL)


def openai_state(seed: int) -> dict[str, torch.Tensor]:
    """A state dict with the names and shapes of OpenAI CLIP, for the small configuration."""
    g = torch.Generator().manual_seed(seed)
    shapes = {
        "positional_embedding": (77, TEXT), "text_projection": (TEXT, EMBED),
        "logit_scale": (), "token_embedding.weight": (49408, TEXT),
        "ln_final.weight": (TEXT,), "ln_final.bias": (TEXT,),
        "visual.class_embedding": (WIDTH,),
        "visual.positional_embedding": ((IMAGE // PATCH) ** 2 + 1, WIDTH),
        "visual.proj": (WIDTH, EMBED), "visual.conv1.weight": (WIDTH, 3, PATCH, PATCH),
        "visual.ln_pre.weight": (WIDTH,), "visual.ln_pre.bias": (WIDTH,),
        "visual.ln_post.weight": (WIDTH,), "visual.ln_post.bias": (WIDTH,),
    }  # fmt: skip
    for tower, width, hidden in (("visual.", WIDTH, 128), ("", TEXT, 64)):
        block = f"{tower}transformer.resblocks.0."
        shapes |= {
            f"{block}attn.in_proj_weight": (3 * width, width),
            f"{block}attn.in_proj_bias": (3 * width,),
            f"{block}attn.out_proj.weight": (width, width), f"{block}attn.out_proj.bias": (width,),
            f"{block}ln_1.weight": (width,), f"{block}ln_1.bias": (width,),
            f"{block}ln_2.weight": (width,), f"{block}ln_2.bias": (width,),
            f"{block}mlp.c_fc.weight": (hidden, width), f"{block}mlp.c_fc.bias": (hidden,),
            f"{block}mlp.c_proj.weight": (width, hidden), f"{block}mlp.c_proj.bias": (width,),
        }  # fmt: skip
    return {k: torch.randn(s, generator=g).half() for k, s in shapes.items()}


def test_the_weight_map_fills_every_tensor_of_the_ensemble() -> None:
    doc = cxr_chexzero.graph(TOKENS)
    doc["nodes"]["clip"]["args"] |= {"members": 2, "config": SMALL}
    model = GraphModel(doc)
    wmap = WeightMap.parse({"schema": "weight-map/1", "rules": cxr_chexzero.RULES})
    originals = [openai_state(0), openai_state(1)]
    state = {}
    for i, original in enumerate(originals):
        state.update(apply_map({f"M{i}.{k}": v for k, v in original.items()}, wmap))
    model.executor.load_state_dict(state, strict=True)  # every name and shape matches
    member = "nodes.clip.members.1."
    qkv = originals[1]["visual.transformer.resblocks.0.attn.in_proj_weight"].float()
    k_proj = state[f"{member}vision_model.encoder.layers.0.self_attn.k_proj.weight"]
    assert torch.equal(k_proj, qkv[WIDTH : 2 * WIDTH])
    assert torch.equal(
        state[f"{member}visual_projection.weight"], originals[1]["visual.proj"].float().T
    )
    assert all(t.dtype == torch.float32 for t in state.values())
