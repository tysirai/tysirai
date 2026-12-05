"""The CLIP4STR node on small sizes: arguments, captions, the decoding loop and the local-path
refusal. The full model is checked against the original code by its fidelity sets (zoo test)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")

from tysirai.packs.str.nodes.clip4str import CLIP4STRModel

SHA = "0" * 40
SMALL: dict[str, Any] = {
    "image_size": 32, "patch_size": 16, "vision_width": 32, "vision_layers": 1,
    "vision_heads": 2, "embed_dim": 16, "text_width": 16, "text_layers": 1, "text_heads": 2,
    "vocab_size": 50, "text_positions": 20, "context_length": 6, "max_label_length": 4,
    "dec_num_heads": 2,
}  # fmt: skip


class Tokenizer:
    bos_token_id, eos_token_id = 48, 49

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + ord(c) % 40 for c in text]


def small(**changes: Any) -> CLIP4STRModel:
    node = CLIP4STRModel("openai/clip-vit-base-patch16", SHA, **{**SMALL, **changes})
    node._tokenizer = Tokenizer()
    return node.eval()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"revision": "main"}, "full commit SHA"),
        ({"refine_iters": -1}, "refine_iters"),
        ({"context_length": 1}, "context_length"),
    ],
)
def test_rejects_invalid_arguments(args: dict[str, Any], message: str) -> None:
    kwargs = {**SMALL, "revision": SHA, **args}
    with pytest.raises(ValueError, match=message):
        CLIP4STRModel("openai/clip-vit-base-patch16", **kwargs)


def test_refuses_a_local_path(tmp_path: Path) -> None:
    node = CLIP4STRModel(str(tmp_path), SHA, **SMALL)
    with pytest.raises(ValueError, match="local path"):
        node.load()
    assert node.external_size() == {"parameters": 0, "weights_bytes": 0}


def test_captions_cut_at_the_end_lower_case_and_drop_other_characters() -> None:
    node = small()
    ids = [node.itos.index(c) for c in "A-b"] + [0, node.itos.index("Z")]
    logits = torch.nn.functional.one_hot(torch.tensor([ids]), len(node.itos)).float()
    assert node.captions(logits) == ["ab"]


def test_long_captions_are_truncated_with_the_end_token_last() -> None:
    node = small()
    tokens = node.encode_text(["abcdefgh", "a"], torch.device("cpu"))
    assert tokens.shape == (2, 6, 16)
    hidden = node.clip.text_model
    calls: list[torch.Tensor] = []
    hook = hidden.register_forward_pre_hook(
        lambda m, a, k: calls.append(k["input_ids"]), with_kwargs=True
    )
    node.encode_text(["abcdefgh", "a"], torch.device("cpu"))
    hook.remove()
    (ids,) = calls
    assert (
        ids[0, 0] == 48 and ids[0, -1] == 49 and ids[1, :3].tolist() == [48, 1 + ord("a") % 40, 49]
    )
    assert ids[1, 3:].tolist() == [0, 0, 0]


@pytest.mark.parametrize("refine_iters", [0, 1])
def test_forward_gives_the_cross_decoder_logits(refine_iters: int) -> None:
    node = small(refine_iters=refine_iters)
    with torch.inference_mode():
        out = node(images=torch.rand(2, 3, 32, 32))["logits"]
    assert out.shape[0] == 2 and 1 <= out.shape[1] <= 5 and out.shape[2] == len(node.itos)


# the end bias that makes these random weights stop at different steps
@pytest.mark.parametrize(
    ("dec_depth", "refine_iters", "end_bias"),
    [(1, 0, 4.5), (1, 1, 4.5), (2, 1, 0.2), (2, 2, 0.2)],
)
def test_each_image_is_decoded_on_its_own(
    dec_depth: int, refine_iters: int, end_bias: float
) -> None:
    """The batch stops at its longest image; the refinement reads only the steps that the image
    decodes alone, so the logits do not depend on the batch, also when the cross decoder does
    not end where the visual one does."""
    torch.manual_seed(0)
    node = small(dec_depth=dec_depth, refine_iters=refine_iters)
    for p in node.parameters():
        torch.nn.init.normal_(p, std=0.5)
    with torch.no_grad():
        node.visual_decoder.head.bias[0] += end_bias  # ends at different steps
        node.cross_decoder.head.bias[0] -= 10.0  # never ends: its later tokens must stay hidden
    images = torch.rand(6, 3, 32, 32)
    with torch.inference_mode():
        node.refine_iters = 0  # the steps each image decodes alone, before the refinement
        stops = {node(images=images[i : i + 1])["logits"].shape[1] for i in range(6)}
        node.refine_iters = refine_iters
        assert len(stops) > 1  # the batch stops after some of its images
        batch = node(images=images)["logits"]
        alone = [node(images=images[i : i + 1])["logits"] for i in range(6)]
    for i, single in enumerate(alone):
        steps = min(single.shape[1], batch.shape[1])
        assert torch.allclose(batch[i, :steps], single[0, :steps], atol=1e-5)
        assert (batch[i, steps:].argmax(-1) == 0).all()  # the steps it never decodes alone end
        assert node.captions(batch[i : i + 1]) == node.captions(single)
