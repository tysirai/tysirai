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
