"""The MGP-STR nodes: the decoding and the fusion of the original test, on small cases.

The full models are checked against the original code by their fidelity sets (zoo test); these
tests fix the edge cases of the decoding, which a fidelity set of correct readings does not reach.
"""

from __future__ import annotations

import pytest
import torch

from tysirai.packs.str.nodes.mgp import (
    MGPSTRCharDecoder,
    MGPSTRFusion,
    MGPSTRSubwordDecoder,
    decode_head,
)

VOCAB = ["[GO]", "[s]", "a", "b"]


def logits_for(rows: list[list[int]], classes: int = 4, high: float = 5.0) -> torch.Tensor:
    """Logits whose best class at each step is the given id."""
    out = torch.zeros(len(rows), len(rows[0]), classes)
    for b, row in enumerate(rows):
        for t, k in enumerate(row):
            out[b, t, k] = high
    return out


def test_char_head_cuts_at_the_end_and_multiplies_up_to_it() -> None:
    logits = logits_for([[0, 2, 3, 1, 2]])  # [GO] a b [s] a
    labels = MGPSTRCharDecoder(characters="ab")(logits=logits)
    step = torch.softmax(logits[0, 1], dim=-1).max()
    assert labels["labels"] == ["ab"]
    assert torch.allclose(labels["scores"][0], step**3)  # a, b and the end


def test_char_head_without_end_drops_the_last_character_and_scores_zero() -> None:
    texts, scores = decode_head(
        logits_for([[0, 2, 3, 2]]), lambda r: "".join(VOCAB[i] for i in r), "[s]"
    )
    assert texts == ["ab"]  # find gives -1, as in the original
    assert scores.tolist() == [0.0]


def test_subword_head_scores_up_to_the_end_token() -> None:
    logits = logits_for([[0, 2, 1, 3]])

    def decode(row: list[int]) -> str:
        return "".join({1: "#", 2: "a", 3: "b"}[i] for i in row)

    texts, scores = decode_head(logits, decode, "#", end_id=1)
    step = torch.softmax(logits[0, 1], dim=-1).max()
    assert texts == ["a"]
    assert torch.allclose(scores[0], step**2)


def test_fusion_takes_the_most_confident_head_first_on_ties_and_empty_at_zero() -> None:
    out = MGPSTRFusion()(
        char_labels=["c1", "c2", "c3"],
        char_scores=torch.tensor([0.5, 0.2, 0.0]),
        bpe_labels=["b1", "b2", "b3"],
        bpe_scores=torch.tensor([0.5, 0.9, 0.0]),
        wp_labels=["w1", "w2", "w3"],
        wp_scores=torch.tensor([0.1, 0.3, 0.0]),
    )
    assert out["labels"] == ["c1", "b2", ""]
    assert out["scores"].tolist() == pytest.approx([0.5, 0.9, 0.0])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"model": "gpt2", "revision": "main", "end_id": 2}, "full commit SHA"),
        ({"model": "gpt2", "revision": "0" * 40, "end_id": -1}, "must not be negative"),
    ],
)
def test_subword_decoder_rejects_invalid_arguments(args: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MGPSTRSubwordDecoder(**args)


def test_subword_decoder_refuses_a_local_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    node = MGPSTRSubwordDecoder(str(tmp_path), "0" * 40, end_id=2)
    with pytest.raises(ValueError, match="local path"):
        node.load()
    assert node.external_size() == {"parameters": 0, "weights_bytes": 0}


def test_model_sets_the_block_epsilon_and_gives_three_heads() -> None:
    pytest.importorskip("transformers")
    from tysirai.packs.str.nodes.mgp import MGPSTRModel

    node = MGPSTRModel(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, max_token_length=5,
        num_bpe_labels=7, num_wordpiece_labels=9,
    )  # fmt: skip
    block = node.model.mgp_str.encoder.blocks[0]
    assert block.norm1.eps == block.norm2.eps == 1e-6
    out = node.eval()(images=torch.rand(2, 3, 32, 128))
    assert out["char_logits"].shape == (2, 5, 38)
    assert out["bpe_logits"].shape == (2, 5, 7)
    assert out["wp_logits"].shape == (2, 5, 9)
