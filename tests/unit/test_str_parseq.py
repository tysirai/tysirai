"""The PARSeq nodes on small cases: the tokenizer, and the model's decoding on random weights.

The released model is checked against the original code by its fidelity set (zoo test); these
tests fix the tokenizer and properties of the decoding that the fidelity set does not reach.
"""

from __future__ import annotations

import pytest
import torch

from tysirai.packs.str.nodes.parseq import PARSeqModel, PARSeqTokenizer

pytest.importorskip("timm")


def one_hot(rows: list[list[int]], classes: int, high: float = 6.0) -> torch.Tensor:
    out = torch.zeros(len(rows), len(rows[0]), classes)
    for b, row in enumerate(rows):
        for t, k in enumerate(row):
            out[b, t, k] = high
    return out


def test_tokenizer_cuts_at_the_end_and_scores_up_to_it() -> None:
    logits = one_hot([[1, 2, 0, 3], [3, 3, 3, 3]], classes=4)
    out = PARSeqTokenizer(characters="abc")(logits=logits)
    step = torch.softmax(logits[0, 0], dim=-1).max()
    assert out["labels"] == ["ab", "cccc"]
    assert torch.allclose(out["scores"][0], step**3)  # a, b and the end
    assert torch.allclose(out["scores"][1], step**4)  # no end: every step


def test_tokenizer_rejects_another_number_of_classes() -> None:
    with pytest.raises(ValueError, match="expected 4"):
        PARSeqTokenizer(characters="abc")(logits=torch.zeros(1, 2, 5))


def tiny(**kwargs: object) -> PARSeqModel:
    torch.manual_seed(0)
    model = PARSeqModel(
        embed_dim=32, enc_num_heads=2, enc_depth=1, dec_num_heads=2, max_label_length=6,
        num_classes=11, **kwargs,  # type: ignore[arg-type]
    )  # fmt: skip
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    return model.eval()


@pytest.mark.parametrize("dec_depth", [1, 2])
def test_each_image_is_decoded_on_its_own(dec_depth: int) -> None:
    """The early stop of the original depends on the batch; the logits must not, also after
    the refinement (which masks the tokens from the end on)."""
    model = tiny(dec_depth=dec_depth)
    with torch.no_grad():
        model.parseq.head.bias[0] += 2.0  # ends at different steps, so the batch stops early
    images = torch.rand(6, 3, 32, 128)
    with torch.inference_mode():
        batch = model(images=images)["logits"]
        alone = [model(images=images[i : i + 1])["logits"] for i in range(6)]
    for i, single in enumerate(alone):
        steps = min(single.shape[1], batch.shape[1])
        assert torch.allclose(batch[i, :steps], single[0, :steps], atol=1e-5)


@pytest.mark.parametrize(("decode_ar", "refine_iters"), [(True, 0), (False, 2)])
def test_decoding_modes_give_logits_per_step(decode_ar: bool, refine_iters: int) -> None:
    model = tiny(decode_ar=decode_ar, refine_iters=refine_iters)
    with torch.inference_mode():
        logits = model(images=torch.rand(2, 3, 32, 128))["logits"]
    assert logits.shape[0] == 2 and logits.shape[-1] == 11
    assert 1 <= logits.shape[1] <= 7


def test_an_export_has_every_step_and_the_same_logits() -> None:
    """PyTorch cannot export a stop that depends on the data, so an export decodes to the end."""
    model = tiny(refine_iters=0)  # a refinement gives every step
    with torch.no_grad():
        model.parseq.head.bias[0] += 20.0  # the end: the two images stop before the last step
    images = torch.rand(2, 3, 32, 128)
    with torch.no_grad():
        stopped = model(images=images)["logits"]
        exported = torch.export.export(model, (), {"images": images}).module()
        every = exported(images=images)["logits"]
    steps = stopped.shape[1]
    assert steps < every.shape[1] == 7
    assert torch.allclose(every[:, :steps], stopped, atol=1e-5)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="refine_iters"):
        PARSeqModel(refine_iters=-1)
