"""The ABINet nodes on small cases: the length rule, the cloze masking of the language model and
the batch independence of the model.

The released model is checked against the original code by its fidelity set (zoo test).
"""

from __future__ import annotations

import pytest
import torch

from tysirai.packs.str.nodes.abinet import ABINetModel, Language


def test_length_is_the_first_end_plus_one() -> None:
    model = ABINetModel.__new__(ABINetModel)
    model.eos_id = 0
    logits = torch.zeros(3, 5, 4)
    for b, row in enumerate([[1, 0, 2, 0, 3], [1, 2, 3, 1, 2], [0, 1, 1, 1, 1]]):
        logits[b, torch.arange(5), torch.tensor(row)] = 1.0
    assert model.lengths(logits).tolist() == [2, 5, 1]


def test_language_model_never_sees_its_own_character_nor_the_padding() -> None:
    torch.manual_seed(0)
    language = Language(6, 5, d_model=16, nhead=2, d_inner=32, layers=2).eval()
    probs = torch.softmax(torch.randn(1, 6, 5), dim=-1)
    lengths = torch.tensor([4])
    with torch.inference_mode():
        base = language(probs, lengths)[1]
        for i in range(6):
            changed = probs.clone()
            changed[0, i] = torch.softmax(torch.randn(5), dim=-1)
            out = language(changed, lengths)[1]
            assert torch.allclose(out[0, i], base[0, i], atol=1e-6)  # its own character
            if i >= 4:  # padding: no position sees it
                assert torch.allclose(out, base, atol=1e-6)


def test_the_language_model_is_exported_to_onnx() -> None:
    """Its location mask has to be made of operations that ONNX has."""
    pytest.importorskip("onnxscript")
    language = Language(6, 5, d_model=16, nhead=2, d_inner=32, layers=1).eval()
    inputs = (torch.softmax(torch.randn(1, 6, 5), dim=-1), torch.tensor([4]))
    assert torch.onnx.export(language, inputs, dynamo=True, verbose=False) is not None


def test_each_image_is_decoded_on_its_own() -> None:
    torch.manual_seed(0)
    model = ABINetModel(iter_size=2).eval()
    images = torch.rand(3, 3, 32, 128) * 2 - 1
    with torch.inference_mode():
        batch = model(images=images)["logits"]
        alone = torch.cat([model(images=images[i : i + 1])["logits"] for i in range(3)])
    assert batch.shape == (3, 26, 95)
    assert torch.allclose(batch, alone, atol=1e-4)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="iter_size"):
        ABINetModel(iter_size=-1)
    with pytest.raises(ValueError, match="d_model"):
        ABINetModel(d_model=256)
