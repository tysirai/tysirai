"""The MAERec nodes on small cases: the postprocessor of MMOCR, the decoding on random weights,
and the image options it needs (BGR, bilinear without antialiasing). The released model is
checked against the original code by its fidelity set (zoo test)."""

from __future__ import annotations

import pytest
import torch

from tysirai.core.registry import REGISTRY
from tysirai.packs.str.nodes.maerec import MAERecModel, MAERecTokenizer

pytest.importorskip("timm")


def one_hot(rows: list[list[int]], classes: int, high: float = 6.0) -> torch.Tensor:
    out = torch.zeros(len(rows), len(rows[0]), classes)
    for b, row in enumerate(rows):
        for t, k in enumerate(row):
            out[b, t, k] = high
    return out


def test_tokenizer_skips_padding_stops_at_the_end_and_writes_unknown() -> None:
    # characters "ab": end 2, padding 3, unknown 4
    out = MAERecTokenizer(characters="ab")(
        logits=one_hot([[0, 3, 4, 1, 2, 0], [2, 0, 0, 0, 0, 0]], 5)
    )
    assert out["labels"] == ["a<UKN>b", ""]
    step = torch.softmax(one_hot([[0]], 5)[0, 0], dim=-1).max()
    assert torch.allclose(out["scores"], torch.stack([step, torch.tensor(0.0)]))


def test_tokenizer_rejects_another_number_of_classes() -> None:
    with pytest.raises(ValueError, match="expected 5"):
        MAERecTokenizer(characters="ab")(logits=torch.zeros(1, 2, 6))


def tiny(**kwargs: object) -> MAERecModel:
    torch.manual_seed(0)
    model = MAERecModel(
        embed_dim=32, depth=1, num_heads=2, characters="abc", n_layers=2, n_head=2,
        d_inner=64, d_k=16, d_v=16, max_seq_len=6, **kwargs,  # type: ignore[arg-type]
    )  # fmt: skip
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    return model.eval()


def test_each_image_is_decoded_on_its_own() -> None:
    """The early stop depends on the batch; the steps of each image must not."""
    model = tiny()
    with torch.no_grad():
        model.decoder.classifier.bias[3] += 2.0  # the end: images stop at different steps
    images = torch.rand(6, 3, 32, 128)
    with torch.inference_mode():
        batch = model(images=images)["logits"]
        alone = [model(images=images[i : i + 1])["logits"] for i in range(6)]
    for i, single in enumerate(alone):
        steps = min(single.shape[1], batch.shape[1])
        assert torch.allclose(batch[i, :steps], single[0, :steps], atol=1e-5)


def test_steps_match_the_whole_sequence_attention() -> None:
    """Attending over the tokens up to the step equals the original's attention over the
    whole padded sequence (the later positions are masked)."""
    model = tiny()
    memory = torch.randn(2, 5, 32)
    tokens = torch.tensor([[3, 0, 1, 4, 4, 4, 4], [3, 2, 4, 4, 4, 4, 4]])
    with torch.inference_mode():
        full = model.decoder.attend(tokens, memory)
        for step in range(tokens.shape[1]):
            part = model.decoder.attend(tokens[:, : step + 1], memory)
            assert torch.allclose(part[:, step], full[:, step], atol=1e-5)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="d_k"):
        MAERecModel(embed_dim=32, depth=1, num_heads=2, d_k=8, d_v=16, n_head=2)
    with pytest.raises(ValueError, match="max_seq_len"):
        MAERecModel(embed_dim=32, depth=1, num_heads=2, d_k=16, d_v=16, n_head=2, max_seq_len=0)


def test_image_processor_bgr_and_bilinear_without_antialiasing() -> None:
    build = REGISTRY.resolve("str.ImageProcessor@1").build
    image = (
        torch.arange(2 * 4 * 3, dtype=torch.float32)
        .view(1, 3, 2, 4)
        .repeat_interleave(2, dim=2)
        .repeat_interleave(2, dim=3)
    )  # (1, 3, 4, 8): 2 x 2 blocks
    args = {"image_size": [2, 4], "channels_size": 3}
    rgb = build({**args, "resize_method": "bilinear_cv2"})(images=image)["pixels"]
    # half-pixel centres on 2 x 2 blocks fall between equal pixels: the blocks come back
    torch.testing.assert_close(rgb * 255, image[:, :, ::2, ::2])
    bgr = build({**args, "resize_method": "bilinear_cv2", "channel_order": "bgr"})(images=image)
    torch.testing.assert_close(bgr["pixels"], rgb.flip(1))
    with pytest.raises(ValueError, match="channel_order"):
        build({**args, "channels_size": 1, "channel_order": "bgr"})
