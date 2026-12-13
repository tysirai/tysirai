"""Video preprocessing nodes (#263): frame sampling and padding, and the VideoMAE processor
against the PIL backend of transformers. Synthetic clips only."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.nodes.video import SampleOrPad, VideoMAEProcessor, sample_or_pad


def clip(frames: int, size: int = 32) -> torch.Tensor:
    """Frame i is filled with the value i, so the kept frames can be read back."""
    return torch.arange(frames, dtype=torch.uint8)[:, None, None, None].expand(
        frames, 3, size, size
    )


@pytest.mark.parametrize("frames", [1, 10, 13, 16, 20])
def test_sample_or_pad_keeps_linspace_frames_or_repeats_the_last(frames: int) -> None:
    kept = sample_or_pad(clip(frames), 16)[:, 0, 0, 0].tolist()
    if frames >= 16:
        assert kept == np.linspace(0, frames - 1, 16, dtype=int).tolist()
    else:
        assert kept == [*range(frames), *[frames - 1] * (16 - frames)]


def test_the_node_takes_a_batch_or_a_list_and_refuses_an_empty_clip() -> None:
    node = SampleOrPad(num_frames=16)
    out = node(video=[clip(10), clip(13)])["video"]
    assert out.shape == (2, 16, 3, 32, 32) and out.dtype == torch.uint8
    assert torch.equal(node(video=torch.stack([clip(13), clip(13)]))["video"][1], out[1])
    with pytest.raises(ValueError, match="clip 1"):
        node(video=[clip(10), clip(0)])
    with pytest.raises(ValueError, match="empty list"):
        node(video=[])
    mixed = node(video=[clip(10), clip(13, size=48)])["video"]  # two frame sizes: a list
    assert [tuple(c.shape) for c in mixed] == [(16, 3, 32, 32), (16, 3, 48, 48)]
    empty = node(video=torch.zeros(0, 13, 3, 32, 32, dtype=torch.uint8))["video"]
    assert empty.shape == (0, 16, 3, 32, 32) and empty.dtype == torch.uint8


def test_the_processor_equals_the_pil_backend_of_transformers() -> None:
    pil = pytest.importorskip("transformers.models.videomae").VideoMAEImageProcessorPil
    reference = pil(
        size={"shortest_edge": 224},
        resample=2,
        crop_size={"height": 224, "width": 224},
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    generator = torch.Generator().manual_seed(0)
    for shape in [
        (2, 16, 3, 32, 32),
        (1, 10, 3, 112, 112),
        (1, 4, 3, 32, 48),
        (1, 4, 3, 48, 64),
        (1, 4, 3, 3, 8),
    ]:
        video = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
        got = VideoMAEProcessor()(video=video)["pixels"]
        frames = [v.permute(0, 2, 3, 1).numpy() for v in video]
        want = reference(frames, return_tensors="pt", input_data_format="channels_last")
        want = want["pixel_values"]
        assert got.shape == (shape[0], shape[1], 3, 224, 224) and got.dtype == torch.float32
        assert (got - want).abs().max().item() < 1e-6


def test_a_graph_samples_then_processes_clips() -> None:
    pytest.importorskip("transformers")
    model = GraphModel(
        {
            "schema": "graph/1",
            "inputs": {"clips": "video"},
            "nodes": {
                "sample": {
                    "type": "video.SampleOrPad@1",
                    "args": {"num_frames": 16},
                    "inputs": {"video": "clips"},
                },
                "process": {
                    "type": "video.VideoMAEProcessor@1",
                    "inputs": {"video": "sample:video"},
                },
            },
            "outputs": {"pixels": "process:pixels"},
        }
    )
    assert model(clips=[clip(13), clip(10)])["pixels"].shape == (2, 16, 3, 224, 224)
    small, large = clip(13), clip(10, size=48)
    mixed = model(clips=[small, large])["pixels"]  # resized per clip by the processor
    assert mixed.shape == (2, 16, 3, 224, 224)
    assert torch.equal(mixed[1], model(clips=[large])["pixels"][0])
    with pytest.raises(ValueError, match="clip 1"):
        VideoMAEProcessor()(video=[clip(4), clip(5)])  # two lengths
