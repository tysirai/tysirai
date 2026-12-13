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
    with pytest.raises(ValueError, match=r"frame sizes.*set size"):
        node(video=[clip(10), clip(10, size=48)])
    sized = SampleOrPad(num_frames=16, size=[32, 32])
    out = sized(video=[clip(10), clip(13, size=48)])["video"]  # one tensor, resized frames
    assert out.shape == (2, 16, 3, 32, 32) and out.dtype == torch.uint8
    assert torch.equal(out[0], node(video=[clip(10)])["video"][0])  # 32 x 32 kept as it is
    with pytest.raises(ValueError, match=r"\[height, width\]"):
        SampleOrPad(size=[32])
    empty = node(video=torch.zeros(0, 13, 3, 32, 32, dtype=torch.uint8))["video"]
    assert empty.shape == (0, 16, 3, 32, 32) and empty.dtype == torch.uint8
    empty = SampleOrPad(num_frames=4, size=[24, 20])(video=torch.zeros(0, 13, 3, 32, 32))
    assert empty["video"].shape == (0, 4, 3, 24, 20)  # the target size, as for a batch


def test_frames_are_picked_before_they_are_resized() -> None:
    from torchvision.transforms.v2.functional import resize

    long = torch.randint(0, 256, (40, 3, 48, 48), dtype=torch.uint8)
    out = SampleOrPad(num_frames=8, size=[24, 24])(video=[long])["video"][0]
    every = resize(long, [24, 24], antialias=True)  # resize all, then sample: the same frames
    assert torch.equal(out, sample_or_pad(every, 8))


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
