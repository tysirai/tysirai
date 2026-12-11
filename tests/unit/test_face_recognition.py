"""Face quality, AdaFace embeddings and the gallery (face demo, step D6)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tysirai.packs.face.recognition import AdaFace, EDifFIQA, Gallery, GalleryNumbered, IResNet


def test_the_iresnet_port_has_the_module_names_of_cvlface() -> None:
    net = IResNet(100).eval()
    state = net.state_dict()
    assert len(state) == 917  # the tensors of model.safetensors under `model.net.`
    assert "body.48.res_layer.5.running_var" in state and "output_layer.4.running_var" in state
    with torch.no_grad():
        assert net(torch.zeros(2, 3, 112, 112)).shape == (2, 512)
    with pytest.raises(ValueError, match="layers"):
        IResNet(34)


def test_the_gallery_matches_only_above_the_threshold() -> None:
    gallery = GalleryNumbered(threshold=0.5)
    a, b = torch.eye(4)[:2]
    probe = torch.stack([a, b * 0.6 + torch.eye(4)[2] * 0.8, torch.eye(4)[3]])
    none = gallery(embedding=probe)
    assert none["identity"].tolist() == [-1, -1, -1]  # no gallery: no identity
    assert none["gallery"].tolist() == [0, 0, 0]  # no gallery set yet
    gallery.set_gallery(["ann", "bob"], torch.stack([a, b]) * 3)
    out = gallery(embedding=probe)
    assert out["identity"].tolist() == [0, 1, -1]
    assert out["gallery"].tolist() == [1, 1, 1]  # the first gallery gave these
    assert out["similarity"].tolist() == pytest.approx([1.0, 0.6, 0.0])
    assert not gallery.state_dict() and gallery.names == ["ann", "bob"]
    gallery.set_gallery([], torch.zeros(0, 4))
    after = gallery(embedding=probe)
    assert after["identity"].tolist() == [-1, -1, -1] and after["gallery"].tolist() == [2, 2, 2]
    with pytest.raises(ValueError, match="one name"):
        gallery.set_gallery(["ann"], torch.zeros(2, 4))


def test_a_removed_person_never_matches() -> None:
    gallery = GalleryNumbered(threshold=-1.0)  # every similarity passes
    a = torch.eye(4)[0]
    gallery.set_gallery(["ann", "gone"], torch.stack([a, torch.zeros(4)]))
    assert gallery(embedding=-a[None])["identity"].tolist() == [0]  # not the zero row
    gallery.set_gallery(["gone"], torch.zeros(1, 4))
    out = gallery(embedding=a[None])
    assert out["identity"].tolist() == [-1] and out["similarity"].tolist() == [0.0]


def test_the_released_gallery_keeps_its_outputs() -> None:
    gallery = Gallery(threshold=-1.0)  # face.Gallery@1 as in 0.1.0: no number, no row skipped
    a = torch.eye(4)[0]
    gallery.set_gallery(["ann", "gone"], torch.stack([a, torch.zeros(4)]))
    out = gallery(embedding=-a[None])
    assert set(out) == {"identity", "similarity"} and set(Gallery.outputs) == set(out)
    assert out["identity"].tolist() == [1]  # the zero row (0.0) beats -1.0, as released


def test_no_face_gives_empty_outputs_without_loading() -> None:
    faces = torch.zeros(0, 3, 112, 112, dtype=torch.uint8)
    assert EDifFIQA()(faces=faces)["quality"].shape == (0,)
    assert AdaFace()(faces=faces)["embedding"].shape == (0, 512)


def test_the_demo_stack_composes() -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("supervision")
    from tysirai.core.compose import compose
    from tysirai.core.model import GraphModel

    example = Path(__file__).resolve().parents[2] / "examples" / "stacks" / "face_demo.json"
    stack = compose(example, lambda name: GraphModel(_stand_in(name)))
    names = set(stack.graph.nodes)
    assert {"quality", "embed", "gallery", "track"} <= names


def _stand_in(name: str) -> dict:
    if "FaceDet" in name:
        from tysirai.packs.face.nodes import DETECTIONS

        return {"schema": "graph/1", "inputs": {"images": "image"},
                "nodes": {"d": {"type": "face.YuNetDetector@2", "inputs": {"images": "images"}}},
                "outputs": {k: f"d:{k}" for k in DETECTIONS}}  # fmt: skip
    return {"schema": "graph/1", "inputs": {"images": "face"},
            "nodes": {"m": {"type": "age.MiVOLO@1", "inputs": {"faces": "images"}}},
            "outputs": {"age:years": "m:years"}}  # fmt: skip


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("TYSIRAI_HF_TEST") != "1", reason="set TYSIRAI_HF_TEST=1")
def test_the_pinned_files_load_and_run() -> None:
    faces = torch.randint(0, 255, (2, 3, 112, 112), dtype=torch.uint8)
    assert EDifFIQA()(faces=faces)["quality"].shape == (2,)
    embedding = AdaFace()(faces=faces)["embedding"]
    assert embedding.shape == (2, 512)
    assert embedding.norm(dim=1).tolist() == pytest.approx([1.0, 1.0])
