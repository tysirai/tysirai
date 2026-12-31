"""The decoding of RetinaFace, CenterFace and Ultra-Light, checked with fake networks (no
download): one face in, its box, landmarks and score out, in the pixels of the input image."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")

import tysirai
from tysirai.packs.face import detectors, nodes, recognition
from tysirai.packs.face.detectors import CenterFace, RetinaFace, UltraLight, _anchors, _nms


class FakeNet:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self.outputs = outputs
        self.blob: np.ndarray | None = None

    def setInput(self, blob: np.ndarray) -> None:
        self.blob = blob

    def getUnconnectedOutLayersNames(self) -> tuple[str, ...]:
        return tuple(self.outputs)

    def forward(self, names: list[str]) -> list[np.ndarray]:
        return [self.outputs[n] for n in names]


def _image(h: int, w: int) -> torch.Tensor:
    return torch.zeros(3, h, w, dtype=torch.uint8)


def test_anchors_count_and_first() -> None:
    priors = _anchors(64, 64)
    assert len(priors) == 8 * 8 * 2 + 4 * 4 * 2 + 2 * 2 * 2
    np.testing.assert_allclose(priors[0], (4 / 64, 4 / 64, 16 / 64, 16 / 64))


def test_retinaface_decodes_one_face() -> None:
    n = len(_anchors(64, 64))
    conf = np.zeros((1, n, 2), np.float32)
    conf[0, 0, 1] = 0.9
    node = RetinaFace()
    node._net = FakeNet(
        {
            "loc": np.zeros((1, n, 4), np.float32),
            "conf": conf,
            "landmarks": np.zeros((1, n, 10), np.float32),
        }
    )
    out = node(images=[_image(64, 64)])
    assert out["valid"].tolist() == [[True]]
    np.testing.assert_allclose(out["boxes"][0, 0], (-4, -4, 16, 16), atol=1e-4)
    np.testing.assert_allclose(out["landmarks"][0, 0], np.full((5, 2), 4.0), atol=1e-4)
    assert out["scores"][0, 0] == pytest.approx(0.9)
    blob = node._net.blob
    assert blob.shape == (1, 3, 64, 64)
    assert blob[0, :, 0, 0].tolist() == [-104.0, -117.0, -123.0]  # BGR minus the mean


def test_centerface_decodes_one_face() -> None:
    heat = np.zeros((1, 1, 16, 16), np.float32)
    heat[0, 0, 5, 3] = 0.9
    node = CenterFace()
    node._net = FakeNet(
        {
            "537": heat,
            "538": np.full((1, 2, 16, 16), math.log(2), np.float32),
            "539": np.zeros((1, 2, 16, 16), np.float32),
            "540": np.zeros((1, 10, 16, 16), np.float32),
        }
    )
    out = node(images=[_image(64, 64)])
    assert out["valid"].tolist() == [[True]]
    np.testing.assert_allclose(out["boxes"][0, 0], (10, 18, 8, 8), atol=1e-4)
    np.testing.assert_allclose(out["landmarks"][0, 0], np.tile((10.0, 18.0), (5, 1)), atol=1e-4)


@pytest.mark.parametrize(("version", "loads"), [("4.14.0", 2), ("5.1.0", 1)])
def test_centerface_new_network_per_input_size_on_opencv_4(
    version: str, loads: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCV 4 keeps the shapes of the first input of a network (#447)."""
    import cv2

    monkeypatch.setattr(cv2, "__version__", version)
    made = []

    def load(self: CenterFace) -> FakeNet:
        if self._net is None:
            made.append(1)
            n = 16
            self._net = FakeNet(
                {
                    k: np.zeros((1, c, n, n), np.float32)
                    for k, c in (("537", 1), ("538", 2), ("539", 2), ("540", 10))
                }
            )
        return self._net

    monkeypatch.setattr(CenterFace, "load", load)
    node = CenterFace()
    node(images=[_image(64, 64), _image(64, 64), _image(96, 64)])
    assert len(made) == loads


def test_centerface_rescales_to_input_pixels() -> None:
    heat = np.zeros((1, 1, 16, 8), np.float32)
    heat[0, 0, 5, 3] = 0.9
    node = CenterFace()
    node._net = FakeNet(
        {
            "537": heat,
            "538": np.full((1, 2, 16, 8), math.log(2), np.float32),
            "539": np.zeros((1, 2, 16, 8), np.float32),
            "540": np.zeros((1, 10, 16, 8), np.float32),
        }
    )
    out = node(images=[_image(60, 30)])  # fed at 64 x 32
    assert node._net.blob.shape == (1, 3, 64, 32)
    np.testing.assert_allclose(
        out["boxes"][0, 0], (10 * 30 / 32, 18 * 60 / 64, 8 * 30 / 32, 8 * 60 / 64), atol=1e-4
    )


def test_nms_inclusive_pixels() -> None:
    corners = np.array([[0, 0, 20, 20], [11, 0, 31, 20]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    # inclusive pixels: 10 x 21 / (2 * 441 - 210) = 0.3125; continuous: 0.2903
    assert _nms(corners, scores, 0.3, plus=1.0).tolist() == [0]
    assert _nms(corners, scores, 0.3).tolist() == [0, 1]
    assert _nms(corners, scores, 0.3125, plus=1.0).tolist() == [0, 1]
    assert _nms(corners, scores, 0.3125, plus=1.0, at_threshold=True).tolist() == [0]
    assert _nms(corners[::-1], scores, 0.5, candidates=1).tolist() == [0]
    # Ultra-Light: two 10 x 10 boxes 5.35 apart in a 640 x 480 image, relative coordinates
    small = np.array([[100, 100, 110, 110], [105.35, 100, 115.35, 110]]) / (640, 480, 640, 480)
    assert _nms(small, scores, 0.3).tolist() == [0]
    assert _nms(small, scores, 0.3, eps=1e-5).tolist() == [0, 1]


def test_centerface_suppresses_in_inclusive_pixels() -> None:
    heat = np.zeros((1, 1, 16, 16), np.float32)
    heat[0, 0, 2, 2], heat[0, 0, 2, 5] = 0.9, 0.8  # boxes 0..20 and 12..32 in x
    size = np.full((1, 2, 16, 16), math.log(5), np.float32)  # 20 x 20
    node = CenterFace()
    node._net = FakeNet(
        {
            "537": heat,
            "538": size,
            "539": np.zeros((1, 2, 16, 16), np.float32),
            "540": np.zeros((1, 10, 16, 16), np.float32),
        }
    )
    node.nms_threshold = 0.26  # inclusive 9 x 21 / (2 * 441 - 189) = 0.2727; continuous 0.25
    assert node(images=[_image(64, 64)])["valid"].tolist() == [[True]]


def test_ultralight_decodes_and_suppresses() -> None:
    scores = np.zeros((1, 3, 2), np.float32)
    scores[0, :, 1] = (0.9, 0.8, 0.1)
    boxes = np.array([[[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.41], [0.5, 0.5, 0.6, 0.6]]])
    node = UltraLight()
    node._net = FakeNet({"scores": scores, "boxes": boxes.astype(np.float32)})
    out = node(images=[_image(100, 200), _image(100, 200)])
    assert node._net.blob.shape == (1, 3, 480, 640)
    assert out["valid"].tolist() == [[True], [True]]  # the overlap and the low score are gone
    np.testing.assert_allclose(out["boxes"][0, 0], (20, 20, 40, 20), atol=1e-4)
    assert not out["landmarks"].any()


def test_no_face_and_bad_arguments() -> None:
    node = UltraLight()
    node._net = FakeNet(
        {"scores": np.zeros((1, 2, 2), np.float32), "boxes": np.zeros((1, 2, 4), np.float32)}
    )
    assert node(images=[_image(10, 10)])["valid"].shape == (1, 0)
    with pytest.raises(ValueError, match="host"):
        CenterFace(host="ftp")
    with pytest.raises(ValueError, match="threshold"):
        RetinaFace(score_threshold=1.5)
    with pytest.raises(ValueError, match="revision"):
        UltraLight(revision="main")
    with pytest.raises(ValueError, match="candidates"):
        UltraLight(candidates=0)


def test_the_crop_model_has_the_settings_of_the_age_prefix(tmp_path: Path) -> None:
    """No download: a detector fetches its file at the first image."""
    root = Path(__file__).parents[2] / "catalog"
    configs = root / "configs/face"
    tysirai.build(configs / "YuNet-FaceDet/config.json").save_pretrained(tmp_path)
    crop = tysirai.build(
        configs / "YuNet-FaceCrop/config.json", slots={"detector": f"file://{tmp_path}"}
    )
    nodes_ = crop.document.nodes
    prefix = json.loads((root / "protocols/age/prefixes/yunet-align5-v1.json").read_text("utf-8"))
    assert nodes_["align"].args == prefix["nodes"]["align"]["args"]
    settings = prefix["nodes"]["detect"]["args"]
    assert settings.pop("keep") == "largest"  # `face.KeepOne@1`
    assert settings.items() <= nodes_["det__detect"].args.items()
    assert set(crop.document.outputs) == {"faces", "found", "landmarks"}


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("TYSIRAI_HF_TEST") != "1", reason="set TYSIRAI_HF_TEST=1")
@pytest.mark.parametrize("node", [RetinaFace, CenterFace, UltraLight])
def test_the_pinned_file_loads_and_runs(node: type) -> None:
    detector = node()
    out = detector(images=[_image(120, 160)])  # downloads, checks and loads the real file
    assert out["valid"].shape[0] == 1


def test_the_opencv_models_load_from_a_folder_with_other_letters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCV on Windows cannot open such a path (#955); a small network stands for the models."""
    onnx = pytest.importorskip("onnx")
    h, kind = onnx.helper, onnx.TensorProto.FLOAT
    ends = [h.make_tensor_value_info(n, kind, [1, 1]) for n in ("x", "y")]
    graph = h.make_graph([h.make_node("Relu", ["x"], ["y"])], "g", ends[:1], ends[1:])
    opset = h.make_opsetid("", 13)
    file = tmp_path / "Zoë" / "net.onnx"
    file.parent.mkdir()
    net = h.make_model(graph, opset_imports=[opset], ir_version=8)
    file.write_bytes(net.SerializeToString())
    for module in (nodes, detectors, recognition):
        monkeypatch.setattr(module, "fetch_pinned", lambda *a, **k: file)
    assert nodes.YuNetDetectorAll().load() is not None
    assert UltraLight().load() is not None and CenterFace().load() is not None
    quality = recognition.EDifFIQA()(faces=torch.full((1, 3, 112, 112), 200, dtype=torch.uint8))
    assert quality["quality"].shape == (1,)
