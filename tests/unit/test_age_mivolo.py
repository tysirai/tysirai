"""MiVOLO: the port runs, the weights load strictly and stay out of the graph, the
preprocessing follows the original letterbox, and the graph fits the age blueprint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("cv2")
pytest.importorskip("timm")

import tysirai.packs.age  # noqa: F401
from tysirai.core.graph import Graph
from tysirai.core.taxonomy import taxonomy_record
from tysirai.hosts import pinned
from tysirai.packs.age import mivolo as mivolo_module
from tysirai.packs.age.mivolo import MEAN, STD, MiVOLO, MiVOLONet

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    net = MiVOLONet().eval()
    return {f"mivolo.model.{k}": v.half() for k, v in net.net.state_dict().items()}


@pytest.fixture
def node(weights: dict[str, torch.Tensor], monkeypatch: pytest.MonkeyPatch) -> MiVOLO:
    import huggingface_hub
    import safetensors.torch

    seen = {}

    def download(repo: str, filename: str, revision: str) -> str:
        seen.update(repo=repo, filename=filename, revision=revision)
        return "weights"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(pinned, "_digest", lambda path: mivolo_module.MIVOLO_SHA256)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda path: dict(weights))
    node = MiVOLO()
    node.seen = seen  # type: ignore[attr-defined]
    return node


def test_weights_load_strictly_and_are_not_saved(node: MiVOLO) -> None:
    faces = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    with torch.inference_mode():
        years = node(faces=faces)["years"]
    assert years.shape == (2,) and torch.isfinite(years).all()
    assert node.seen == {  # type: ignore[attr-defined]
        "repo": "iitolstykh/mivolo_v2",
        "filename": "model.safetensors",
        "revision": mivolo_module.MIVOLO_REVISION,
    }
    assert list(node.state_dict()) == [] and [n for n, _ in node.named_modules()] == [""]
    assert node.external_size()["parameters"] == 28761054


def test_changed_weights_are_refused(
    weights: dict[str, torch.Tensor], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub
    from safetensors.torch import save_file

    file = tmp_path / "model.safetensors"
    save_file({k: v.contiguous() for k, v in weights.items()}, file)  # fits, other numbers
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: str(file))
    with pytest.raises(ValueError, match="does not match its SHA-256"):
        MiVOLO().load()
    MiVOLO(revision="0" * 40).load()  # no hash is known for another commit


def test_age_scale(node: MiVOLO, monkeypatch: pytest.MonkeyPatch) -> None:
    net = node.load()
    monkeypatch.setattr(type(net), "forward", lambda self, x: torch.tensor([[9.0, 9.0, 0.5]]))
    years = node(faces=torch.zeros(1, 3, 384, 384, dtype=torch.uint8))["years"]
    assert years.tolist() == [0.5 * 122 + 61]  # raw * (max - min) + avg


def test_preprocessing_letterbox_and_person_crop() -> None:
    node = MiVOLO()
    face = torch.full((1, 3, 192, 384), 255, dtype=torch.uint8)  # wide: padded above and below
    x = node.preprocess(face)
    assert x.shape == (1, 6, 384, 384)
    white = (1 - torch.tensor(MEAN)) / torch.tensor(STD)
    black = -torch.tensor(MEAN) / torch.tensor(STD)
    assert torch.allclose(x[0, :3, 192, 10], white, atol=1e-5)
    assert torch.allclose(x[0, :3, 10, 10], black, atol=1e-5)  # border of the letterbox
    assert torch.allclose(x[0, 3:, 100, 100], black, atol=1e-5)  # the missing person crop


def test_graph_fits_the_real_age_blueprint() -> None:
    config = json.loads((ROOT / "catalog/configs/age/MiVOLO-v2-Age/config.json").read_text("utf-8"))
    record = taxonomy_record(Graph.build(config))
    assert record.blueprint == "face/age/real@1" and not record.misfit
    assert record.roles["backbone"][0].method == "mivolo"


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="commit"):
        MiVOLO(revision="main")
    with pytest.raises(ValueError, match="variant"):
        MiVOLO(variant="mivolo_d9")


def test_no_face_gives_no_age_without_loading() -> None:
    from tysirai.packs.age.groups import ImageClassifier

    empty = torch.zeros(0, 3, 224, 224, dtype=torch.uint8)
    assert MiVOLO()(faces=empty)["years"].shape == (0,)
    groups = ImageClassifier("org/model", "0" * 40, ["0-2", "3-9"])
    assert groups(faces=empty)["group"].shape == (0,)
