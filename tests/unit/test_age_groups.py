"""The image classifier of age groups: the weights and processor of the repository are loaded
at the pinned commit and stay out of the graph, the classes are checked, the output is the
class index, and the FairFace graph fits the age-group blueprint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

import transformers

import tysirai.packs.age  # noqa: F401
from tysirai.core.graph import Graph
from tysirai.core.taxonomy import taxonomy_record
from tysirai.packs.age.groups import ImageClassifier

ROOT = Path(__file__).resolve().parents[2]
REVISION = "0" * 40
LABELS = ["0-9", "10-19", "20+"]


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> ImageClassifier:
    """A node whose repository is a small random ViT (no download)."""
    torch.manual_seed(0)
    config = transformers.ViTConfig(
        image_size=32, patch_size=16, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, num_labels=3, id2label=dict(enumerate(LABELS)),
    )  # fmt: skip
    net = transformers.ViTForImageClassification(config).eval()
    processor = transformers.ViTImageProcessor(size={"height": 32, "width": 32})
    seen = []

    def load(kind):
        def from_pretrained(model: str, revision: str, **kwargs: Any):
            seen.append((kind, model, revision))
            return processor if kind == "processor" else net

        return from_pretrained

    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", load("processor"))
    monkeypatch.setattr(
        transformers.AutoModelForImageClassification, "from_pretrained", load("model")
    )
    node = ImageClassifier("lab/ages", REVISION, LABELS)
    node.seen = seen  # type: ignore[attr-defined]
    node.__dict__["net"] = net  # the test's handle on the network, not a submodule
    return node


def test_output_is_the_most_probable_class(node: ImageClassifier) -> None:
    faces = torch.randint(0, 256, (4, 3, 40, 40), dtype=torch.uint8)
    group = node(faces=faces)["group"]
    processor = transformers.ViTImageProcessor(size={"height": 32, "width": 32})
    x = processor(images=[f.permute(1, 2, 0).numpy() for f in faces], return_tensors="pt")
    expected = node.net(pixel_values=x["pixel_values"]).logits.argmax(-1)  # type: ignore[attr-defined]
    assert group.tolist() == expected.float().tolist()
    assert node.seen == [  # type: ignore[attr-defined]
        ("processor", "lab/ages", REVISION),
        ("model", "lab/ages", REVISION),
    ]
    assert node.state_dict() == {}  # the weights stay out of the model folder


def test_the_classes_of_the_repository_are_checked(node: ImageClassifier) -> None:
    node.labels = ["a", "b", "c"]
    with pytest.raises(ValueError, match="the classes are"):
        node(faces=torch.zeros(1, 3, 32, 32, dtype=torch.uint8))


def test_graph_fits_the_age_group_blueprint() -> None:
    path = ROOT / "catalog/configs/age/FairFace-ViT-Groups-Age/config.json"
    config = json.loads(path.read_text("utf-8"))
    record = taxonomy_record(Graph.build(config))
    assert record.blueprint == "face/age/group@1" and not record.misfit
    labels = config["nodes"]["classifier"]["args"]["labels"]
    assert len(labels) == 9  # the classes of the protocols age/<dataset>-groups


def test_a_local_path_is_refused(tmp_path: Path) -> None:
    node = ImageClassifier(str(tmp_path), REVISION, LABELS)
    with pytest.raises(ValueError, match="local path"):
        node(faces=torch.zeros(1, 3, 32, 32, dtype=torch.uint8))


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="commit"):
        ImageClassifier("lab/ages", "main", LABELS)
    with pytest.raises(ValueError, match="labels"):
        ImageClassifier("lab/ages", REVISION, [])
    with pytest.raises(ValueError, match="dtype"):
        ImageClassifier("lab/ages", REVISION, LABELS, dtype="int8")
