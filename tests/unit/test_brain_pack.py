"""The brain pack: the probe recipes and the staging script (#586)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("timm")

import tysirai.packs.brain
import tysirai.packs.cxr  # noqa: F401  (the CLIP nodes)


def script(name: str = "brain_models") -> ModuleType:
    path = Path(__file__).parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_probe_recipes_train_on_folds_2_to_5_and_hold_out_patients() -> None:
    from importlib.resources import files

    from tysirai.train.probe import load_probe_recipe

    folder = files("tysirai.packs.brain") / "recipes"
    names = sorted(p.name for p in folder.iterdir())
    assert names == [f"{s}-figshare-v1.yaml" for s in sorted(script().RECIPES.values())]
    for name in names:
        recipe = load_probe_recipe(Path(str(folder / name)))
        assert [s.split for s in recipe.data.train] == ["fold2", "fold3", "fold4", "fold5"]
        assert not recipe.data.val  # fold 1 is the test fold of brain/figshare@v1
        assert recipe.holdout_group == "^([^/]+)/"  # the patient folder of the sample id
        assert (recipe.data.target, recipe.classes, recipe.select) == (
            "tumor", 3, "balanced_accuracy",
        )  # fmt: skip


def test_the_biomedclip_encoder_graph_publishes_tagged_features() -> None:
    from tysirai.core.graph import Graph

    graph = Graph.build(script().encoder_graph())  # raises GraphError on any problem
    assert graph is not None  # an untagged output would have raised


def test_probe_staging_takes_only_a_fit_of_a_brain_recipe() -> None:
    module = script()

    def record(splits: list[str], group: str | None = "^([^/]+)/", classes: int = 3) -> dict:
        data = {
            "train": [{"dataset": module.DATASET, "split": s} for s in splits],
            "val": [],
            "target": "tumor",
        }
        return {"recipe": {"data": data, "holdout_group": group, "classes": classes}}

    module.check_fit(record(module.TRAIN))
    for wrong in (
        record(["fold1", "fold2", "fold3", "fold4"]),  # trained on the test fold
        record(module.TRAIN, group=None),  # holdout by slice, so patients cross it
        record(module.TRAIN, classes=4),
    ):
        with pytest.raises(SystemExit):
            module.check_fit(wrong)


def test_the_zero_shot_graph_scores_the_three_tumor_types_in_the_order_of_the_protocol() -> None:
    import tysirai.packs.histo  # noqa: F401  (histo.ZeroShot@1)
    from tysirai.core.graph import Graph
    from tysirai.packs.brain import TUMORS

    module = script("brain_biomedclip")
    Graph.build(module.graph())  # raises GraphError on any problem
    assert [c.removesuffix(" tumor") for c in module.CLASSES] == list(TUMORS)


def test_the_resnet_encoder_gives_the_pooled_features_of_torchvision() -> None:
    import torch
    import torchvision

    from tysirai.packs.brain.nodes import ResNetEncoder

    node = ResNetEncoder("resnet18").eval()
    reference = torchvision.models.resnet18(weights=None).eval()
    reference.load_state_dict({**reference.state_dict(), **node.net.state_dict()})
    pixels = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        expected = torch.nn.Sequential(*list(reference.children())[:9])(pixels).flatten(1)
        assert torch.equal(node(pixels=pixels)["features"], expected)
    with pytest.raises(ValueError, match="arch must be one of"):
        ResNetEncoder("vgg16")


def test_the_radimagenet_keys_are_renamed_to_torchvision(tmp_path: Path) -> None:
    import hashlib

    import torch
    import torchvision

    module = script()
    net = torchvision.models.resnet50(weights=None)
    backbone = torch.nn.Sequential(*list(net.children())[:9])
    state = {f"backbone.{k}": v for k, v in backbone.state_dict().items()}
    file = tmp_path / "ResNet50.pt"
    torch.save(state, file)
    module.RADIMAGENET_SHA256 = hashlib.sha256(file.read_bytes()).hexdigest()
    renamed = module.radimagenet_weights(file)
    net.fc = torch.nn.Identity()
    assert net.load_state_dict(renamed, strict=True)  # every key of the network, no other
    torch.save({**state, "fc.weight": torch.zeros(1)}, file)
    module.RADIMAGENET_SHA256 = hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match=r"unexpected key fc\.weight"):
        module.radimagenet_weights(file)
    with pytest.raises(SystemExit, match="SHA-256"):
        module.RADIMAGENET_SHA256 = "0" * 64
        module.radimagenet_weights(file)


def test_the_radimagenet_encoder_graph_builds() -> None:
    import tysirai.packs.histo  # noqa: F401  (histo.Preprocess@1)
    from tysirai.core.graph import Graph

    assert Graph.build(script().radimagenet_graph()) is not None
