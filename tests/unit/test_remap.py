"""Weight maps and rebuild repositories: original checkpoint to our weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from tysirai.core.model import WEIGHTS_NAME, GraphModel
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import CARD_NAME, CardError, check_card, make_card
from tysirai.models.remap import MAP_NAME, RemapError, WeightMap, apply_map, rebuild

LICENSES = {"code": "Apache-2.0", "weights": "Research only", "training_data": "unknown"}
URL = "https://example.org/original.pt"

MAP = {
    "schema": "weight-map/1",
    "key": "state_dict",
    "rules": [
        {"drop": {"match": r".*\.num_batches_tracked"}},
        {"rename": {"match": r"module\.(.*)", "to": r"nodes.\1"}},
        {"transpose": {"match": r"nodes\.proj\.module\.weight", "dims": [0, 1]}},
        {
            "concat": {
                "match": r"(.*)\.weight_a",
                "from": [r"\1.weight_a", r"\1.weight_b"],
                "into": r"\1.weight",
                "dim": 1,
            }
        },
        {"cast": {"match": ".*", "dtype": "float32"}},
    ],
}


def original_checkpoint(ours: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The state dict of `ours` as another project would store it."""
    head = ours["nodes.head.fc.weight"]
    return {
        "module.proj.module.weight": ours["nodes.proj.module.weight"].t().double(),
        "module.proj.module.bias": ours["nodes.proj.module.bias"].double(),
        "module.head.fc.weight_a": head[:, :4].double(),
        "module.head.fc.weight_b": head[:, 4:].double(),
        "module.head.fc.bias": ours["nodes.head.fc.bias"].double(),
        "module.bn.num_batches_tracked": torch.tensor(5),
    }


@pytest.fixture
def model(classifier_doc: dict) -> GraphModel:
    torch.manual_seed(0)
    return GraphModel(classifier_doc)


@pytest.fixture
def ckpt(tmp_path: Path, model: GraphModel) -> Path:
    path = tmp_path / "original.pt"
    torch.save({"state_dict": original_checkpoint(model.executor.state_dict()), "epoch": 3}, path)
    return path


def publish(tmp_path: Path, model: GraphModel, ckpt: Path, wmap: dict = MAP) -> Path:
    """A rebuild folder as a maintainer publishes it: the weights removed, map and card added."""
    folder = model.save_pretrained(tmp_path / "pub")
    (folder / WEIGHTS_NAME).unlink()
    (folder / MAP_NAME).write_text(yaml.safe_dump(wmap), encoding="utf-8")
    source = {"url": URL, "sha256": sha256_file(ckpt)}
    make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        rebuild={"method": "remap", "source": source, "map": MAP_NAME},
    ).save(folder)
    return folder


def test_rebuild_reproduces_the_published_weights(
    tmp_path: Path, model: GraphModel, ckpt: Path
) -> None:
    published = model.save_pretrained(tmp_path / "hosted") / WEIGHTS_NAME
    folder = publish(tmp_path, model, ckpt)
    assert check_card(folder).kind == "rebuild"
    weights = rebuild(folder, ckpt, out=tmp_path / "out")
    assert sha256_file(weights) == sha256_file(published)
    loaded = GraphModel.from_pretrained(tmp_path / "out")
    x = torch.randn(2, 16)
    assert torch.equal(loaded(x=x)["cls:logits"], model(x=x)["cls:logits"])
    assert not list((tmp_path / "out").glob(".*.tmp"))


def test_rebuild_in_place(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    rebuild(folder, ckpt)
    assert GraphModel.from_pretrained(folder).document.task == "cls/toy"


def test_wrong_map_names_the_tensors(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    wmap = {**MAP, "rules": [r for r in MAP["rules"] if "transpose" not in r]}
    folder = publish(tmp_path, model, ckpt, wmap)
    with pytest.raises(RemapError) as info:
        rebuild(folder, ckpt, out=tmp_path / "out")
    assert info.value.errors == ["nodes.proj.module.weight: shape [16, 8], the graph has [8, 16]"]
    assert not (tmp_path / "out" / WEIGHTS_NAME).exists()

    rules = [dict(r) for r in MAP["rules"]]
    rules[1] = {"rename": {"match": r"module\.(.*)", "to": r"net.\1"}}
    rules[2] = {"transpose": {"match": r"net\.proj\.module\.weight"}}
    folder = publish(tmp_path, model, ckpt, {**MAP, "rules": rules})
    with pytest.raises(RemapError) as info:
        rebuild(folder, ckpt)
    assert info.value.errors[0] == (
        "missing tensors: ['nodes.head.fc.bias', 'nodes.head.fc.weight', "
        "'nodes.proj.module.bias', 'nodes.proj.module.weight']"
    )
    assert info.value.errors[1].startswith("unexpected tensors: ['net.head.fc.bias'")


def test_dtype_mismatch_is_named(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt, {**MAP, "rules": MAP["rules"][:-1]})
    with pytest.raises(RemapError, match=r"nodes\.head\.fc\.bias: dtype torch\.float64"):
        rebuild(folder, ckpt)


def test_wrong_checkpoint_is_refused(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    other = tmp_path / "other.pt"
    torch.save({"state_dict": {}}, other)
    with pytest.raises(RemapError, match=r"other\.pt: does not match the SHA-256 of https"):
        rebuild(folder, other)


def test_rule_that_matches_nothing(model: GraphModel) -> None:
    wmap = WeightMap.parse({"rules": [{"drop": {"match": "absent"}}]})
    with pytest.raises(RemapError, match=r"rule 1 \(drop 'absent'\): matches no tensor"):
        apply_map(model.executor.state_dict(), wmap)


def test_split_and_collisions() -> None:
    qkv = torch.arange(12.0).reshape(6, 2)
    wmap = WeightMap.parse(
        {
            "rules": [
                {
                    "split": {
                        "match": r"(.*)\.qkv",
                        "into": [r"\1.q", r"\1.k", r"\1.v"],
                    }
                }
            ]
        }
    )
    out = apply_map({"attn.qkv": qkv}, wmap)
    assert torch.equal(out["attn.k"], qkv[2:4]) and set(out) == {"attn.q", "attn.k", "attn.v"}
    uneven = WeightMap.parse(
        {"rules": [{"split": {"match": "w", "into": ["a", "b"], "sizes": [1, 5]}}]}
    )
    assert apply_map({"w": qkv}, uneven)["b"].shape == (5, 2)
    with pytest.raises(RemapError, match="has 6 along dim 0, not 4 equal parts"):
        apply_map(
            {"w": qkv},
            WeightMap.parse({"rules": [{"split": {"match": "w", "into": list("abcd")}}]}),
        )
    clash = WeightMap.parse({"rules": [{"rename": {"match": "a", "to": "b"}}]})
    with pytest.raises(RemapError, match="'b' already exists"):
        apply_map({"a": qkv, "b": qkv}, clash)


def test_invalid_maps() -> None:
    with pytest.raises(RemapError, match="not a regular expression"):
        WeightMap.parse({"rules": [{"drop": {"match": "("}}]})
    with pytest.raises(RemapError, match=r"rules\.0"):
        WeightMap.parse({"rules": [{"explode": {"match": "x"}}]})
    with pytest.raises(RemapError, match="schema"):
        WeightMap.parse({"schema": "weight-map/9"})


def test_card_checks_for_rebuild(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    data = yaml.safe_load((folder / CARD_NAME).read_text(encoding="utf-8"))
    data.pop("rebuild")
    (folder / CARD_NAME).write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(CardError, match="rebuild: a rebuild model says how"):
        check_card(folder)
    (folder / MAP_NAME).write_text("rules: [{drop: {match: '('}}]\n", encoding="utf-8")
    make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        rebuild={"method": "remap", "source": {"url": URL, "sha256": "0" * 64}, "map": MAP_NAME},
    ).save(folder)
    with pytest.raises(CardError, match=r"rebuild\.map: .*not a regular expression"):
        check_card(folder)
    data = yaml.safe_load((folder / CARD_NAME).read_text(encoding="utf-8"))
    data["rebuild"]["map"] = "other.yaml"
    (folder / CARD_NAME).write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(CardError, match=r"rebuild\.map: 'other\.yaml' is not a file"):
        check_card(folder)
    with pytest.raises(CardError, match="remap needs source and map"):
        make_card(
            folder, name="tysirai/toy", version="v1", licenses=LICENSES, rebuild={"method": "remap"}
        )


def test_remake_is_declared_only(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    (folder / "recipe.yaml").write_text("epochs: 1\n", encoding="utf-8")
    make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        rebuild={"method": "remake", "recipe": "recipe.yaml"},
    ).save(folder)
    with pytest.raises(NotImplementedError, match="comes with the trainer"):
        rebuild(folder, ckpt)
