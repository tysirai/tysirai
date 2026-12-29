"""Weight maps and rebuild repositories: original checkpoint to our weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from packaging.version import Version
from safetensors.torch import save_file

import tysirai.models.cards as cards
import tysirai.models.remap as remap
from tysirai.core.model import CONFIG_NAME, WEIGHTS_NAME, GraphModel
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import CARD_NAME, CardError, check_card, make_card
from tysirai.models.remap import MAP_NAME, RemapError, WeightMap, apply_map, rebuild
from tysirai.models.safety import SAFE_TORCH

LICENSES = {"code": "Apache-2.0", "weights": "Research only", "training_data": "unknown"}
URL = "https://example.org/original.pt"

MAP = {
    "schema": "weight-map/1",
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
    original = {
        "module.proj.module.weight": ours["nodes.proj.module.weight"].t().double(),
        "module.proj.module.bias": ours["nodes.proj.module.bias"].double(),
        "module.head.fc.weight_a": head[:, :4].double(),
        "module.head.fc.weight_b": head[:, 4:].double(),
        "module.head.fc.bias": ours["nodes.head.fc.bias"].double(),
        "module.bn.num_batches_tracked": torch.tensor(5),
    }
    return {name: t.contiguous() for name, t in original.items()}


@pytest.fixture
def model(classifier_doc: dict) -> GraphModel:
    torch.manual_seed(0)
    return GraphModel(classifier_doc)


@pytest.fixture
def ckpt(tmp_path: Path, model: GraphModel) -> Path:
    path = tmp_path / "original.safetensors"
    save_file(original_checkpoint(model.executor.state_dict()), path)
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
        rebuild={"method": "remap", "sources": [source], "map": MAP_NAME},
    ).save(folder)
    return folder


def test_rebuild_reproduces_the_published_weights(
    tmp_path: Path, model: GraphModel, ckpt: Path
) -> None:
    published = model.save_pretrained(tmp_path / "hosted") / WEIGHTS_NAME
    folder = publish(tmp_path, model, ckpt)
    assert check_card(folder).kind == "rebuild"
    weights = rebuild(folder, [ckpt], out=tmp_path / "out")
    assert sha256_file(weights) == sha256_file(published)
    loaded = GraphModel.from_pretrained(tmp_path / "out")
    x = torch.randn(2, 16)
    assert torch.equal(loaded(x=x)["cls:logits"], model(x=x)["cls:logits"])
    assert not list((tmp_path / "out").glob(".*.tmp"))


def test_model_folder_is_never_changed(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    for inside in (folder, folder / "rebuilt"):
        with pytest.raises(ValueError, match="outside the model folder"):
            rebuild(folder, [ckpt], out=inside)
    rebuild(folder, [ckpt], out=tmp_path / "out")
    rebuild(folder, [ckpt], out=tmp_path / "out")  # a retry replaces the same files
    assert check_card(folder).kind == "rebuild"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        CONFIG_NAME,
        WEIGHTS_NAME,
        "tysirai.json",
    ]


def test_failed_replacement_restores_the_previous_output(
    tmp_path: Path, model: GraphModel, ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    folder = publish(tmp_path, model, ckpt)
    out = tmp_path / "out"
    out.mkdir()
    for name in (CONFIG_NAME, "tysirai.json", WEIGHTS_NAME):
        (out / name).write_text(f"previous {name}", encoding="utf-8")
    real = os.replace

    def fail_on_meta(src: object, dst: object) -> None:
        if Path(str(dst)) == out / "tysirai.json" and ".old." not in Path(str(src)).name:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_meta)
    with pytest.raises(OSError, match="disk full"):
        rebuild(folder, [ckpt], out=out)
    assert sorted(p.name for p in out.iterdir()) == [CONFIG_NAME, WEIGHTS_NAME, "tysirai.json"]
    for name in (CONFIG_NAME, "tysirai.json", WEIGHTS_NAME):
        assert (out / name).read_text(encoding="utf-8") == f"previous {name}"


def test_wrong_map_names_the_tensors(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    wmap = {**MAP, "rules": [r for r in MAP["rules"] if "transpose" not in r]}
    folder = publish(tmp_path, model, ckpt, wmap)
    with pytest.raises(RemapError) as info:
        rebuild(folder, [ckpt], out=tmp_path / "out")
    assert info.value.errors == ["nodes.proj.module.weight: shape [16, 8], the graph has [8, 16]"]
    assert not (tmp_path / "out" / WEIGHTS_NAME).exists()

    rules = [dict(r) for r in MAP["rules"]]
    rules[1] = {"rename": {"match": r"module\.(.*)", "to": r"net.\1"}}
    rules[2] = {"transpose": {"match": r"net\.proj\.module\.weight"}}
    folder = publish(tmp_path, model, ckpt, {**MAP, "rules": rules})
    with pytest.raises(RemapError) as info:
        rebuild(folder, [ckpt], out=tmp_path / "out")
    assert info.value.errors[0] == (
        "missing tensors: ['nodes.head.fc.bias', 'nodes.head.fc.weight', "
        "'nodes.proj.module.bias', 'nodes.proj.module.weight']"
    )
    assert info.value.errors[1].startswith("unexpected tensors: ['net.head.fc.bias'")


def test_dtype_mismatch_is_named(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt, {**MAP, "rules": MAP["rules"][:-1]})
    with pytest.raises(RemapError, match=r"nodes\.head\.fc\.bias: dtype torch\.float64"):
        rebuild(folder, [ckpt], out=tmp_path / "out")


def test_wrong_checkpoint_is_refused(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    other = tmp_path / "other.pt"
    torch.save({"state_dict": {}}, other)
    with pytest.raises(RemapError, match=r"other\.pt: does not match the SHA-256 of https"):
        rebuild(folder, [other], out=tmp_path / "out")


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


def test_a_pattern_that_takes_too_long_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A map comes with a model of somebody else; `(a|aa)+b` can run for hours (#958)."""
    monkeypatch.setattr(remap, "MATCH_SECONDS", 0.2)
    slow = WeightMap.parse({"rules": [{"drop": {"match": "x"}}, {"drop": {"match": "(a|aa)+b"}}]})
    names = {"x": torch.zeros(1), "a" * 80 + "c": torch.zeros(1)}
    with pytest.raises(RemapError, match=r"rule 2 \(drop .*takes more than 0.2 s"):
        apply_map(names, slow)


def test_a_repeated_group_with_a_repetition_is_read() -> None:
    """The maps of the published FLAIR models have such a pattern."""
    wmap = WeightMap.parse({"rules": [{"drop": {"match": r"head\.(?:\w+\.)*weight"}}]})
    names = ("head.a.b.weight", "head.weight", "head.bias")
    assert list(apply_map({n: torch.zeros(1) for n in names}, wmap)) == ["head.bias"]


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
        rebuild={"method": "remap", "sources": [{"url": URL, "sha256": "0" * 64}], "map": MAP_NAME},
    ).save(folder)
    with pytest.raises(CardError, match=r"rebuild\.map: .*not a regular expression"):
        check_card(folder)
    data = yaml.safe_load((folder / CARD_NAME).read_text(encoding="utf-8"))
    data["rebuild"]["map"] = "other.yaml"
    (folder / CARD_NAME).write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(CardError, match=r"rebuild\.map: 'other\.yaml' is not a file"):
        check_card(folder)
    with pytest.raises(CardError, match="remap needs sources and map"):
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
        rebuild(folder, [ckpt], out=tmp_path / "out")


@pytest.mark.skipif(
    Version(torch.__version__).release < SAFE_TORCH.release,
    reason="pickle checkpoints are refused with torch below 2.6",
)
def test_rebuild_from_a_pickle_state_dict(tmp_path: Path, model: GraphModel) -> None:
    ckpt = tmp_path / "original.pt"
    state = original_checkpoint(model.executor.state_dict())
    torch.save({"state_dict": state, "epoch": 3}, ckpt)
    folder = publish(tmp_path, model, ckpt, {**MAP, "key": "state_dict"})
    weights = rebuild(folder, [ckpt], out=tmp_path / "out")
    assert GraphModel.from_pretrained(weights.parent).document.task == "cls/toy"


def test_concat_outputs_are_not_overwritten() -> None:
    t = torch.ones(1, 2)
    wmap = WeightMap.parse(
        {"rules": [{"concat": {"match": "(a|b)", "from": [r"\1", "c"], "into": "c"}}]}
    )
    with pytest.raises(RemapError) as info:
        apply_map({"a": t, "b": t, "c": t}, wmap)
    assert info.value.errors == [
        "rule 1 (concat '(a|b)'): ['c'] produced by several groups",
        "rule 1 (concat '(a|b)'): ['c'] used by several groups",
    ]
    one = WeightMap.parse({"rules": [{"concat": {"match": "a", "from": ["a", "b"], "into": "a"}}]})
    assert apply_map({"a": t, "b": t}, one)["a"].shape == (2, 2)  # replaces its own part


def test_files_are_used_as_checked(
    tmp_path: Path, model: GraphModel, ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = publish(tmp_path, model, ckpt)
    real = cards.check_card

    def then_change(path: Path, **kwargs: object) -> object:
        card = real(path, **kwargs)
        (Path(path) / MAP_NAME).write_text("rules: []\n", encoding="utf-8")
        return card

    monkeypatch.setattr(cards, "check_card", then_change)
    with pytest.raises(
        RemapError, match=r"weight_map\.yaml: does not match its SHA-256 in the card"
    ):
        rebuild(folder, [ckpt], out=tmp_path / "out")


def test_failed_rebuild_keeps_the_previous_output(
    tmp_path: Path, model: GraphModel, ckpt: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / CONFIG_NAME).write_text("previous", encoding="utf-8")
    folder = publish(tmp_path, model, ckpt, {**MAP, "rules": MAP["rules"][:-1]})
    with pytest.raises(RemapError, match="dtype"):
        rebuild(folder, [ckpt], out=out)
    assert sorted(p.name for p in out.iterdir()) == [CONFIG_NAME]
    assert (out / CONFIG_NAME).read_text(encoding="utf-8") == "previous"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["files"].update({CONFIG_NAME: "0" * 64}), r"SHA-256 of config\.json"),
        (lambda m: m["files"].update({"extra.bin": "0" * 64}), r"records \['config"),
        (lambda m: m.update(nodes=[]), r"node types \[\], the graph has"),
    ],
)
def test_metadata_must_fit_the_rebuilt_folder(
    tmp_path: Path, model: GraphModel, ckpt: Path, change, message: str
) -> None:
    import json

    folder = publish(tmp_path, model, ckpt)
    meta = json.loads((folder / "tysirai.json").read_text(encoding="utf-8"))
    change(meta)
    (folder / "tysirai.json").write_text(json.dumps(meta), encoding="utf-8")
    make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        rebuild={
            "method": "remap",
            "sources": [{"url": URL, "sha256": sha256_file(ckpt)}],
            "map": MAP_NAME,
        },
    ).save(folder)
    with pytest.raises(RemapError, match=message):
        rebuild(folder, [ckpt], out=tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


TWO_FILES_MAP = {
    "schema": "weight-map/1",
    "rules": [
        {"rename": {"match": r"P\.(.*)", "to": r"nodes.proj.module.\1"}},
        {"rename": {"match": r"H\.(.*)", "to": r"nodes.head.fc.\1"}},
        {"transpose": {"match": r"nodes\.proj\.module\.weight"}},
        {"cast": {"match": ".*", "dtype": "float32"}},
    ],
}


def two_files(tmp_path: Path, model: GraphModel) -> list[Path]:
    """The weights of `model` in two original files that use the same tensor names."""
    ours = model.executor.state_dict()
    parts = {
        "proj.safetensors": {
            "weight": ours["nodes.proj.module.weight"].t().double().contiguous(),
            "bias": ours["nodes.proj.module.bias"].double(),
        },
        "head.safetensors": {
            "weight": ours["nodes.head.fc.weight"].double(),
            "bias": ours["nodes.head.fc.bias"].double(),
        },
    }
    paths = []
    for name, tensors in parts.items():
        save_file(tensors, tmp_path / name)
        paths.append(tmp_path / name)
    return paths


def publish_sources(
    tmp_path: Path, model: GraphModel, paths: list[Path], prefixes: list[str | None]
) -> Path:
    folder = model.save_pretrained(tmp_path / "pub")
    (folder / WEIGHTS_NAME).unlink(missing_ok=True)
    (folder / MAP_NAME).write_text(yaml.safe_dump(TWO_FILES_MAP), encoding="utf-8")
    sources = [
        {"url": f"{URL}/{p.name}", "sha256": sha256_file(p), **({"prefix": x} if x else {})}
        for p, x in zip(paths, prefixes, strict=True)
    ]
    make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        rebuild={"method": "remap", "sources": sources, "map": MAP_NAME},
    ).save(folder)
    return folder


def test_rebuild_from_several_files_with_prefixes(tmp_path: Path, model: GraphModel) -> None:
    published = model.save_pretrained(tmp_path / "hosted") / WEIGHTS_NAME
    paths = two_files(tmp_path, model)
    folder = publish_sources(tmp_path, model, paths, ["P.", "H."])
    card = check_card(folder)
    assert card.rebuild is not None and card.rebuild.sources is not None
    assert [s.prefix for s in card.rebuild.sources] == ["P.", "H."]
    weights = rebuild(folder, paths, out=tmp_path / "out")
    assert sha256_file(weights) == sha256_file(published)


def test_several_files_in_the_wrong_order_or_number(tmp_path: Path, model: GraphModel) -> None:
    paths = two_files(tmp_path, model)
    folder = publish_sources(tmp_path, model, paths, ["P.", "H."])
    with pytest.raises(RemapError) as info:
        rebuild(folder, paths[::-1], out=tmp_path / "out")
    assert info.value.errors == [
        f"head.safetensors: does not match the SHA-256 of {URL}/proj.safetensors",
        f"proj.safetensors: does not match the SHA-256 of {URL}/head.safetensors",
    ]
    with pytest.raises(RemapError, match="1 checkpoints given, the card lists 2 sources"):
        rebuild(folder, paths[:1], out=tmp_path / "out")
    with pytest.raises(TypeError, match="a list of paths"):
        rebuild(folder, paths[0], out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_names_given_by_two_files_are_refused(tmp_path: Path, model: GraphModel) -> None:
    paths = two_files(tmp_path, model)
    folder = publish_sources(tmp_path, model, paths, [None, None])
    with pytest.raises(RemapError) as info:
        rebuild(folder, paths, out=tmp_path / "out")
    assert info.value.errors == [
        "'bias' is given by proj.safetensors and head.safetensors",
        "'weight' is given by proj.safetensors and head.safetensors",
    ]


def test_card_needs_at_least_one_source(tmp_path: Path, model: GraphModel, ckpt: Path) -> None:
    folder = publish(tmp_path, model, ckpt)
    with pytest.raises(CardError, match=r"rebuild\.sources: List should have at least 1 item"):
        make_card(
            folder,
            name="tysirai/toy",
            version="v1",
            licenses=LICENSES,
            rebuild={"method": "remap", "sources": [], "map": MAP_NAME},
        )
    with pytest.raises(CardError, match=r"rebuild\.sources\.0\.prefix"):
        make_card(
            folder,
            name="tysirai/toy",
            version="v1",
            licenses=LICENSES,
            rebuild={
                "method": "remap",
                "sources": [{"url": URL, "sha256": "0" * 64, "prefix": ""}],
                "map": MAP_NAME,
            },
        )
