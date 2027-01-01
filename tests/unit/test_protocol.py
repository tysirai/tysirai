"""Protocols: the schema, the STR benchmark, scoring with label fixes, and group averages."""

from __future__ import annotations

import copy

import pytest
import yaml

from tysirai.eval.metrics.text import TextScores
from tysirai.eval.protocol import (
    Protocol,
    ProtocolError,
    load_protocol,
    protocol_path,
)

pytest.importorskip("rapidfuzz")


def base() -> dict:
    path = protocol_path("str/benchmark@v1")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def errors(data: dict) -> list[str]:
    with pytest.raises(ProtocolError) as info:
        Protocol.parse(data)
    return info.value.errors


def test_str_benchmark() -> None:
    p = load_protocol("str/benchmark@v1")
    assert p.ref == "str/benchmark@v1" and p.primary == "word_accuracy"
    assert len(p.datasets) == 18
    groups = {g: [d.name for d in p.datasets if d.group == g] for g in p.groups}
    assert groups["classic"] == ["IIIT5K", "SVT", "IC03", "IC13", "IC15", "SVTP", "CUTE80"]
    assert groups["harder"] == ["SVHN", "COCO-Text-V2", "TextZoom"]
    assert len(groups["u14m"]) == 7 and groups["u14m_extra"] == ["incomplete-ori"]
    assert not p.groups["u14m_extra"].average
    assert p.check_datasets() == []  # every card, split, target and media exists


def test_check_datasets_reports_problems() -> None:
    data = base()
    data["datasets"][0]["split"] = "nothing"
    data["datasets"][1]["dataset"] = "tysirai/Nothing-STR@v1"
    data["target"] = "label"
    problems = Protocol.parse(data).check_datasets()
    assert any("no split 'nothing'" in p for p in problems)
    assert any("Nothing-STR" in p for p in problems)
    assert any("no layer 'label'" in p for p in problems)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(name="benchmark"), "name"),
        (lambda d: d.update(version="1"), "version"),
        (lambda d: d.update(primary="one_minus_ned", metrics=["word_accuracy"]), "primary"),
        (lambda d: d["datasets"].append(dict(d["datasets"][0])), "repeated"),
        (lambda d: d["datasets"][0].update(group="nope"), "not a group"),
        (lambda d: d["groups"].update(extra={"title": "x"}), "no dataset"),
        (lambda d: d["datasets"][0].update(dataset="tysirai/IIIT5K-STR"), "pin a version"),
        (lambda d: d["datasets"][0].update(dataset="tysirai/IIIT5K-STR@latest"), "pin a version"),
        (lambda d: d.update(metrics=["accuracy"]), "metrics"),
        (lambda d: d.update(unknown=1), "unknown"),
        (lambda d: d["normalization"].update(keep="z-a"), "not a character class"),
        (lambda d: d["normalization"].update(keep="a-z]|[0-9"), "one character class"),
        (lambda d: d["normalization"].update(keep="^a"), "one character class"),
    ],
)
def test_invalid(change, message: str) -> None:
    data = copy.deepcopy(base())
    change(data)
    assert any(message in e for e in errors(data))


def test_independent_problems_are_reported_apart() -> None:
    data = base()
    data["name"] = "benchmark"
    data["version"] = "1"
    found = errors(data)
    assert any(e.startswith("name:") for e in found) and any(
        e.startswith("version:") for e in found
    )


def test_score_applies_label_map_then_normalization() -> None:
    p = load_protocol("str/benchmark@v1")
    svhn = next(d for d in p.datasets if d.name == "SVHN")
    scores = p.score(svhn, ["0", "5", "1"], ["10", "5", "7"])
    assert scores.correct == (True, True, False)
    iiit = p.datasets[0]
    assert p.score(iiit, ["molly's"], ["MOLLYS"]).word_accuracy == 1.0
    assert p.score(iiit, ["0"], ["10"]).word_accuracy == 0.0  # no label map outside SVHN


def fake(n: int, acc: float, ned: float) -> TextScores:
    return TextScores(n, acc, ned, (), ())


def test_averages() -> None:
    p = load_protocol("str/benchmark@v1")
    scores = {d.name: fake(10, 0.5, 0.8) for d in p.datasets}
    scores["IIIT5K"] = fake(30, 1.0, 1.0)
    avg = p.averages(scores)
    assert set(avg) == {"classic", "harder", "u14m"}
    assert avg["classic"]["word_accuracy"] == pytest.approx((1.0 + 6 * 0.5) / 7)
    assert avg["classic"]["word_accuracy_weighted"] == pytest.approx((30 + 60 * 0.5) / 90)
    assert avg["harder"]["one_minus_ned"] == pytest.approx(0.8)
    del scores["SVT"]
    with pytest.raises(ProtocolError, match="SVT"):
        p.averages(scores)


def test_protocol_names() -> None:
    with pytest.raises(ProtocolError, match="expected"):
        protocol_path("str/benchmark")
    with pytest.raises(ProtocolError):
        protocol_path("str/benchmark@1")
    with pytest.raises(ProtocolError, match="not found"):
        load_protocol("str/nothing@v1")


AGE = ["agedb", "utkface", "cacd", "fg-net", "imdb-clean", "appa-real"]


def age_base() -> dict:
    return yaml.safe_load(protocol_path("age/agedb@v1").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", AGE)
def test_age_protocols(name: str) -> None:
    p = load_protocol(f"age/{name}@v1")
    assert p.protocol == "protocol/2" and not p.text and p.primary == "mae"
    assert p.prefix is not None and p.prefix_found
    path = p.prefix_path()
    assert path is not None and path.is_file()
    assert p.check_datasets() == []  # every card, split, target and media exists


@pytest.mark.parametrize("name", ["agedb", "utkface", "cacd", "fg-net"])
def test_age_group_protocols_keep_the_samples_of_their_base(name: str) -> None:
    p, base_ = load_protocol(f"age/{name}-groups@v1"), load_protocol(f"age/{name}@v1")
    assert p.task == "face/age/group" and p.prediction == "age:group"
    assert p.primary == "class_accuracy" and p.classes == [0, 3, 10, 20, 30, 40, 50, 60, 70]
    assert p.datasets == base_.datasets and p.prefix == base_.prefix
    assert p.check_datasets() == []


def test_age_folds_follow_the_split_repository() -> None:
    p = load_protocol("age/agedb@v1")
    tests = [d.splits for d in p.datasets]
    assert tests == [
        [f"folder{a}", f"folder{b}"] for a, b in [(8, 9), (0, 1), (2, 3), (3, 4), (4, 5)]
    ]
    appa = load_protocol("age/appa-real@v1")
    assert appa.target == "apparent" and appa.target_std == "apparent_std"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(metrics=["mae", "word_accuracy"]), "not mixed"),
        (lambda d: d.update(metrics=["mae", "epsilon_error"]), "target_std"),
        (lambda d: d.update(protocol="protocol/1"), "need protocol/2"),
        (lambda d: d.update(clip=[5, 1]), "not an interval"),
        (lambda d: d.update(age_groups=[0, 20, 13]), "must increase"),
        (lambda d: d.update(metrics=["mae", "cs@0"]), "no metric of the number family"),
        (lambda d: d["datasets"][0].update(split=["folder8", "folder8"]), "repeats a split"),
        (lambda d: d["datasets"][0].update(label_map={"25": "30"}), "text labels only"),
        (lambda d: d.update(metrics=["mae", "class_accuracy"]), "not mixed with other"),
        (lambda d: d.update(classes=[0, 10]), "only for class_accuracy"),
        (
            lambda d: d.update(metrics=["class_accuracy"], primary="class_accuracy"),
            "need 2 or more",
        ),
        (lambda d: d.update(classes=[0, 10, 5]), "must increase"),
        (lambda d: d.update(by_layers=["gender", "gender"]), "a layer is repeated"),
        (lambda d: d.update(metrics=["cs@5"], primary="cs@5", by_layers=["gender"]), "with mae"),
    ],
)
def test_invalid_age_protocols(change, message: str) -> None:
    data = age_base()
    change(data)
    assert any(message in e for e in errors(data))


def test_by_layers_name_layers_of_the_cards() -> None:
    data = age_base()
    data["by_layers"] = ["gender"]  # AgeDB has a gender layer
    assert Protocol.parse(data).check_datasets() == []
    data["by_layers"] = ["race"]
    assert any("has no layer 'race'" in e for e in Protocol.parse(data).check_datasets())


def test_text_options_are_refused_for_text_metrics() -> None:
    data = base()
    data.update(protocol="protocol/2", clip=[0, 1])
    assert any("numeric metrics" in e for e in errors(data))


def test_averages_of_numbers() -> None:
    from tysirai.eval.metrics.regression import score_numbers

    p = load_protocol("age/agedb@v1")
    scores = {}
    for i, d in enumerate(p.datasets):  # MAE i on split i, with 1 + i samples
        scores[d.name] = score_numbers([float(i)] * (1 + i), [0.0] * (1 + i), metrics=p.metrics)
    avg = p.averages(scores)["splits"]
    assert avg["mae"] == pytest.approx(2.0)  # (0 + 1 + 2 + 3 + 4) / 5
    assert avg["mae_weighted"] == pytest.approx((0 + 2 + 6 + 12 + 20) / 15)
    scores["split0"] = score_numbers([None], [1.0], metrics=p.metrics)
    assert p.averages(scores)["splits"]["mae"] is None  # a test set without a scored sample


def test_a_text_protocol_has_no_prefix() -> None:
    data = base()
    data.update(protocol="protocol/2", prefix={"graph": "p.json", "output": "x"})
    assert any("do not run a prefix" in e for e in errors(data))


def test_the_identity_of_a_protocol_ignores_unused_later_fields() -> None:
    """str/benchmark@v1 keeps the identity its runs recorded with tysirai 0.0.5, before the
    protocol/2 fields; a protocol that uses one of them has it in its identity."""
    from tysirai.runs.store import canonical_hash

    p = load_protocol("str/benchmark@v1")
    assert canonical_hash(p.identity()) == (
        "2f3cc732f17303130225007b3ca22e13bbdf636968d6b75400c13d68211d4285"
    )
    age = load_protocol("age/agedb@v1").identity()
    assert age["clip"] == [0.0, 120.0] and "classes" not in age and "target_std" not in age
    assert "sensitive_inputs" not in age


def test_the_identity_of_a_prefix_ignores_an_unset_valid() -> None:
    from tysirai.eval.protocol import Prefix

    prefix = Prefix(graph="p.json", output="faces", found="found")
    p = load_protocol("age/agedb@v1").model_copy(update={"prefix": prefix})
    assert p.identity()["prefix"] == {"graph": "p.json", "output": "faces", "found": "found"}
    valid = p.model_copy(update={"prefix": prefix.model_copy(update={"valid": "valid"})})
    assert valid.identity()["prefix"]["valid"] == "valid"
