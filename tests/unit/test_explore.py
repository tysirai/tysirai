"""The prediction explorer (`tysirai runs show`): samples of a run joined with their media and
per-sample values; the FiftyOne dataset when FiftyOne is installed."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_evaluator import env, run  # noqa: F401  (fixtures shared with the evaluator tests)
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.runs.explore import ExploreError, build, dataset_name, kind, samples


def explore(env: dict[str, Any], made: Any) -> tuple[Any, list[Any]]:  # noqa: F811
    media = env["tmp"] / "media"
    return samples(made, catalogs=env["catalogs"], media=media, protocol=env["protocol"])


def test_samples_join_predictions_media_and_scores(env: dict[str, Any]) -> None:  # noqa: F811
    made = run(env)
    protocol, items = explore(env, made)
    assert kind(protocol) == "text" and len(items) == 7
    assert [s.dataset for s in items] == ["A"] * 4 + ["B"] * 3
    for s in items:
        path = Path(s.filepath)
        assert path.is_file() and path.suffix == ".png" and env["tmp"] / "media" in path.parents
    # the reader reads CAT DOG OWL EMU, then YAK CAT DOG; B's third label is COW
    correct = {(s.dataset, s.sample_id): s.values["correct"] for s in items}
    assert correct == {
        ("A", "a/0"): True, ("A", "a/1"): True, ("A", "a/2"): True, ("A", "a/3"): True,
        ("B", "b/0"): True, ("B", "b/1"): True, ("B", "b/2"): False,
    }  # fmt: skip
    before = {s.filepath: Path(s.filepath).stat().st_mtime_ns for s in items}
    _, again = explore(env, made)  # the images are written once
    assert {s.filepath: Path(s.filepath).stat().st_mtime_ns for s in again} == before


def test_a_sample_missing_from_the_copy_is_refused(env: dict[str, Any]) -> None:  # noqa: F811
    made = run(env)
    path = made.path / "predictions" / "A.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "sample_id": "a/99"})
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ExploreError, match="not in the local copy"):
        explore(env, made)


def test_dataset_names_take_run_ids_only() -> None:
    assert dataset_name("0123456789abcdef") == "tysirai-0123456789abcdef"
    assert dataset_name("0" * 16, "f" * 16) == f"tysirai-{'0' * 16}-vs-{'f' * 16}"
    with pytest.raises(ValueError):
        dataset_name("../x")


def test_runs_show_without_fiftyone_says_how_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fiftyone", None)  # import fiftyone fails
    result = CliRunner().invoke(app, ["runs", "show", "0123456789abcdef"])
    assert result.exit_code == 2 and "tysirai[ui]" in result.output


def test_a_run_needs_its_own_copy_and_a_valid_card_hash(env: dict[str, Any]) -> None:  # noqa: F811
    made = run(env)
    data = made.record["identity"]["data"]
    data[0]["files"][0][1] = "0" * 64  # another file than the local one
    with pytest.raises(ExploreError, match="not the one of the run"):
        explore(env, made)
    data[0]["card_sha256"] = "../../outside"
    with pytest.raises(ExploreError, match="no valid card_sha256"):
        explore(env, made)


def test_age_groups_show_classes() -> None:
    pytest.importorskip("fiftyone")
    from types import SimpleNamespace

    from tysirai.runs.explore import Sample, _label, _score

    protocol = SimpleNamespace(classes=[0, 3, 10, 20])
    records = [{"prediction": 2, "label": 12.0}, {"prediction": 3, "label": 9.0}]
    out = [Sample("D", str(i), "x.png", r["label"], r["prediction"]) for i, r in enumerate(records)]
    _score(protocol, None, records, out, "groups")  # type: ignore[arg-type]
    assert [(s.values["correct"], s.values["one_off"]) for s in out] == [
        (True, True),
        (False, False),
    ]
    assert _label(protocol, "groups", 12.0, None, truth=True).label == "10-19"  # type: ignore[arg-type]
    assert _label(protocol, "groups", 3, None).label == "20+"  # type: ignore[arg-type]


def test_the_fiftyone_dataset_of_two_runs(env: dict[str, Any]) -> None:  # noqa: F811
    import copy

    fo = pytest.importorskip("fiftyone")
    made = run(env)
    protocol, items = explore(env, made)
    other = copy.deepcopy(items)
    other[0].prediction, other[0].values["correct"] = "DOG", False  # run b fails a/0
    other[1].values["correct"] = None  # and has no value on a/1
    name = f"tysirai-test-{uuid.uuid4().hex}"
    dataset = build(protocol, items, name, {"run": made.id}, other)
    try:
        assert len(dataset) == 7 and dataset.info == {"run": made.id}
        first = dataset.first()
        assert first.ground_truth == "CAT" and first.prediction == "CAT" and first.correct
        assert dataset.count_values("agree") == {True: 5, False: 1, None: 1}
        assert dataset.match({"sample_id": "a/0"}).first().agree is False
        assert set(dataset.distinct("dataset")) == {"A", "B"}
    finally:
        fo.delete_dataset(name)


def test_numbers_are_scored_as_the_protocol_clips() -> None:
    from types import SimpleNamespace

    from tysirai.runs.explore import Sample, _score

    records: list[dict[str, Any]] = [
        {"prediction": 120.0, "label": 90},
        {"prediction": 30.0, "label": 33, "found": False},  # no face: not scored
        {"prediction": None, "label": 20},
    ]
    out = [Sample("D", str(i), "x.png", r["label"], r["prediction"]) for i, r in enumerate(records)]
    _score(SimpleNamespace(clip=(0, 100)), None, records, out, "number")  # type: ignore[arg-type]
    assert [s.values["abs_error"] for s in out] == [10.0, None, None]
    assert [s.values["found"] for s in out] == [True, False, True]


def test_boxes_are_given_relative_to_the_image() -> None:
    pytest.importorskip("fiftyone")
    from tysirai.runs.explore import _label

    truth = _label(None, "detection", [[10, 20, 30, 40]], (100, 200), truth=True)  # type: ignore[arg-type]
    assert truth.detections[0].bounding_box == [0.1, 0.1, 0.3, 0.2]
    found = _label(None, "detection", [[10, 20, 30, 40, 0.9]], (100, 200))  # type: ignore[arg-type]
    assert found.detections[0].confidence == 0.9
    flat = _label(None, "detection", [10, 20, 30, 40], (100, 200), truth=True)  # type: ignore[arg-type]
    assert flat.detections[0].bounding_box == [0.1, 0.1, 0.3, 0.2]


@pytest.mark.parametrize(
    ("path", "shown"),
    [
        ("age/agedb-v1.yaml", "number"),
        ("age/agedb-groups-v1.yaml", "groups"),
        ("str/benchmark-v1.yaml", "text"),
        ("seg/isic2018-v1.yaml", None),
    ],
)
def test_kind_follows_the_family_of_the_metric_cards(path: str, shown: str | None) -> None:
    from tysirai.eval.protocol import Protocol

    protocol = Protocol.load(Path(__file__).parents[2] / "catalog" / "protocols" / path)
    if shown is None:
        with pytest.raises(ExploreError, match="not shown yet"):
            kind(protocol)
    else:
        assert kind(protocol) == shown


def test_kind_reads_the_family_not_the_metric_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.eval.protocol import Protocol

    protocol = Protocol.load(Path(__file__).parents[2] / "catalog/protocols/age/agedb-v1.yaml")
    monkeypatch.setattr(Protocol, "family", property(lambda self: "text"))
    assert kind(protocol) == "text"  # `mae` would give `number` by its name


@pytest.mark.parametrize("tag", [None, *range(1, 9)])
def test_the_size_of_a_photo_is_that_of_the_upright_image(tmp_path: Path, tag: int | None) -> None:
    """The boxes of a detection run are for the upright photo (#957)."""
    import io

    import datasets
    from PIL import Image

    from tysirai.runs.explore import _media

    image = Image.new("RGB", (40, 30))
    exif = image.getexif()
    if tag is not None:
        exif[0x0112] = tag
    data = io.BytesIO()
    image.save(data, "JPEG", exif=exif)
    file = tmp_path / "a.jpg"
    file.write_bytes(data.getvalue())
    seen = datasets.Image().decode_example({"path": str(file), "bytes": None}).size
    assert seen == ((30, 40) if tag in (5, 6, 7, 8) else (40, 30))
    assert _media({"bytes": None, "path": str(file)}, tmp_path / "b", True)[1] == seen
    assert _media({"bytes": data.getvalue(), "path": None}, tmp_path / "c", True)[1] == seen
