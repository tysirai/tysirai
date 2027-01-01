"""The record of a dataset check, `check.yaml`, and the mark that follows from it (#1012)."""

from __future__ import annotations

import copy
import gzip
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.checks import CheckFile, copy_hash, load_checks, mark

SHA = "a" * 64


def _card(tmp_path: Path, **changes: Any) -> DatasetCard:
    def variant(name: str) -> dict[str, Any]:
        return {
            "format": "parquet",
            "columns": {"image": "img", "class": "label"},
            "splits": {"train": [f"{name}-train.parquet"], "test": [f"{name}-test.parquet"]},
            "files": {f"{name}-train.parquet": SHA, f"{name}-test.parquet": "b" * 64},
        }

    data: dict[str, Any] = {
        "name": "lab/Toy",
        "version": "v1",
        "title": "Toy",
        "tasks": ["toy/classes"],
        "license": {"name": "MIT", "redistribution": "allowed", "commercial": "allowed",
                    "checked": "2026-12-29"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
        "layers": {"class": {"type": "cls.label", "scheme": "2 classes"}},
        "splits": {"train": {"size": 150_000}, "test": {"size": 200}},
        "variants": {"hub": variant("hub"), "release": variant("release")},
        **changes,
    }  # fmt: skip
    card = DatasetCard.parse(data)
    card.save(tmp_path / "datasets" / "Toy")
    return card


def _check(card: DatasetCard, name: str) -> dict[str, Any]:
    return {
        "variant": name,
        "copy_sha256": copy_hash(card, name),
        "date": "2026-12-30",
        "tysirai": "0.1.9",
        "commit": "c" * 40,
        "compared_with": "original",
        "originals": [{"name": "toy.tar.gz", "url": "https://example.org/toy.tar.gz",
                       "bytes": 10, "sha256": SHA}],
        "steps": {
            "files": {"result": "passed"},
            "count": {"result": "passed", "found": {"train": 150_000, "test": 200}},
            "loader": {"image": {"result": "passed", "compared": 10_200, "seed": 0}},
            "labels": {"class": {"result": "passed", "compared": 150_200}},
            "by_eye": {"result": "not_run"},
        },
    }  # fmt: skip


def _file(card: DatasetCard) -> dict[str, Any]:
    checks = [_check(card, name) for name in ("hub", "release")]
    return {"check": "check/1", "card": "lab/Toy@v1", "checks": checks}


def _load(tmp_path: Path, data: dict[str, Any]) -> tuple[DatasetCard, CheckFile]:
    (tmp_path / "datasets" / "Toy" / "check.yaml").write_text(yaml.safe_dump(data), "utf-8")
    (found,) = load_checks(tmp_path).values()
    return found


def _set(data: dict[str, Any], path: str, value: Any) -> None:
    *keys, last = path.split(".")
    for key in keys:
        data = data[int(key)] if key.isdigit() else data[key]
    data[last] = value


def test_the_mark_follows_from_the_steps(tmp_path: Path) -> None:
    card = _card(tmp_path)
    data = _file(card)
    assert mark(card, None) == "not checked"
    assert mark(*_load(tmp_path, data)) == "checked by script"
    seen = {"result": "passed", "date": "2026-12-30", "samples": 20, "seed": 0}
    data["checks"][0]["steps"]["by_eye"] = seen
    assert mark(*_load(tmp_path, data)) == "checked by script"  # the lowest of the variants
    data["checks"][1]["steps"]["by_eye"] = seen
    assert mark(*_load(tmp_path, data)) == "checked by a person"
    one = copy.deepcopy(data)
    del one["checks"][1]
    assert mark(*_load(tmp_path, one)) == "not checked"
    _set(data, "checks.1.steps.labels.class", {"result": "not_run"})
    assert mark(*_load(tmp_path, data)) == "not checked"
    failed = {"result": "failed", "issue": 7, "compared": 150_200, "differ": 3}
    _set(data, "checks.0.steps.labels.class", failed)
    assert mark(*_load(tmp_path, data)) == "problem"


def test_a_check_of_other_files_is_out_of_date(tmp_path: Path) -> None:
    card = _card(tmp_path)
    data = _file(card)
    noted = _card(tmp_path, notes=["A new note."])
    assert mark(*_load(tmp_path, data)) == "checked by script" and noted.notes
    variants = card.model_dump(mode="json")["variants"]
    variants["hub"]["files"]["hub-test.parquet"] = "d" * 64
    _card(tmp_path, variants=variants)
    assert mark(*_load(tmp_path, data)) == "not checked"


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("card", "lab/Toy@v2", "the card is lab/Toy@v1"),
        ("checks.0.variant", "release", "given twice"),
        ("checks.0.variant", "other", "no such variant"),
        ("checks.0.compared_with", "copy", "says what was used"),
        ("checks.0.originals", [], "originals"),
        ("checks.0.originals.0.name", "D:/data/toy.tar.gz", "a local path"),
        ("checks.0.originals.0.name", "/data/toy.tar.gz", "a local path"),
        ("checks.0.originals.0.url", "https://me:secret@example.org/a", "without a user"),
        ("checks.0.steps.files", {"result": "failed"}, "names its `issue`"),
        ("checks.0.steps.files", {"result": "passed", "issue": 3}, "only a failed one"),
        ("checks.0.steps.count.found", {"train": 150_000}, "the card has"),
        ("checks.0.steps.labels.class.compared", 150_000, "expected 150200 to 150200"),
        ("checks.0.steps.labels.class.missing", 1, "expected 150200 to 150200"),
        ("checks.0.steps.labels.class.differ", 1, "none differs"),
        ("checks.0.steps.loader.image.compared", 9_000, "expected 10200 to 150200"),
        ("checks.0.steps.loader.image.seed", None, "`seed` is missing"),
        ("checks.0.steps.loader.image.max_difference", 12.5, "no sample differs"),
        ("checks.0.steps.count.result", "not_needed", "says why"),
        ("checks.0.steps.count", {"result": "not_needed", "note": "-"}, "only for `same_moment`"),
        ("checks.0.steps.loader", {}, r"one line for each of \['image'\]"),
        ("checks.0.steps.labels.other", {"result": "not_run"}, "one line for each"),
        ("checks.0.steps.by_eye", {"result": "passed"}, "by_eye"),
        ("checks.0.mark", "checked by a person", "Extra inputs"),
    ],
)
def test_a_wrong_file_is_refused(tmp_path: Path, path: str, value: Any, match: str) -> None:
    data = _file(_card(tmp_path))
    _set(data, path, value)
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, data)


def test_each_sensor_has_its_line_and_one_that_was_not_checked_counts(tmp_path: Path) -> None:
    media = {"front": "image", "back": "image", "lidar": "point-cloud"}
    fields = {"x": "m", "y": "m", "z": "m"}
    arrays = {"lidar": {"shape": [None, 3], "stored": "float32", "fields": fields}}
    variant = {
        "format": "parquet",
        "columns": {"front": "f", "lidar": "l", "class": "label"},
        "without": ["back"],
        "splits": {"test": ["test.parquet"]},
        "files": {"test.parquet": SHA},
    }
    card = _card(
        tmp_path,
        samples={"id": "{split}/{row}", "media": media, "arrays": arrays},
        splits={"test": {"size": 200}},
        variants={"hub": variant},
    )
    passed = {"result": "passed", "compared": 200}
    check = _check(card, "hub")
    check["steps"] |= {
        "count": {"result": "passed", "found": {"test": 200}},
        "loader": {"front": passed, "lidar": passed},
        "labels": {"class": passed},
    }
    data = {"check": "check/1", "card": "lab/Toy@v1", "checks": [check]}
    with pytest.raises(ValueError, match="`same_moment` is missing"):
        _load(tmp_path, data)
    for moment in (passed, {"result": "not_needed", "note": "back is a crop of front"}):
        check["steps"]["same_moment"] = moment
        assert mark(*_load(tmp_path, data)) == "checked by script"
    check["steps"]["calibration"] = {"result": "failed", "issue": 7}
    assert mark(*_load(tmp_path, data)) == "problem"
    check["steps"]["calibration"] = passed
    assert mark(*_load(tmp_path, data)) == "checked by script"
    check["steps"]["loader"]["lidar"] = {"result": "not_run", "note": "No reader yet."}
    assert mark(*_load(tmp_path, data)) == "not checked"


def test_two_cameras_also_need_the_moment(tmp_path: Path) -> None:
    variant = {
        "format": "parquet",
        "columns": {"left": "l", "right": "r", "class": "label"},
        "splits": {"test": ["test.parquet"]},
        "files": {"test.parquet": SHA},
    }
    card = _card(
        tmp_path,
        samples={"id": "{split}/{row}", "media": {"left": "image", "right": "image"}},
        splits={"test": {"size": 200}},
        variants={"hub": variant},
    )
    passed = {"result": "passed", "compared": 200}
    check = _check(card, "hub")
    check["steps"] |= {
        "count": {"result": "passed", "found": {"test": 200}},
        "loader": {"left": passed, "right": passed},
        "labels": {"class": passed},
    }
    with pytest.raises(ValueError, match="`same_moment` is missing"):
        _load(tmp_path, {"check": "check/1", "card": "lab/Toy@v1", "checks": [check]})


def test_samples_without_a_label_are_counted_and_fit_the_coverage(tmp_path: Path) -> None:
    layer = {"type": "cls.label", "scheme": "2 classes", "coverage": 0.9987}
    data = _file(_card(tmp_path, layers={"class": layer}))
    with pytest.raises(ValueError, match="expected 150200 to 150200"):
        _set(data, "checks.0.steps.labels.class.compared", 150_000)
        _load(tmp_path, data)
    for i in (0, 1):  # the 200 samples of test have no label
        step = {"result": "passed", "compared": 150_000, "missing": 200}
        _set(data, f"checks.{i}.steps.labels.class", step)
    assert mark(*_load(tmp_path, data)) == "checked by script"
    _card(tmp_path, layers={"class": {**layer, "coverage": 0.5}})
    with pytest.raises(ValueError, match=r"the card has the coverage 0\.5"):
        _load(tmp_path, data)


def _changed(card: DatasetCard, path: str, value: Any) -> DatasetCard:
    data = card.model_dump(mode="json")
    _set(data, path, value)
    return DatasetCard.parse(data)


def test_the_hash_covers_what_the_loader_gives(tmp_path: Path) -> None:
    sensor = {"beams": [10.0, 0.0, -10.0], "rows": "nearest", "columns": 1024,
              "azimuth": [180, -180], "range": [1, 70]}  # fmt: skip
    lidar = {"shape": [None, 3], "stored": "float32", "fields": {"x": "m", "y": "m", "z": "m"},
             "sensor": sensor}  # fmt: skip
    card = _card(
        tmp_path,
        samples={"id": "{row}", "media": {"image": "point-cloud"}, "arrays": {"image": lidar}},
    )
    before = copy_hash(card, "hub")
    changed: list[tuple[str, Any]] = [
        ("variants.hub.format", "records"),
        ("variants.hub.labels", "toy.reader"),
        ("samples.arrays.image.sensor.beams", [20.0, -5.0, -30.0]),
        ("layers.class.values", {"0": "cat", "1": "dog"}),
    ]
    for path, value in changed:
        assert copy_hash(_changed(card, path, value), "hub") != before, path
    unchanged: list[tuple[str, Any]] = [
        ("layers.class.type", "toy.class"),
        ("layers.class.sensitive", True),
        ("notes", ["A new note."]),
        ("variants.release.format", "records"),
    ]
    for path, value in unchanged:
        assert copy_hash(_changed(card, path, value), "hub") == before, path


def _card_3(folder: Path, path: str = "{n}.jpg") -> DatasetCard:
    """A card of the format 3 with one alternative; 80 of the 200 samples have a label."""
    tree = yaml.safe_dump(
        {"files": "files/1", "card": "lab/Toy@v2", "tree": [{"path": path, "field": "image"}]}
    )
    release = gzip.compress(b"size\tcode\n", mtime=0)
    (folder / "manifests").mkdir(parents=True, exist_ok=True)
    listed = gzip.compress(b"size\tcode\tsample\n", mtime=0)
    (folder / "manifests" / "release.tsv.gz").write_bytes(release)
    (folder / "manifests" / "crops.tsv.gz").write_bytes(listed)
    (folder / "files.yaml").write_text(tree, "utf-8", newline="\n")
    crops = {"list": "manifests/crops.tsv.gz", "sha256": hashlib.sha256(listed).hexdigest(),
             "tree": ["crops/{n}.jpg"]}  # fmt: skip
    data = _card(folder / "unused").model_dump(mode="json")
    del data["variants"]
    data |= {
        "card": "dataset-card/3",
        "version": "v2",
        "layers": {"class": {"type": "cls.label", "scheme": "2 classes", "coverage": 0.4}},
        "splits": {"train": {"size": 80}, "test": {"size": 120}},
        "files": {"format": "image-folder", "list": "manifests/release.tsv.gz",
                  "names": "readable"},
        "sha256": {"files.yaml": hashlib.sha256(tree.encode()).hexdigest(),
                   "manifests/release.tsv.gz": hashlib.sha256(release).hexdigest()},
        "alternatives": {"crops": {
            "what": "crops", "url": "https://example.org", "by": "somebody",
            "same_as_official": False, "checked": "2026-12-30", "field": "crop", "files": crops,
        }},
    }  # fmt: skip
    (folder / "card.yaml").write_text(yaml.safe_dump(data, sort_keys=False), "utf-8")
    return DatasetCard.parse(data)


def _check_3(card: DatasetCard, name: str, field: str, found: dict[str, int]) -> dict[str, Any]:
    check = _check(card, name)
    total = sum(found.values())
    check["steps"] |= {
        "count": {"result": "passed", "found": found},
        "loader": {field: {"result": "passed", "compared": total}},
        "labels": {"class": {"result": "passed", "compared": 80, "missing": total - 80}},
    }
    return check


def test_a_card_of_the_format_3(tmp_path: Path) -> None:
    folder = tmp_path / "datasets" / "Toy"
    card = _card_3(folder)
    release = _check_3(card, "files", "image", {"train": 80, "test": 120})
    crops = _check_3(card, "crops", "crop", {"train": 80, "test": 100})
    data = {"check": "check/1", "card": "lab/Toy@v2", "checks": [release]}
    assert mark(card, None) == "not checked"
    assert mark(*_load(tmp_path, data)) == "checked by script"
    data["checks"] = [release, crops]
    crops["steps"]["files"] = {"result": "failed", "issue": 7}
    assert mark(*_load(tmp_path, data)) == "checked by script"  # crops are not the release
    data["checks"] = [crops]
    assert mark(*_load(tmp_path, data)) == "not checked"
    crops["steps"]["count"]["found"] = {"train": 81, "test": 100}
    with pytest.raises(ValueError, match="the card has"):
        _load(tmp_path, data)
    crops["steps"]["count"] |= {"result": "failed", "issue": 7}  # this difference is the record
    crops["steps"]["loader"]["crop"]["compared"] = 181
    crops["steps"]["labels"]["class"]["missing"] = 101
    _load(tmp_path, data)
    data["checks"] = [{**release, "variant": "hub"}]
    with pytest.raises(ValueError, match="no such variant"):
        _load(tmp_path, data)
    data["checks"] = [release]
    _card_3(folder, path="images/{n}.jpg")
    assert mark(*_load(tmp_path, data)) == "not checked"


def test_an_earlier_version_has_its_own_check(tmp_path: Path) -> None:
    first = _card(tmp_path)
    folder = tmp_path / "datasets" / "Toy"
    first.save(folder / "v1")
    (folder / "v1" / "check.yaml").write_text(yaml.safe_dump(_file(first)), "utf-8")
    _card_3(folder)
    ((path, found),) = load_checks(tmp_path).items()
    assert path == folder / "v1" / "check.yaml" and mark(*found) == "checked by script"
    (folder / "check.yaml").write_text(yaml.safe_dump(_file(first)), "utf-8")
    with pytest.raises(ValueError, match="the card is lab/Toy@v2"):
        load_checks(tmp_path)
