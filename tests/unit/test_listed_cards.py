"""Cards of the format 3: the tree, the hidden list, the scan, and the files of a protocol."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch
import yaml
from typer.testing import CliRunner

import tysirai.packs.age  # noqa: F401  (the face tags)
from tysirai import service
from tysirai.catalog.benchmarks import BenchmarkError
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.listed import _parse_list, file_code, name_pattern
from tysirai.catalog.names import Names
from tysirai.catalog.scanner import Registry, damaged, scan
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import DataNotFoundError, load_dataset, resolve_split
from tysirai.eval.evaluator import (
    EvaluationError,
    _check_training_data,
    _known_of_part,
    _leak_check,
    full_image,
)
from tysirai.eval.overlap_reports import Compared, Report
from tysirai.eval.protocol import ProtocolError, load_protocol
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.integrity import IntegrityError
from tysirai.models.cards import CardError, TrainingData
from tysirai.service import UsageError

FILES = {f"part{1 + n % 2}/{20 + n}_{n % 2}_x{n}.jpg": f"picture {n}".encode() for n in range(6)}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code(path: str) -> str:
    return file_code(path, sha(FILES[path]))


def write(path: Path, data: bytes | str | dict[str, Any]) -> str:
    raw = yaml.safe_dump(data, sort_keys=False) if isinstance(data, dict) else data
    raw = raw.encode() if isinstance(raw, str) else raw
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha(raw)


def make_card(catalog: Path, names: str = "hidden", **change: Any) -> Path:
    """The card folder `lab/Toy@v2` with the list of `FILES`."""
    folder = catalog / "Toy"
    if names == "hidden":
        rows = ["size\tcode", *(f"{len(d)}\t{code(p)}" for p, d in FILES.items())]
    else:
        rows = ["path\tsize\tsha256", *(f"{p}\t{len(d)}\t{sha(d)}" for p, d in FILES.items())]
    listed = write(
        folder / "manifests/release.tsv.gz",
        gzip.compress("\n".join(rows).encode(), mtime=0),  # no time: the same rows, the same file
    )
    tree = write(
        folder / "files.yaml",
        {
            "files": "files/1",
            "card": "lab/Toy@v2",
            "tree": [
                {"path": "part{n}/{age}_{gender}_*", "field": "image", "labels": "in the name"}
            ],
        },
    )
    files = {"format": "image-folder", "list": "manifests/release.tsv.gz", "names": names}
    if names == "hidden":
        files["hidden_because"] = "personal data"
    card: dict[str, Any] = {
        "card": "dataset-card/3",
        "name": "lab/Toy",
        "version": "v2",
        "title": "Toy",
        "tasks": ["facial-age-estimation"],
        "license": {
            "name": "unknown",
            "redistribution": "unstated",
            "commercial": "unstated",
            "checked": "2026-12-30",
        },
        "acquire": {"access": "open", "source": "https://example.org/toy"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{path}", "media": {"image": "image"}},
        "layers": {
            "age": {"type": "age.real", "scheme": "years", "range": [1, 116]},
            "gender": {"type": "face.gender", "scheme": "name", "values": {"0": "a", "1": "b"}},
        },
        "splits": {"all": {"size": len(FILES)}},
        "files": files,
        "sha256": {"files.yaml": tree, "manifests/release.tsv.gz": listed},
    }
    write(folder / "card.yaml", {**card, **change})
    return folder


def make_protocols(catalog: Path) -> None:
    paths = list(FILES)
    parts = [f"{name}\t{code(p)}" for name, p in zip("aabbc", paths, strict=False)]
    folders = write(catalog / "benchmarks/age/folders.tsv", "\n".join(["folder\tcode", *parts]))
    exclude = write(catalog / "benchmarks/age/exclude.tsv", f"fold\tcode\n1\t{code(paths[2])}\n")
    write(
        catalog / "benchmarks/age/toy-v1.yaml",
        {
            "benchmark": "benchmark/2",
            "name": "age/toy",
            "version": "v1",
            "title": "Toy folds",
            "dataset": "lab/Toy@v2",
            "defined_by": "nobody",
            "kind": "derived",
            "parts": {"file": "folders.tsv", "sha256": folders, "sizes": {"a": 2, "b": 2, "c": 1}},
            "exclude": {"file": "exclude.tsv", "sha256": exclude, "per_fold": [0, 1]},
            "folds": [{"test": ["a"]}, {"test": ["b"]}],
        },
    )
    write(
        catalog / "Toy/protocols.yaml",
        {
            "protocols": "protocols/1",
            "dataset": "lab/Toy@v2",
            "age@v1": {"data": {"benchmark": "age/toy@v1", "fold": "each"}},
            "age@v2": {"extends": "age@v1", "data": {"fold": 1}},
            "whole@v1": {"data": {"split": "all"}},
            "both@v1": {"extends": "age@v1", "data": {"split": "all", "benchmark": "age/toy@v1"}},
            "loop@v1": {"extends": "loop@v1"},
        },
    )


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home, catalog = tmp_path / "home", tmp_path / "catalog"
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    (tmp_path / "core/datasets").mkdir(parents=True)
    write(tmp_path / "core/catalog.yaml", "schema: catalog/1\n")
    monkeypatch.setenv("TYSIRAI_CATALOG", f"file://{(tmp_path / 'core').as_posix()}")
    write(home / "config.yaml", {"catalogs": [catalog.as_posix()]})
    make_card(catalog)
    make_protocols(catalog)
    for path, data in FILES.items():
        write(tmp_path / "data/toy" / path, data)
    return catalog


def test_a_search_over_all_cards_does_not_read_their_lists(catalog: Path) -> None:
    from tysirai.catalog.cards import CardError, DatasetCard, load_catalog

    path = catalog / "Toy/card.yaml"
    card = yaml.safe_load(path.read_text("utf-8"))
    write(path, card | {"splits": {"all": {"size": 5}}})  # the list has 6
    listed = load_catalog(catalog)["lab/Toy"].listed
    assert listed is not None and listed.tree
    with pytest.raises(CardError, match="the card says 5"):  # when something asks for it
        _ = listed.names
    with pytest.raises(CardError, match="the card says 5"):  # at once for one dataset
        DatasetCard.load(catalog / "Toy")


def test_a_pattern_has_parts_and_stars() -> None:
    pattern = name_pattern("part{n}/{age}_*.jpg")
    assert pattern.fullmatch("part1/20_0_x.jpg")
    assert not pattern.fullmatch("part1/x_0.jpg")
    assert not pattern.fullmatch("part1/20_/x.jpg")
    assert name_pattern("{d}/{d}_a").fullmatch("01/01_a")
    assert not name_pattern("{d}/{d}_a").fullmatch("01/02_a")


@pytest.mark.parametrize("names", ["hidden", "readable"])
def test_scan_finds_checks_and_records_a_copy(catalog: Path, tmp_path: Path, names: str) -> None:
    make_card(catalog, names)
    data, first = tmp_path / "data", next(iter(FILES))
    (copy,) = service.data_scan([data])["copies"]
    assert (copy["splits_ok"], copy["missing"], copy["changed"]) == (["all"], [], [])
    assert copy["root"] == str((data / "toy").resolve())
    assert len(Registry().find("lab/Toy", "v2", "all")) == 1

    write(data / "toy/part1/99_1_new.jpg", b"not of the release")
    (copy,) = service.data_scan([data])["copies"]
    assert (copy["splits_ok"], copy["extra"]) == (["all"], ["part1/99_1_new.jpg"])
    (data / "toy/part1/99_1_new.jpg").unlink()

    write(data / "toy" / first, b"PICTURE 0")  # the same size, another content
    result = service.data_scan([data], verify=True)
    (copy,) = result["copies"]
    assert (copy["splits_ok"], copy["changed"]) == ([], [first])
    assert copy["missing"] == ([code(first)] if names == "hidden" else [])
    assert len(result["damaged"]) == 1


def test_a_folder_with_the_same_places_is_no_copy(catalog: Path, tmp_path: Path) -> None:
    write(tmp_path / "other/part1/20_0_x0.jpg", b"another one")
    assert scan([tmp_path / "other"], [DatasetCard.load(catalog / "Toy")]) == []
    assert damaged([]) == []


def test_a_moved_file_is_missing(catalog: Path, tmp_path: Path) -> None:
    first = next(iter(FILES))
    toy = tmp_path / "data/toy"
    (toy / first).rename(toy / "part2/20_0_x0.jpg")
    (copy,) = scan([toy], [DatasetCard.load(catalog / "Toy")])
    assert (copy.missing, copy.splits_ok) == ([code(first)], [])


def test_the_files_of_a_protocol(catalog: Path, tmp_path: Path) -> None:
    data, paths = tmp_path / "data", list(FILES)
    result = service.data_scan([data], protocol="age@v1")
    (copy,) = result["copies"]
    assert result["protocol"] == "lab/Toy/age@v1"
    assert copy["tests"] == {
        "fold0": {"needed": 2, "found": 2},
        "fold1": {"needed": 1, "found": 1},  # one of two is excluded
    }
    assert copy["ready"]
    assert not (tmp_path / "home/registry.sqlite").exists()  # nothing is recorded

    (data / "toy" / paths[5]).unlink()  # in no test set
    (data / "toy" / paths[0]).unlink()  # in fold 0
    (copy,) = service.data_scan([data], protocol="lab/Toy/age@v1")["copies"]
    assert (copy["ready"], copy["missing"]) == (False, [code(paths[0])])
    (copy,) = service.data_scan([data], protocol="age@v2")["copies"]
    assert (copy["ready"], copy["tests"]) == (True, {"fold1": {"needed": 1, "found": 1}})

    run = CliRunner().invoke(app, ["data", "scan", str(data), "--protocol", "whole@v1", "--json"])
    assert run.exit_code == 1
    assert json.loads(run.stdout)["copies"][0]["tests"] == {"all": {"needed": 6, "found": 4}}
    run = CliRunner().invoke(app, ["data", "scan", str(data), "--protocol", "age@v2"])
    assert run.exit_code == 0, run.output
    assert "1 of 1 files; ready" in run.output


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("absent@v1", "no protocols.yaml"),
        ("lab/Toy/absent@v1", "has no protocol"),
        ("both@v1", "either split or benchmark"),
        ("loop@v1", "extends"),
    ],
)
def test_a_protocol_that_cannot_be_read(
    catalog: Path, tmp_path: Path, name: str, message: str
) -> None:
    with pytest.raises(UsageError, match=message):
        service.data_scan([tmp_path / "data"], protocol=name)


def test_a_changed_benchmark_file_is_refused(catalog: Path, tmp_path: Path) -> None:
    write(catalog / "benchmarks/age/folders.tsv", "folder\tcode\n")
    with pytest.raises(UsageError, match="does not match its SHA-256"):
        service.data_scan([tmp_path / "data"], protocol="age@v1")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"card": "dataset-card/2"}, "format 3"),
        ({"sha256": {}}, "no entry for files.yaml"),
        ({"splits": {"all": {"size": 5}}}, "6 files of split 'all', the card says 5"),
        ({"files": None}, "format 3"),
    ],
)
def test_a_card_with_a_fault(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    folder = make_card(tmp_path, **change)
    with pytest.raises(CardError, match=message):
        DatasetCard.load(folder)


def test_alternatives_are_not_in_the_hash_of_a_card(tmp_path: Path) -> None:
    plain = DatasetCard.load(make_card(tmp_path / "a"))
    other = {
        "what": "crops",
        "url": "https://example.net",
        "by": "somebody",
        "same_as_official": "unknown",
        "checked": "2026-12-30",
    }
    card = DatasetCard.load(make_card(tmp_path / "b", alternatives={"cropped": other}))
    assert card.model_dump(mode="json") == plain.model_dump(mode="json")
    assert yaml.safe_load(card.to_yaml())["alternatives"] == {"cropped": other}


def test_a_changed_file_beside_the_card_is_refused(catalog: Path) -> None:
    write(catalog / "Toy/files.yaml", "files: files/1\n")
    with pytest.raises(CardError, match="does not match its SHA-256"):
        DatasetCard.load(catalog / "Toy")


def test_the_labels_are_read_from_the_names(catalog: Path, tmp_path: Path) -> None:
    service.data_scan([tmp_path / "data"])
    source = resolve_split("lab/Toy@v2", "all")
    assert (source.size, list(source.files)) == (6, sorted(FILES))
    assert source.card.model_dump() == DatasetCard.load(catalog / "Toy").model_dump()
    assert "20_0_x0" not in source.card.to_yaml()  # the names of the user stay out of the card
    listed, layers = source.card.listed, source.card.layers
    assert listed is not None
    assert listed.labels("part2/21_1_x1.jpg", layers) == {"age": 21, "gender": "b"}
    for wrong in ("part1/20_7_x.jpg", "part1/200_1_x.jpg"):
        with pytest.raises(ValueError, match="the card has"):
            listed.labels(wrong, layers)


def test_a_fold_needs_only_its_files(catalog: Path, tmp_path: Path) -> None:
    paths = list(FILES)
    (tmp_path / "data/toy" / paths[5]).unlink()  # in no test set
    (tmp_path / "data/toy" / paths[0]).unlink()  # in fold 0
    service.data_scan([tmp_path / "data"])
    source = resolve_split("lab/Toy@v2", "age/toy@v1#1")
    assert (source.size, list(source.files)) == (1, [paths[3]])
    with pytest.raises(DataNotFoundError, match="1 of 2"):
        resolve_split("lab/Toy@v2", "age/toy@v1#0")
    for absent in ("train", "age/toy@v1#7", "age/toy@v9#0"):
        with pytest.raises(DataNotFoundError, match=r"no split|no fold|not found"):
            resolve_split("lab/Toy@v2", absent)


def test_the_leak_check_compares_the_samples_of_versions_and_folds(
    catalog: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_card(catalog, same_samples={"v1": {"splits": "age/toy@v1"}})
    old = {"official": "a", "size": 2}, {"official": "c", "size": 1}, {"official": "x", "size": 1}
    data = {
        "benchmark": "benchmark/1",
        "name": "age/old",
        "version": "v1",
        "title": "The splits of v1",
        "dataset": "lab/Toy@v1",
        "defined_by": "nobody",
        "kind": "official",
        "folds": [{"parts": dict(zip("acx", old, strict=True))}],
    }
    write(tmp_path / "core/benchmarks/age/old-v1.yaml", data)
    service.data_scan([tmp_path / "data"])
    srcs = [resolve_split("lab/Toy@v2", "age/toy@v1#0")]  # the part `a` of v1
    ids, entry = list(srcs[0].files), SimpleNamespace(name="fold0")
    card = srcs[0].card
    names = Names().with_versions(card.name, card.version, card.same_samples)

    def carded(part: str) -> Any:
        used = [TrainingData(dataset="lab/Toy@v1", benchmark="age/old@v1", part=part)]
        return SimpleNamespace(card=SimpleNamespace(lineage=SimpleNamespace(training_data=used)))

    def trained(split: str, dataset: str = "lab/Toy@v2", ids: str | None = None) -> Any:
        record = {"data": [{"dataset": dataset, "split": split, "ids": ids}]}
        return SimpleNamespace(card=None, checkpoint={"training": record})

    leaks = [
        carded("a"),
        trained("a", "lab/Toy@v1"),
        trained("a", "lab/Toy"),
        trained("all"),  # another name, but it holds the fold
        trained("age/toy@v1#0"),
    ]
    for model in leaks:
        with pytest.raises(EvaluationError, match="training data of the model"):
            _check_training_data(model, entry, srcs, ids, names)
    for model in (carded("c"), trained("c", "lab/Toy@v1"), trained("age/toy@v1#1")):
        _check_training_data(model, entry, srcs, ids, names)
        assert _leak_check(model, srcs, names) == {"status": "checked"}
    unsure = {
        "does not know split x": [carded("x"), trained("x", "lab/Toy@v1")],
        "chosen by an ids file": [trained("all", ids="0" * 64)],
        "the test is on lab/Toy@v2": [trained("a", "lab/Toy@v0")],
    }
    for reason, models in unsure.items():
        for model in models:
            _check_training_data(model, entry, srcs, ids, names)
            found = _leak_check(model, srcs, names)
            assert found["status"] == "unknown" and reason in found["reasons"][0]
    chosen = trained("c", "lab/Toy@v1")
    chosen.checkpoint["training"]["selected_on"] = [{"dataset": "lab/Toy@v2", "split": "all"}]
    assert _leak_check(chosen, srcs, names)["status"] == "selected"


@pytest.mark.parametrize("place", ["core", "catalog"])
def test_the_folds_of_a_card_as_training_data(catalog: Path, tmp_path: Path, place: str) -> None:
    """A model card that names a fold of a `benchmark/2` (#1176)."""
    from tysirai.runs.leaderboard.build import _training

    if place == "core":
        shutil.copytree(catalog / "benchmarks", tmp_path / "core/benchmarks")
    service.data_scan([tmp_path / "data"])
    srcs, names = [resolve_split("lab/Toy@v2", "age/toy@v1#0")], Names()
    ids, entry = list(srcs[0].files), SimpleNamespace(name="fold0")

    def trained(fold: int, part: str = "test", benchmark: str = "age/toy@v1") -> Any:
        used = [TrainingData(dataset="lab/Toy@v2", benchmark=benchmark, part=part, fold=fold)]
        return SimpleNamespace(card=SimpleNamespace(lineage=SimpleNamespace(training_data=used)))

    _check_training_data(trained(1), entry, srcs, ids, names)
    assert _leak_check(trained(1), srcs, names) == {"status": "checked"}
    with pytest.raises(EvaluationError, match=r"data of the model \(age/toy@v1, part test"):
        _check_training_data(trained(0), entry, srcs, ids, names)
    with pytest.raises(BenchmarkError, match="2 folds, not fold 2"):
        _check_training_data(trained(2), entry, srcs, ids, names)
    with pytest.raises(BenchmarkError, match="no part 'val'"):
        _check_training_data(trained(1, "val"), entry, srcs, ids, names)
    with pytest.raises(EvaluationError, match="catalog does not have"):
        _check_training_data(trained(1, benchmark="age/none@v1"), entry, srcs, ids, names)

    tested = SimpleNamespace(datasets=[SimpleNamespace(dataset="lab/Toy@v2")])
    parts: Any = [SimpleNamespace(protocol=tested)]
    assert _training(trained(1).card, parts)["test_overlap"] is False
    assert _training(trained(1, benchmark="age/none@v1").card, parts)["test_overlap"] is True


@pytest.mark.parametrize("names", ["hidden", "readable"])
def test_an_overlap_report_and_a_fold_of_the_training_dataset(catalog: Path, names: str) -> None:
    make_card(catalog, names)
    paths = list(FILES)
    report = Report.model_validate(
        {
            "overlap": "overlap/1",
            "left": {"dataset": "lab/Other@v1", "split": "test", "n": 2},
            "right": {"dataset": "lab/Toy@v2", "split": "all", "n": 6},
            "method": {"name": "dhash", "bits": 64, "max_distance": 2},
            "pairs": [{"left": "x", "right": paths[0]}, {"left": "y", "right": paths[2]}],
            "reviewed": True,
        }
    )
    item = TrainingData(dataset="lab/Toy@v2", benchmark="age/toy@v1", part="test", fold=0)
    compared = Compared("lab/Other@v1", ["test"], {"toy.json": (report, "0" * 64)})
    known = _known_of_part(item, compared, Names())
    if names == "readable":  # the fold has the first two files, so only the pair of `x`
        assert "1 samples are in both" in known and compared.samples == {"x"}
    else:  # the codes of the list do not tell the names of the pairs
        assert known == "its samples are not compared" and not compared.samples


def test_nothing_is_chosen_on_the_scored_samples_of_a_card(catalog: Path) -> None:
    from tysirai.train.recipe import TrainSplit, val_on_test

    def why(split: str, dataset: str = "lab/Toy@v2") -> str | None:
        return val_on_test([TrainSplit(dataset=dataset, split=split)], allowed=False)

    path = catalog / "Toy/protocols.yaml"
    parts = {"split": "all", "parts": {"train": 0.5, "val": 0.2, "test": 0.3}, "part": "test"}
    benchmark = {"benchmark": "age/toy@v1", "fold": "each"}
    entries: dict[str, Any] = {"age@v1": {"data": benchmark}, "cut@v1": {"data": parts}}
    write(path, {"protocols": "protocols/1", "dataset": "lab/Toy@v2", **entries})
    for split in ("age/toy@v1#0", "age/toy@v1#1-test"):
        assert "is the test part of age/toy@v1" in (why(split) or "")
    assert why("age/toy@v1#0-val") is None
    cut = "all?parts=train:0.5,val:0.2,test:0.3&seed=0&part="
    for dataset in ("lab/Toy@v2", "lab/Toy"):
        assert "is scored by lab/Toy/cut@v1" in (why(cut + "test", dataset) or "")
        assert "is scored by lab/Toy/cut@v1" in (why("all", dataset) or "")  # it has the test part
        assert why(cut + "val", dataset) is None
    entries["whole@v1"] = {"data": {"split": "all"}}
    write(path, {"protocols": "protocols/1", "dataset": "lab/Toy@v2", **entries})
    assert why(cut + "val") is None  # a protocol of every sample does not forbid the other parts
    assert "lab/Toy/whole@v1" in (why("all") or "")
    assert why("all", "lab/Unknown@v1") is None


def test_load_dataset(catalog: Path, tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    service.data_scan([tmp_path / "data"])
    data = load_dataset("lab/Toy@v2", split="all").select_columns(["sample_id", "age", "gender"])
    assert data[0] == {"sample_id": "part1/20_0_x0.jpg", "age": 20, "gender": "a"}
    assert len(data) == 6


def make_crops(catalog: Path, tmp_path: Path) -> dict[str, Any]:
    """The alternative `cropped`: crops of all samples but the last, and one of no sample."""
    crops = {f"Crops/{Path(p).name}": b"crop of " + FILES[p] for p in list(FILES)[:-1]}
    codes = {name: file_code(name, sha(data)) for name, data in crops.items()}
    rows = [
        f"{len(crops[name])}\t{codes[name]}\t{code(path)}"
        for name, path in zip(crops, FILES, strict=False)
    ]
    crops["Crops/77_0_y.jpg"] = b"of nobody"
    rows.append(f"9\t{file_code('Crops/77_0_y.jpg', sha(b'of nobody'))}\t")
    listed = write(catalog / "Toy/manifests/cropped.tsv", "\n".join(["size\tcode\tsample", *rows]))
    for name, data in crops.items():
        write(tmp_path / "data/crops" / name, data)
    files = {"list": "manifests/cropped.tsv", "sha256": listed, "tree": ["Crops/{age}_*"]}
    return {
        "what": "crops",
        "url": "https://example.net",
        "by": "somebody",
        "same_as_official": "unknown",
        "checked": "2026-12-30",
        "field": "image_cropped",
        "files": files,
    }


def test_the_images_of_an_alternative(catalog: Path, tmp_path: Path) -> None:
    make_card(catalog, alternatives={"cropped": make_crops(catalog, tmp_path)})
    copies = {c["variant"]: c for c in service.data_scan([tmp_path / "data"])["copies"]}
    assert copies["cropped"]["splits_ok"] == ["alternative cropped"]
    assert copies["cropped"]["root"] == str((tmp_path / "data/crops").resolve())

    assert list(resolve_split("lab/Toy@v2", "all").files) == sorted(FILES)  # never by itself
    needs, last = ["image_cropped", "age"], list(FILES)[-1]
    with pytest.raises(DataNotFoundError, match=r"1 of the 6 samples .* have no 'image_cropped'"):
        resolve_split("lab/Toy@v2", "all", needs=needs)
    source = resolve_split("lab/Toy@v2", "all", needs=needs, missing="drop")
    assert (source.size, source.left_out, source.copy.variant) == (5, 1, "cropped")
    samples = [source.sample_of(rel) for rel in source.files]
    assert samples == sorted(set(FILES) - {last})
    assert source.card.model_dump() == DatasetCard.load(catalog / "Toy").model_dump()
    assert source.ids_of("lab/Toy@v2", "all") == set(FILES)  # the leak check knows the samples
    fold = resolve_split("lab/Toy@v2", "age/toy@v1#1", needs=needs)  # it has every crop
    assert (fold.size, fold.left_out) == (1, 0)
    with pytest.raises(DataNotFoundError, match="not of several"):
        resolve_split("lab/Toy@v2", "all", needs=["image", "image_cropped"], missing="drop")

    pytest.importorskip("datasets")
    data = load_dataset("lab/Toy@v2", split="all", needs=needs, missing="drop")
    assert data.column_names == ["sample_id", "image_cropped", "age", "gender"]
    row = data.remove_columns("image_cropped")[0]
    assert row == {"sample_id": "part1/20_0_x0.jpg", "age": 20, "gender": "a"}

    (tmp_path / "data/crops/Crops/20_0_x0.jpg").unlink()
    service.data_scan([tmp_path / "data"])
    with pytest.raises(DataNotFoundError, match=r"\(4 of 5\)\. Run: tysirai data download"):
        resolve_split("lab/Toy@v2", "all", needs=needs, missing="drop")


def test_crops_without_the_official_images(catalog: Path, tmp_path: Path) -> None:
    crops = make_crops(catalog, tmp_path)
    names = {f"CropsOf/{Path(p).parent.name}_{Path(p).name}": p for p in FILES}
    listed = ["size\tcode\tsample"]
    for name, path in names.items():
        write(tmp_path / "data/crops" / name, b"crop" + FILES[path])
        size = len(FILES[path]) + 4
        listed.append(f"{size}\t{file_code(name, sha(b'crop' + FILES[path]))}\t{code(path)}")
    rule = {"tree": ["CropsOf/part{n}_{age}_{g}_*"], "samples": ["part{n}/{age}_{g}_*"]}
    crops["files"] |= rule | {
        "sha256": write(catalog / "Toy/manifests/cropped.tsv", "\n".join(listed))
    }
    make_card(catalog, alternatives={"cropped": crops})
    shutil.rmtree(tmp_path / "data/toy")
    service.data_scan([tmp_path / "data"])
    pytest.importorskip("datasets")
    source = resolve_split("lab/Toy@v2", "all", needs=["image_cropped", "age"])
    assert sorted(source.sample_of(rel) for rel in source.files) == sorted(FILES)
    data = load_dataset("lab/Toy@v2", "all", needs=["image_cropped", "age"])
    assert data["sample_id"][:] == sorted(FILES) and sorted(data["age"]) == [*range(20, 26)]
    with pytest.raises(DataNotFoundError, match="no local copy"):  # not in place of the official
        load_dataset("lab/Toy@v2", "all", needs=["image", "age"])
    crops["files"]["samples"] = ["part{n}/{age}_*"]
    with pytest.raises(CardError, match="the same parts and stars"):
        DatasetCard.load(make_card(catalog, alternatives={"cropped": crops}))


def test_show_one_dataset(catalog: Path, tmp_path: Path) -> None:
    item = make_crops(catalog, tmp_path)
    archive = {"url": "https://example.net/c.zip", "size": 1, "sha256": "0" * 64}
    item |= {"archives": {"c.zip": archive}}
    make_card(catalog, alternatives={"cropped": item})
    file = catalog / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    with pytest.raises(service.ServiceError, match="loop@v1"):
        service.data_show("lab/Toy")
    del data["loop@v1"]
    data["fields"] = {"face": {"from": "image", "graph": "g.json", "output": "faces"}}
    data["whole@v1"]["status"] = "draft"
    write(file, data)

    about = service.data_show("lab/Toy")
    assert (about["name"], about["splits"]) == ("lab/Toy@v2", {"all": 6})
    assert {f["name"]: f["from"] for f in about["fields"]} == {
        "image": "card",
        "age": "card",
        "gender": "card",
        "image_cropped": "alternative cropped",
        "face": "field image",
    }
    assert [p["name"] for p in about["protocols"] if p["draft"]] == ["whole@v1"]
    assert (about["copies"], about["absent"]) == ([], ["all"])
    get = "tysirai data download lab/Toy@v2 --alternative cropped --to FOLDER"
    assert about["get"] == [get]  # the card itself has no archives

    service.data_scan([tmp_path / "data"])
    about = service.data_show("lab/Toy@v2")
    assert {c["variant"]: c["there"] for c in about["copies"]} == {"files": True, "cropped": True}
    assert (about["absent"], about["get"]) == ([], [])
    shown = CliRunner().invoke(app, ["data", "show", "lab/Toy@v2"])
    assert shown.exit_code == 0 and "for 5 samples" in shown.output
    assert not any(Path(name).stem in shown.output for name in FILES)  # the names are hidden
    with pytest.raises(service.NotFoundError):
        service.data_show("lab/Absent@v1")


def test_a_fault_in_an_alternative(catalog: Path, tmp_path: Path) -> None:
    item = make_crops(catalog, tmp_path)
    for change, message in (
        ({"field": "age"}, "name of another one"),
        ({"files": None}, "given together"),
        ({"files": item["files"] | {"sha256": "0" * 64}}, "does not match its SHA-256"),
        ({"files": item["files"] | {"list": "manifests/release.tsv.gz"}}, "SHA-256"),
    ):
        folder = make_card(catalog, alternatives={"cropped": item | change})
        with pytest.raises(CardError, match=message):
            DatasetCard.load(folder)


def test_the_protocol_of_an_evaluation(catalog: Path, tmp_path: Path) -> None:
    file = catalog / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    face = {"from": "image", "graph": "face.json", "output": "faces", "when": "once"}
    entry = {
        "title": "Age",
        "task": "facial-age-estimation",
        "inputs": {"images": "face"},
        "target": "age",
        "prediction": "age:years",
        "preprocessing": "none",
        "metrics": ["mae"],
        "primary": "mae",
        "score": {"folds": "mean", "by": ["gender"], "age_groups": [0, 20]},
    }
    data["age@v1"] |= entry
    data["photo@v1"] = {"extends": "age@v1", "inputs": {"images": "image"}}
    crop = {"extends": "age@v1", "inputs": {"images": "image_cropped"}, "data": {"missing": "drop"}}
    data["crop@v1"] = crop
    data["odd@v1"] = {"extends": "age@v1", "colour": "red"}
    write(file, data | {"fields": {"face": face}})
    write(catalog / "Toy/face.json", "{}")

    protocol = load_protocol("age@v1")
    assert protocol.ref == "lab/Toy/age@v1"
    assert protocol.identity() == load_protocol(protocol.ref).identity()
    assert protocol.inputs == {"images": "image"}
    assert protocol.prefix_path() == catalog / "Toy/face.json"
    assert (protocol.by_layers, protocol.age_groups) == (["gender"], [0, 20])
    assert [(d.name, d.splits) for d in protocol.datasets] == [
        ("fold0", ["age/toy@v1#0"]),
        ("fold1", ["age/toy@v1#1"]),
    ]
    assert protocol.check_datasets() == []
    assert load_protocol("photo@v1").prefix is None
    assert "missing" not in protocol.identity()["datasets"][0]
    cropped = load_protocol("crop@v1")
    assert [d.missing for d in cropped.datasets] == ["drop", "drop"] and cropped.prefix is None
    assert "has no media ['image_cropped']" in cropped.check_datasets()[0]
    make_card(catalog, alternatives={"cropped": make_crops(catalog, tmp_path)})
    assert cropped.check_datasets() == []
    with pytest.raises(UsageError, match="scan without --protocol"):
        service.data_scan([tmp_path / "data"], protocol="crop@v1")
    with pytest.raises(ProtocolError, match="unknown field 'colour'"):
        load_protocol("odd@v1")
    with pytest.raises(ProtocolError, match="not found"):
        load_protocol("absent@v1")


@register_node("fieldtest.Corner@1")
class Corner(Node):
    """A fake face model: the first 4 x 4 pixels, not found in a black image."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", 3, 4, 4, dtype="uint8", semantic="face"),
        "found": Tensor("B", dtype="bool", semantic="face.found"),
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})
    calls: ClassVar[int] = 0

    def forward(self, **inputs: Any) -> dict[str, Any]:
        type(self).calls += len(inputs["images"])
        faces = torch.stack([image[:, :4, :4] for image in inputs["images"]])
        return {"faces": faces, "found": (faces.flatten(1) > 0).any(1)}


CORNER = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {"corner": {"type": "fieldtest.Corner@1", "inputs": {"images": "images"}}},
    "outputs": {"faces": "corner:faces", "found": "corner:found"},
}


@pytest.fixture
def photos(catalog: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The toy dataset with real images; the last one is black. `face` is made by a model."""
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    files = {}
    for n, path in enumerate(FILES):
        buffer = io.BytesIO()
        image.new("RGB", (8, 6), (0, 0, 0) if n == 5 else (40 * n + 20,) * 3).save(buffer, "PNG")
        files[path] = buffer.getvalue()
        write(tmp_path / "data/toy" / path, files[path])
    monkeypatch.setattr(f"{__name__}.FILES", files)
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(Corner, "calls", 0)
    make_card(catalog)
    make_protocols(catalog)
    file = catalog / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    del data["loop@v1"]
    face = {"from": "image", "model": "lab/Corner@v1", "output": "faces", "found": "found"}
    data["fields"] = {"face": face}
    write(file, data)
    GraphModel(CORNER).save_pretrained(tmp_path / "corner")
    host = FilesystemHost("local", str(tmp_path / "home/store"))
    host.publish(tmp_path / "corner", "lab/Corner", "v1")
    service.data_scan([tmp_path / "data"])
    return catalog


def test_prepare_a_field_once(photos: Path) -> None:
    with pytest.raises(DataNotFoundError, match=r"6 of the 6 .* tysirai data prepare lab/Toy@v2"):
        load_dataset("lab/Toy@v2", "all", needs=["face", "age"])
    done = service.data_prepare("lab/Toy@v2", "face", device="cpu", batch_size=4)
    assert (done["samples"], done["made"], done["not_found"]) == (6, 6, 1)
    assert (done["by"], done["from"], Corner.calls) == ("lab/Corner@v1", "image", 6)
    again = service.data_prepare("lab/Toy@v2", "face", device="cpu")
    assert (again["made"], again["folders"], Corner.calls) == (0, done["folders"], 6)

    whole = load_dataset("lab/Toy@v2", "all", needs=["face"])  # the full image, never left out
    last = whole["sample_id"].index(list(FILES)[5])
    assert len(whole) == 6 and whole[last]["face"].size == (4, 4)
    data = load_dataset("lab/Toy@v2", "all", needs=["face"], missing="drop")
    assert data.column_names == ["sample_id", "face", "age", "gender"] and len(data) == 5
    black = list(FILES)[5]
    for row in data:
        n = list(FILES).index(row["sample_id"])
        assert row["face"].size == (4, 4) and row["age"] == 20 + n  # each face at its sample
        assert row["face"].getpixel((0, 0)) == (40 * n + 20,) * 3
    assert black not in data["sample_id"]
    both = load_dataset("lab/Toy@v2", "age/toy@v1#0", needs=["face", "image"])  # a fold
    assert both[0]["image"].size == (8, 6) and len(both) == 2 and Corner.calls == 6

    with pytest.raises(service.ServiceError, match="no field 'nose'"):
        service.data_prepare("lab/Toy@v2", "nose")
    with pytest.raises(service.NotFoundError):
        service.data_prepare("lab/Absent@v1", "face")
    shown = CliRunner().invoke(app, ["data", "show", "lab/Toy@v2"])
    assert "made from image by lab/Corner@v1" in shown.output


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"graph": "face.json"}, "either graph or model"),
        ({"model": "lab/Corner"}, "expected org/name@v1"),
        ({"model": "file://corner"}, "expected org/name@v1"),
        ({"from": None}, "name the field"),
        ({"when": "each"}, "only once"),
    ],
)
def test_a_made_field_with_a_fault(photos: Path, change: dict[str, Any], message: str) -> None:
    file = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    data["fields"]["face"] |= change
    write(file, data)
    with pytest.raises(service.ServiceError, match=message):
        service.data_prepare("lab/Toy@v2", "face", device="cpu")


AGE = {
    "title": "Age",
    "task": "facial-age-estimation",
    "inputs": {"images": "face"},
    "target": "age",
    "prediction": "age:years",
    "preprocessing": "none",
    "metrics": ["mae"],
    "primary": "mae",
}


@pytest.mark.parametrize(("data", "rule"), [({}, "image"), ({"missing": "drop"}, "drop")])
def test_a_sample_without_a_face_has_its_full_image(
    photos: Path, data: dict[str, Any], rule: str
) -> None:
    file = photos / "Toy/protocols.yaml"
    text = yaml.safe_load(file.read_text(encoding="utf-8"))
    text["age@v1"] |= AGE
    text["age@v1"]["data"] |= data
    write(file, text)
    prefix = load_protocol("lab/Toy/age@v1").prefix
    assert prefix is not None and prefix.not_found == rule


def test_the_full_image_keeps_its_shape() -> None:
    image = torch.full((3, 20, 10), 200, dtype=torch.uint8)
    out = full_image(image, torch.zeros(3, 8, 8, dtype=torch.uint8))
    assert out.shape == (3, 8, 8) and bool((out[:, :, 2:6] == 200).all())
    assert not out[:, :, :2].any() and not out[:, :, 6:].any()


C, D, H = "0123456789abcdef", "fedcba9876543210", "a" * 64


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (f"size\tcode\n1\t{C}\n1\t{D}\n2\t{C}", "line 4: the file is listed twice"),
        (f"size\tcode\n1\t{C}\n1\tzz", "line 3: not a size and a code of 16"),
        (f"size\tcode\n1\t{C}\nx\t{D}", "line 3: not a size and a code of 16"),
        (f"size\tcode\n1\t{C}\n1", "line 3: expected 2 columns"),
        (f"size\tcode\tsplit\n1\t{C}\ta\n1\t{D}\tq", "line 3: the card has no split 'q'"),
        (f"path\tsize\tsha256\n../x\t1\t{H}", "invalid file path"),
        ("", "expected the columns"),
    ],
)
def test_a_wrong_line_of_a_list_is_named(text: str, error: str) -> None:
    with pytest.raises((ValueError, IntegrityError), match=error):
        _parse_list("x.tsv", text.encode(), "sha256" not in text, ("a",), False)


def test_the_lines_of_a_list() -> None:
    text = f"path\tsize\tsha256\tsplit\nages.csv\t1\t{H}\t\ny.png\t2\t{H}\ta\n"
    names, sizes, splits, samples = _parse_list("x.tsv", text.encode(), False, ("a", "b"), False)
    table, image = file_code("ages.csv", H), file_code("y.png", H)
    assert names == {table: "ages.csv", image: "y.png"} and sizes == {table: 1, image: 2}
    assert splits == {"a": {image}, "b": set()} and samples == {}  # a table is in no split
    linked = f"size\tcode\tsample\n1\t{C}\t\n1\t{D}\t"  # an empty sample may be there twice
    assert _parse_list("x.tsv", linked.encode(), True, ("a",), True)[3] == {}
    twice = linked.replace("\t\n", "\tz\n") + "z"
    with pytest.raises(ValueError, match="line 3: another file has the same sample"):
        _parse_list("x.tsv", twice.encode(), True, ("a",), True)
