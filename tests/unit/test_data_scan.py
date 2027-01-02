"""Data scanner, local registry, catalog search and `load_dataset`, on a toy catalog."""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tysirai.catalog import scanner
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, ScanError, scan, verify_split
from tysirai.catalog.tiers import CatalogError, catalog_dirs, core_catalog, find_card
from tysirai.cli.main import app
from tysirai.data.loaders import DataNotFoundError, UnpinnedDatasetWarning, load_dataset
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import CardError

datasets = pytest.importorskip("datasets")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

TEST = "data/test-00000-of-00001.parquet"
TRAIN = "data/train-00000-of-00001.parquet"


def write_parquet(path: Path, texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"img": [f"pixels-{t}".encode() for t in texts], "label": texts})
    pq.write_table(table, path)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A home folder, a catalog with one card, and a copy of its data."""
    home = tmp_path / "home"
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf-datasets"))
    copy = tmp_path / "datasets" / "Toy"
    write_parquet(copy / TEST, ["CAT", "dog", "Owl"])
    write_parquet(copy / TRAIN, ["a", "b"])
    catalog = tmp_path / "catalog"
    card = DatasetCard.parse(
        {
            "name": "lab/Toy-STR",
            "version": "v1",
            "title": "Toy words",
            "tasks": ["str/recognition"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-03",
            },
            "acquire": {"access": "open", "source": "https://example.org/toy"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
            "layers": {"text": {"type": "text.labels", "scheme": "word"}},
            "splits": {"test": {"size": 3}, "train": {"size": 2}},
            "variants": {
                "parquet": {
                    "format": "parquet",
                    "columns": {"image": "img", "text": "label"},
                    "splits": {"test": [TEST], "train": [TRAIN]},
                    "files": {TEST: sha256_file(copy / TEST), TRAIN: sha256_file(copy / TRAIN)},
                }
            },
        }
    )
    card.save(catalog / "Toy-STR")
    (home).mkdir()
    (home / "config.yaml").write_text(
        f"catalogs: [{catalog.as_posix()}]\ndata_roots: [{(tmp_path / 'datasets').as_posix()}]\n",
        encoding="utf-8",
    )
    return {"home": home, "catalog": catalog, "copy": copy, "root": tmp_path / "datasets"}


def toy_card(env: dict[str, Path]) -> DatasetCard:
    return DatasetCard.load(env["catalog"] / "Toy-STR")


def test_catalog_search_order(env: dict[str, Path]) -> None:
    dirs = catalog_dirs()
    assert dirs[0] == env["catalog"] and dirs[-1] == core_catalog()
    found = find_card("lab/Toy-STR@v1")
    assert found.card.name == "lab/Toy-STR" and found.pinned
    assert find_card("lab/Toy-STR@latest").pinned
    assert not find_card("lab/Toy-STR").pinned
    assert find_card("tysirai/IIIT5K-STR@v1").catalog == core_catalog()
    with pytest.raises(CatalogError, match="not found"):
        find_card("lab/Toy-STR@v2")
    with pytest.raises(CatalogError, match="no catalog"):
        find_card("lab/Nothing")
    with pytest.raises(CatalogError):
        find_card("hf://lab/Toy-STR")


def test_scan_finds_a_complete_copy(env: dict[str, Path]) -> None:
    copies = scan([env["root"]], [toy_card(env)])
    assert len(copies) == 1
    copy = copies[0]
    assert Path(copy.root) == env["copy"]
    assert copy.complete and sorted(copy.splits_ok) == ["test", "train"]
    assert copy.missing == copy.changed == copy.extra == []


def test_scan_reports_changed_and_extra(env: dict[str, Path]) -> None:
    write_parquet(env["copy"] / TEST, ["CAT", "dog", "Owl", "new"])
    write_parquet(env["copy"] / "data" / "other-00000-of-00001.parquet", ["x"])
    (copy,) = scan([env["root"]], [toy_card(env)])
    assert copy.changed == [TEST] and copy.missing == []
    assert copy.extra == ["data/other-00000-of-00001.parquet"]
    assert copy.splits_ok == ["train"] and not copy.complete


def test_scan_reports_missing(env: dict[str, Path]) -> None:
    (env["copy"] / TRAIN).unlink()
    (copy,) = scan([env["root"]], [toy_card(env)])
    assert copy.missing == [TRAIN] and copy.splits_ok == ["test"]


def test_same_file_names_are_not_a_copy(env: dict[str, Path], tmp_path: Path) -> None:
    other = tmp_path / "other" / "Words"
    write_parquet(other / TEST, ["something", "else"])
    write_parquet(other / TRAIN, ["more"])
    assert scan([tmp_path / "other"], [toy_card(env)]) == []


def test_registry_avoids_hashing_again(env: dict[str, Path], monkeypatch) -> None:
    registry = Registry()
    copies = scan([env["root"]], [toy_card(env)], registry)
    registry.update(copies, [env["root"]])
    registry.save()
    calls = []
    monkeypatch.setattr(scanner, "sha256_file", lambda p: calls.append(p) or "0" * 64)
    again = Registry()
    (copy,) = scan([env["root"]], [toy_card(env)], again)
    assert calls == [] and copy.complete
    os.utime(env["copy"] / TEST, ns=(1, 1))  # a changed time: hashed again
    (copy,) = scan([env["root"]], [toy_card(env)], again)
    assert len(calls) == 1 and copy.changed == [TEST]


def test_registry_file_is_parsed_again_only_after_a_change(
    env: dict[str, Path], monkeypatch
) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    parsed, loads = [], json.loads
    monkeypatch.setattr(scanner.json, "loads", lambda text: parsed.append(1) or loads(text))
    first, second = Registry(), Registry()
    assert len(parsed) == 1 and first.copies == second.copies == registry.copies
    first.update([], [env["root"]])  # not saved: the other one and the next one keep the copy
    assert first.copies == {} and len(second.copies) == len(Registry().copies) == 1
    assert len(parsed) == 1
    stat = registry.path.stat()
    registry.save()  # the same size, and the same time as before: another file
    os.utime(registry.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert registry.path.stat().st_size == stat.st_size
    assert len(Registry().copies) == 1 and len(parsed) == 2
    first.save()  # a new scan
    assert Registry().copies == {} and len(parsed) == 2
    registry.path.unlink()
    assert Registry().copies == {}


@pytest.mark.parametrize("rehash", [False, True])
def test_a_changed_file_of_no_split_is_refused(env: dict[str, Path], rehash: bool) -> None:
    table, readme = env["copy"] / "labels.csv", env["copy"] / "README.csv"
    table.write_text("a,1\n", encoding="utf-8")
    readme.write_text("text\n", encoding="utf-8")
    data = toy_card(env).model_dump(mode="json", exclude_none=True)
    data["variants"]["parquet"]["files"] |= {p.name: sha256_file(p) for p in (table, readme)}
    card = DatasetCard.parse(data)
    registry = Registry()
    (copy,) = scan([env["root"]], [card], registry)
    test = [env["copy"] / TEST]
    assert verify_split(copy, card, "test", registry, rehash=rehash) == test
    readme.unlink()  # not there: the copy stays usable, as before
    assert verify_split(copy, card, "test", registry, rehash=rehash) == test
    stat = table.stat()
    table.write_text("a,2\n", encoding="utf-8")
    if rehash:  # the same size and time: only the hash tells
        os.utime(table, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        os.utime(table, ns=(1, 1))
    with pytest.raises(ScanError, match=r"labels\.csv does not match"):
        verify_split(copy, card, "test", registry, rehash=rehash)


def test_a_copy_with_a_changed_file_of_no_split_is_not_complete(env: dict[str, Path]) -> None:
    table, readme = env["copy"] / "labels.csv", env["copy"] / "README.csv"
    table.write_text("a,1\n", encoding="utf-8")
    readme.write_text("text\n", encoding="utf-8")
    data = toy_card(env).model_dump(mode="json", exclude_none=True)
    data["variants"]["parquet"]["files"] |= {p.name: sha256_file(p) for p in (table, readme)}
    DatasetCard.parse(data).save(env["catalog"] / "Toy-STR")
    good = env["root"] / "Zoo"  # scanned after the other one
    shutil.copytree(env["copy"], good)
    (good / readme.name).unlink()  # a missing file of no split changes nothing
    table.write_text("a,2\n", encoding="utf-8")
    registry = Registry()
    copies = scan([env["root"]], [toy_card(env)], registry)
    registry.update(copies, [env["root"]])
    registry.save()
    assert {Path(c.root).name: (c.splits_ok, c.changed) for c in copies} == {
        "Toy": ([], ["labels.csv"]),
        "Zoo": (["test", "train"], []),
    }
    assert load_dataset("lab/Toy-STR@v1", split="test")["text"] == ["CAT", "dog", "Owl"]


def test_the_error_without_a_good_copy_names_the_changed_file(env: dict[str, Path]) -> None:
    card, table = toy_card(env), env["copy"] / "labels.csv"
    table.write_text("a,1\n", encoding="utf-8")
    data = card.model_dump(mode="json", exclude_none=True)
    data["variants"]["parquet"]["files"] |= {table.name: sha256_file(table)}
    card = DatasetCard.parse(data)
    card.save(env["catalog"] / "Toy-STR")
    data["variants"]["parquet"]["files"] |= {TRAIN: "0" * 64}  # v2 has another file of `train`
    newer = DatasetCard.parse({**data, "version": "v2"})
    newer.save(env["home"].parent / "newer" / "Toy-STR")
    folders = [env["catalog"].as_posix(), (env["home"].parent / "newer").as_posix()]
    (env["home"] / "config.yaml").write_text(f"catalogs: {folders}\n", encoding="utf-8")

    def error(ref: str, split: str) -> str:
        registry = Registry()
        registry.update(scan([env["root"]], [card, newer], registry), [env["root"]])
        registry.save()
        with pytest.raises(DataNotFoundError) as err:
            load_dataset(ref, split=split)
        return str(err.value)

    plain = "no local copy of lab/Toy-STR@{} split {!r}. Obtain the data (https://example.org/toy)"
    assert error("lab/Toy-STR@v2", "train").startswith(plain.format("v2", "train"))  # a good v1
    for name in (TRAIN, TEST):
        (env["copy"] / name).write_bytes(b"cut")
    for split, name in (("test", TEST), ("train", TRAIN)):  # the file that the split needs
        found = error("lab/Toy-STR@v1", split)
        assert f"split {split!r}; {env['copy']} has a changed {name}. Obtain the data" in found
    write_parquet(env["copy"] / TEST, ["CAT", "dog", "Owl"])
    table.write_text("a,2\n", encoding="utf-8")  # a file of no split, which any split can use
    assert f"; {env['copy']} has a changed labels.csv. " in error("lab/Toy-STR@v1", "test")
    shutil.rmtree(env["copy"])
    assert error("lab/Toy-STR@v1", "test").startswith(plain.format("v1", "test"))


def _refused(env: dict[str, Path], split: str) -> str:
    with pytest.raises(DataNotFoundError) as err:
        load_dataset("lab/Toy-STR@v1", split=split)
    return str(err.value)


def test_a_damaged_folder_that_is_not_there_now_is_not_named(env: dict[str, Path]) -> None:
    (env["copy"] / TEST).write_bytes(b"cut")
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    assert f"{env['copy']} has a changed {TEST}" in _refused(env, "test")
    env["copy"].rename(env["copy"].with_name("away"))  # a disk that is disconnected, no new scan
    assert "has a changed" not in _refused(env, "test")


def test_a_variant_without_the_split_is_not_named(env: dict[str, Path]) -> None:
    table = env["copy"] / "labels.csv"
    table.write_text("a,1\n", encoding="utf-8")
    data = toy_card(env).model_dump(mode="json", exclude_none=True)
    data["variants"]["parquet"]["files"] |= {table.name: sha256_file(table)}
    del data["variants"]["parquet"]["splits"]["test"]  # the card still has the split
    card = DatasetCard.parse(data)
    card.save(env["catalog"] / "Toy-STR")
    table.write_text("a,2\n", encoding="utf-8")  # a file of no split
    (env["copy"] / TRAIN).write_bytes(b"cut")
    registry = Registry()
    registry.update(scan([env["root"]], [card], registry), [env["root"]])
    registry.save()
    assert "has a changed" in _refused(env, "train")
    assert "has a changed" not in _refused(env, "test")  # a repair would not give it


def test_registry_index_resolves_the_copy_root(env: dict[str, Path], monkeypatch) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    (copy,) = registry.copies.values()
    copy.root = str(Path(copy.root) / ".." / Path(copy.root).name)  # a root not resolved
    registry._files = None
    calls = []
    monkeypatch.setattr(scanner, "sha256_file", lambda p: calls.append(p) or "0" * 64)
    (copy,) = scan([env["root"]], [toy_card(env)], registry)
    assert calls == [] and copy.complete


def test_find_card_reads_only_its_own_card(env: dict[str, Path]) -> None:
    broken = env["catalog"] / "Broken"
    broken.mkdir()
    (broken / "card.yaml").write_text("name: [not, a, card]\n", encoding="utf-8")
    assert find_card("lab/Toy-STR@v1").card.name == "lab/Toy-STR"
    (env["catalog"] / "Toy-STR" / "card.yaml").write_text("name: [broken]\n", encoding="utf-8")
    with pytest.raises(CardError):  # its own card unreadable: an error, not the next catalog
        find_card("lab/Toy-STR@v1")


def test_registry_update_replaces_copies_under_scanned_roots(env: dict[str, Path]) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    assert len(registry.copies) == 1
    registry.update([], [env["root"]])
    assert registry.copies == {}


def test_load_dataset(env: dict[str, Path]) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    data = load_dataset("lab/Toy-STR@v1", split="test")
    assert data.column_names == ["sample_id", "image", "text"]
    assert len(data) == 3
    assert data[0] == {"sample_id": "test/0", "image": b"pixels-CAT", "text": "CAT"}
    assert data["sample_id"] == ["test/0", "test/1", "test/2"]


def test_load_dataset_offline(env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    assert len(load_dataset("lab/Toy-STR@v1", split="train")) == 2


def test_load_dataset_errors(env: dict[str, Path]) -> None:
    with pytest.raises(DataNotFoundError, match="tysirai data scan"):
        load_dataset("lab/Toy-STR@v1", split="test")
    with pytest.raises(DataNotFoundError, match="no split"):
        load_dataset("lab/Toy-STR@v1", split="valid")
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    with pytest.warns(UnpinnedDatasetWarning):
        load_dataset("lab/Toy-STR", split="test")
    write_parquet(env["copy"] / TEST, ["changed"])
    with pytest.raises(ScanError, match="does not match"):
        load_dataset("lab/Toy-STR@v1", split="test")
    (env["copy"] / TEST).unlink()
    with pytest.raises(ScanError, match="missing"):
        load_dataset("lab/Toy-STR@v1", split="test")


def test_verify_hashes_files_with_the_same_size_and_time(env: dict[str, Path]) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["data", "scan", str(env["root"])]).exit_code == 0
    path = env["copy"] / TEST
    stat, data = path.stat(), bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF  # one byte changed: same size
    path.write_bytes(bytes(data))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # and the time of the record
    assert runner.invoke(app, ["data", "scan", str(env["root"])]).exit_code == 0  # not seen
    result = runner.invoke(app, ["data", "scan", str(env["root"]), "--verify", "--json"])
    assert result.exit_code == 1, result.output
    (bad,) = json.loads(result.output)["damaged"]
    assert bad["changed"] == [TEST]


def test_cli_scan_and_list(env: dict[str, Path]) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["data", "scan", "--json"])  # data_roots of the configuration
    assert result.exit_code == 0, result.output
    (copy,) = json.loads(result.output)["copies"]
    assert copy["name"] == "lab/Toy-STR" and sorted(copy["splits_ok"]) == ["test", "train"]
    assert (env["home"] / "registry.sqlite").is_file()
    result = runner.invoke(app, ["data", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = {r["name"]: r for r in json.loads(result.output)}
    assert rows["lab/Toy-STR@v1"]["local"] == ["test", "train"]
    assert "tysirai/IIIT5K-STR@v1" in rows
    away = env["copy"].rename(env["copy"].with_name("away"))  # a disk that is not connected
    result = runner.invoke(app, ["data", "list", "--json"])
    rows = {r["name"]: r for r in json.loads(result.output)}
    assert rows["lab/Toy-STR@v1"]["local"] == [] and len(Registry().copies) == 1
    with pytest.raises(DataNotFoundError, match="no local copy"):
        load_dataset("lab/Toy-STR@v1", split="test")
    away.rename(env["copy"])
    write_parquet(env["copy"] / TEST, ["changed"])
    result = runner.invoke(app, ["data", "scan", str(env["root"])])
    assert result.exit_code == 1


def test_cli_scan_needs_a_folder(env: dict[str, Path]) -> None:
    (env["home"] / "config.yaml").write_text("{}", encoding="utf-8")
    result = CliRunner().invoke(app, ["data", "scan"])
    assert result.exit_code == 2
    result = CliRunner().invoke(app, ["data", "scan", str(env["root"] / "absent")])
    assert result.exit_code == 2


def test_scan_from_inside_a_copy(env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(env["copy"])
    (copy,) = scan([Path(".")], [toy_card(env)])
    assert Path(copy.root) == env["copy"].resolve() and copy.complete


def test_scan_stops_on_unreadable_folder(env: dict[str, Path], monkeypatch) -> None:
    def walk(root, onerror=None):
        onerror(PermissionError("denied"))
        yield from ()

    monkeypatch.setattr(scanner.os, "walk", walk)
    with pytest.raises(PermissionError):
        scan([env["root"]], [toy_card(env)])


def test_registry_lock(env: dict[str, Path]) -> None:
    with Registry.locked() as registry:
        registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
        registry.save()
        assert (env["home"] / "registry.sqlite.lock").exists()
    assert len(Registry().copies) == 1


def test_old_registry_is_moved(env: dict[str, Path]) -> None:
    (copy,) = scan([env["root"]], [toy_card(env)])
    old = env["home"] / "data.json"
    text = json.dumps({"schema": "data-registry/1", "copies": [asdict(copy)]})
    old.write_text(text, encoding="utf-8")
    assert list(Registry().copies.values()) == [copy]
    assert (env["home"] / "registry.sqlite").is_file() and old.read_text(encoding="utf-8") == text
    old.write_text("not read again", encoding="utf-8")
    assert list(Registry().copies.values()) == [copy]


def test_old_registry_is_read_where_nothing_can_be_written(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    (copy,) = scan([env["root"]], [toy_card(env)])
    text = json.dumps({"schema": "data-registry/1", "copies": [asdict(copy)]})
    (env["home"] / "data.json").write_text(text, encoding="utf-8")

    def refuse(path: Path) -> None:
        raise PermissionError(path)

    monkeypatch.setattr(scanner, "_lock", refuse)
    assert list(Registry().copies.values()) == [copy]
    assert not (env["home"] / "registry.sqlite").exists()


def test_files_of_a_copy_are_read_late(env: dict[str, Path]) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    (copy,), (late,) = Registry().copies.values(), Registry(registry.path).copies.values()
    assert "_all" not in vars(copy.files)
    changed = Registry()
    changed.copies[copy.key] = replace(copy, splits_ok=["test"])  # the same files
    changed.save()
    (now,) = Registry().copies.values()
    assert now.splits_ok == ["test"] and now.files == registry.copies[copy.key].files
    registry.save()  # the copy of another scan
    with pytest.raises(ScanError, match="another scan has replaced this copy"):
        len(replace(late, files=scanner.StoredFiles(registry.path, late.files.number)).files)


def test_a_failed_write_changes_nothing(env: dict[str, Path]) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    (copy,) = registry.copies.values()
    bad = replace(copy, root="other", files={"a": scanner.FileRecord(1, 1, "no code")})
    broken = Registry()
    broken.copies = {bad.key: bad}
    with pytest.raises(ValueError, match="hexadecimal"):
        broken.save()
    assert list(Registry().copies.values()) == [copy]
    registry.path.write_bytes(b"no registry" * 200)
    with pytest.raises(ScanError, match="cannot be used"):
        Registry()


def test_scans_at_the_same_time_keep_all_copies(env: dict[str, Path]) -> None:
    (copy,) = scan([env["root"]], [toy_card(env)])

    def add(number: int) -> None:
        with Registry.locked() as registry:
            new = replace(copy, root=f"{copy.root}{number}")
            registry.copies[new.key] = new
            registry.save()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(16)))
    copies = Registry().copies.values()
    assert len(copies) == 16 and all(c.files == copy.files for c in copies)


def test_lost_copies_are_reported(env: dict[str, Path]) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["data", "scan"]).exit_code == 0
    write_parquet(env["copy"] / TEST, ["changed"])
    write_parquet(env["copy"] / TRAIN, ["changed"])  # no file matches: not a copy any more
    result = runner.invoke(app, ["data", "scan", "--json"])
    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["copies"] == report["damaged"] == []
    assert report["lost"][0]["name"] == "lab/Toy-STR"


def test_rehash_ignores_the_registry(env: dict[str, Path], monkeypatch) -> None:
    registry = Registry()
    registry.update(scan([env["root"]], [toy_card(env)], registry), [env["root"]])
    registry.save()
    calls = []
    real = scanner.sha256_file
    monkeypatch.setattr(scanner, "sha256_file", lambda p: calls.append(p) or real(p))
    load_dataset("lab/Toy-STR@v1", split="test")
    assert calls == []
    load_dataset("lab/Toy-STR@v1", split="test", rehash=True)
    assert len(calls) == 1


def test_a_later_catalog_gives_the_requested_version(env: dict[str, Path], tmp_path: Path) -> None:
    card = toy_card(env)
    newer = tmp_path / "newer"
    card.model_copy(update={"version": "v2"}).save(newer / "Toy-STR")
    dirs = [newer, env["catalog"]]
    assert find_card("lab/Toy-STR@v1", dirs).catalog == env["catalog"]
    assert find_card("lab/Toy-STR@v2", dirs).catalog == newer
    assert find_card("lab/Toy-STR", dirs).card.version == "v2"
    with pytest.raises(CatalogError, match="the catalogs have"):
        find_card("lab/Toy-STR@v3", dirs)


def test_scan_knows_every_version_of_every_catalog(env: dict[str, Path], tmp_path: Path) -> None:
    from tysirai.catalog.tiers import all_cards

    newer = tmp_path / "newer"
    toy_card(env).model_copy(update={"version": "v2"}).save(newer / "Toy-STR")
    cards = all_cards([newer, env["catalog"]])
    assert {("lab/Toy-STR", "v1"), ("lab/Toy-STR", "v2")} <= {(c.name, c.version) for c in cards}
    found = {c.version for c in scan([env["root"]], cards)}
    assert found == {"v1", "v2"}  # same files: a copy of both versions


def test_sibling_versions_are_kept_but_not_damage(env: dict[str, Path]) -> None:
    from tysirai.catalog.scanner import damaged

    card = toy_card(env)
    variant = card.variants["parquet"].model_copy(deep=True)
    variant.files[TRAIN] = "f" * 64  # v2 shares the test file and expects another train file
    sibling = card.model_copy(update={"version": "v2", "variants": {"parquet": variant}})
    copies = {c.version: c for c in scan([env["root"]], [card, sibling])}
    assert copies["v1"].complete
    assert copies["v2"].changed == [TRAIN] and copies["v2"].splits_ok == ["test"]  # loadable
    assert damaged(list(copies.values())) == []
    assert damaged([copies["v2"]]) == [copies["v2"]]  # without the complete v1: damage
    copies["v2"].files[TRAIN] = copies["v2"].files[TRAIN].__class__(1, 1, "e" * 64)
    assert damaged(list(copies.values())) == [copies["v2"]]  # v1 does not hold that file


def test_a_card_of_a_configured_catalog_needs_no_core_catalog(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.catalog.source import CatalogUnavailableError

    monkeypatch.setenv("TYSIRAI_CATALOG", "file:///no/such/catalog")  # unavailable
    assert find_card("lab/Toy-STR@v1").catalog == env["catalog"]
    with pytest.raises(CatalogUnavailableError):
        find_card("tysirai/IIIT5K-STR@v1")


def test_a_command_says_once_that_it_waits_for_the_registry(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(scanner, "SILENT_WAIT", 0.1)
    with Registry.locked():
        pass
    assert not caplog.records  # nobody else uses it

    def wait() -> None:
        with Registry.locked():
            pass

    with ThreadPoolExecutor(1) as pool:
        with Registry.locked():
            waiting = pool.submit(wait)
            with pytest.raises(TimeoutError):  # it waits on after the message
                waiting.result(timeout=1)
        waiting.result(timeout=30)
    (record,) = caplog.records
    assert "waiting for it" in record.getMessage() and "registry.sqlite" in record.getMessage()


def test_threads_give_the_same_copy(env: dict[str, Path], monkeypatch) -> None:
    """A copy of many files is read by several threads, with the same result."""
    (env["copy"] / TRAIN).unlink()
    write_parquet(env["copy"] / TEST, ["changed"])
    found = []
    for many in (scanner.MANY_FILES, 1):  # one thread, then several
        monkeypatch.setattr(scanner, "MANY_FILES", many)
        card = find_card("lab/Toy-STR").card
        variant = card.variants["parquet"]
        copy = scanner.check_copy(card, "parquet", variant, env["copy"], Registry())
        found.append((copy.missing, copy.changed, copy.splits_ok, copy.files))
    assert found[0] == found[1]
    assert found[0][:3] == ([TRAIN], [TEST], [])
