"""Download and extraction of the archives of a dataset, on small synthetic archives."""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from tysirai import service
from tysirai.catalog import listed
from tysirai.cli.main import app
from tysirai.data import archives
from tysirai.data.archives import Entry, plan_extract, read

RULE = {"name": "part{n}.zip", "use": "extract", "into": "p{n}"}


def zipped(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def card(tmp_path: Path, listed: dict[str, bytes], *entries: dict[str, Any]) -> str:
    folder = tmp_path / "Toy"
    folder.mkdir(exist_ok=True)
    files = {
        name: {
            "url": f"https://example.org/{name}",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for name, data in listed.items()
    }
    data = {
        "card": "dataset-card/3",
        "name": "lab/Toy",
        "version": "v1",
        "license": {"name": "MIT"},
        "acquire": {"source": "https://example.org"},
        "files": {"archives": files},
    }
    (folder / "card.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    tree = {"files": "files/1", "card": "lab/Toy@v1", "archives": list(entries or [RULE])}
    (folder / "files.yaml").write_text(yaml.safe_dump(tree), encoding="utf-8")
    return f"file://{folder.as_posix()}"


def written(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()
    }


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """The files of the website, given by a stand-in for gdown."""
    site: dict[str, bytes] = {}
    fake = types.ModuleType("gdown")

    class DownloadError(Exception):
        pass

    def get(url: str, output: str, **_: Any) -> None:
        name = url.rsplit("/", 1)[1]
        if name not in site:
            raise DownloadError("404")
        Path(output).write_bytes(site[name])

    fake.download = get  # type: ignore[attr-defined]
    fake.exceptions = types.SimpleNamespace(DownloadError=DownloadError)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gdown", fake)
    return site


def test_download(tmp_path: Path, web: dict[str, bytes]) -> None:
    a, b = zipped({"x": b"1"}), zipped({"x": b"2"})
    name, to = card(tmp_path, {"part1.zip": a, "part2.zip": b}), tmp_path / "in"
    web["part1.zip"] = a
    plan = service.data_download(name, to)
    assert list(plan["todo"]) == ["part1.zip", "part2.zip"] and not plan["done"]
    assert plan["size"] == len(a) + len(b) and not to.exists()  # a plan writes nothing
    with pytest.raises(service.ServiceError, match=r"part2\.zip was not downloaded"):
        service.data_download(name, to, yes=True)
    web["part2.zip"] = b"another file"
    with pytest.raises(service.ServiceError, match="not the file of the card"):
        service.data_download(name, to, yes=True)
    assert set(written(to)) == {"part1.zip", "part2.zip.unchecked"}  # never its real name
    (to / "part2.zip.unchecked").unlink()
    web["part2.zip"] = b
    assert service.data_download(name, to, yes=True)["done"]
    assert written(to) == {"part1.zip": a, "part2.zip": b}
    (to / "part1.zip").write_bytes(b"mine")
    with pytest.raises(service.ServiceError, match="never replaced"):
        service.data_download(name, to, yes=True)
    assert (to / "part1.zip").read_bytes() == b"mine"


def test_an_archive_in_pieces(tmp_path: Path, web: dict[str, bytes]) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as t:
        info = tarfile.TarInfo("a/1.txt")
        info.size = 3
        t.addfile(info, io.BytesIO(b"one"))
    data = buffer.getvalue()
    name = card(tmp_path, {"all.tar.xz": data}, {"name": "all.tar.xz", "use": "extract"})
    path = tmp_path / "Toy/card.yaml"
    text = yaml.safe_load(path.read_text(encoding="utf-8"))
    urls = [f"https://example.org/all.tar.xz{end}" for end in ("aa", "ab", "ac")]
    text["files"]["archives"]["all.tar.xz"]["url"] = urls
    path.write_text(yaml.safe_dump(text), encoding="utf-8")
    web.update({"all.tar.xzaa": data[:40], "all.tar.xzac": data[90:]})
    to = tmp_path / "in"
    with pytest.raises(service.ServiceError, match="run the command again to continue"):
        service.data_download(name, to, yes=True)
    assert written(to) == {"all.tar.xz.piece-001": data[:40]}
    del web["all.tar.xzaa"]  # a second call does not ask for it again
    web["all.tar.xzab"] = data[40:90]
    assert service.data_download(name, to, yes=True)["done"]
    assert written(to) == {"all.tar.xz": data}
    assert service.data_extract(name, to, tmp_path / "out", yes=True)["done"]
    assert written(tmp_path / "out") == {"a/1.txt": b"one"}


def test_only_listed_files_and_a_single_file(tmp_path: Path) -> None:
    source = tmp_path / "in"
    source.mkdir()
    (source / "all.zip").write_bytes(zipped({"a/1": b"1", "a/2": b"2"}))
    (source / "labels.csv").write_bytes(b"x")
    (source / "other.csv").write_bytes(b"y")
    rules = [
        {"name": "all.zip", "use": "extract", "only": "listed"},
        {"name": "labels.csv", "use": "copy", "into": "tables"},
    ]
    name = card(tmp_path, {"other.csv": b"y"}, *rules)
    path = tmp_path / "Toy/card.yaml"
    about = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(
        yaml.safe_dump(about | {"files": about["files"] | {"list": "list.tsv"}}), encoding="utf-8"
    )
    (tmp_path / "Toy/list.tsv").write_text("path\tsize\na/2\t1\n", encoding="utf-8")
    assert service.data_extract(name, source)["skipped"].keys() == {"other.csv"}  # not in silence
    for _ in range(2):  # the second call finds everything there
        assert service.data_extract(name, source, tmp_path / "out", yes=True)["done"]
        assert written(tmp_path / "out") == {"a/2": b"2", "tables/labels.csv": b"x"}
    (tmp_path / "Toy/list.tsv").write_text("size\tcode\n1\tab\n", encoding="utf-8")
    with pytest.raises(service.ServiceError, match="readable names"):
        service.data_extract(name, source)
    with pytest.raises(ValueError, match="are for use: extract"):
        Entry.model_validate({"name": "a.csv", "use": "copy", "only": "listed"})


def test_only_files_with_a_place_in_the_tree(tmp_path: Path) -> None:
    source = tmp_path / "in"
    source.mkdir()
    inside = {"a/x1.jpg": b"1", "__MACOSX/a/._x1.jpg": b"2", "a/.DS_Store": b"3", "a.csv": b"4"}
    (source / "all.zip").write_bytes(zipped(inside))
    name = card(tmp_path, {}, {"name": "all.zip", "use": "extract", "only": "tree"})
    path = tmp_path / "Toy/files.yaml"
    files = yaml.safe_load(path.read_text(encoding="utf-8"))
    tree = [{"path": "{folder}/{word}.jpg"}, {"path": "a.csv"}]
    path.write_text(yaml.safe_dump(files | {"tree": tree}), encoding="utf-8")
    assert service.data_extract(name, source, tmp_path / "out", yes=True)["done"]
    assert written(tmp_path / "out") == {"a/x1.jpg": b"1", "a.csv": b"4"}


def test_an_archive_without_an_address(tmp_path: Path, web: dict[str, bytes]) -> None:
    data = zipped({"x": b"1"})
    name, to = card(tmp_path, {"part1.zip": data}), tmp_path / "in"
    path = tmp_path / "Toy/card.yaml"
    about = yaml.safe_load(path.read_text(encoding="utf-8"))
    del about["files"]["archives"]["part1.zip"]["url"]
    path.write_text(yaml.safe_dump(about), encoding="utf-8")
    plan = service.data_download(name, to, yes=True)
    assert plan["missing"] == ["part1.zip"] and not plan["todo"]
    shown = CliRunner().invoke(app, ["data", "download", name, "--to", str(to), "--yes"])
    assert "no address" in shown.output and "complete" not in shown.output
    to.mkdir()
    (to / "part1.zip").write_bytes(data)
    assert service.data_download(name, to)["ready"] == ["part1.zip"]
    assert service.data_extract(name, to, tmp_path / "out", yes=True)["done"]


def test_an_alternative_is_only_used_by_name(tmp_path: Path, web: dict[str, bytes]) -> None:
    official, other = zipped({"x": b"1"}), zipped({"y": b"2"})
    name, to = card(tmp_path, {"part1.zip": official}), tmp_path / "in"
    path = tmp_path / "Toy/card.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    archive = {
        "url": "https://example.net/crops.zip",
        "size": len(other),
        "sha256": hashlib.sha256(other).hexdigest(),
    }
    about = {
        "what": "crops",
        "url": "https://example.net",
        "by": "somebody",
        "same_as_official": "unknown",
        "checked": "2026-12-30",
    }
    listed = {"cropped": about | {"archives": {"crops.zip": archive}}, "page": about}
    path.write_text(yaml.safe_dump(data | {"alternatives": listed}), encoding="utf-8")

    plan = service.data_download(name, to)
    assert list(plan["todo"]) == ["part1.zip"] and list(plan["alternatives"]) == ["cropped", "page"]
    shown = CliRunner().invoke(app, ["data", "download", name, "--to", str(to)])
    assert "--alternative cropped" in shown.output
    web["crops.zip"] = other
    args = ["data", "download", name, "--to", str(to), "--alternative", "cropped", "--yes"]
    shown = CliRunner().invoke(app, args)
    assert shown.exit_code == 0 and "Not the official files" in shown.output
    assert written(to) == {"crops.zip": other}
    made = service.data_extract(name, to, tmp_path / "out", yes=True, alternative="cropped")
    assert made["done"] and written(tmp_path / "out") == {"y": b"2"}
    tree = yaml.safe_load((tmp_path / "Toy/files.yaml").read_text(encoding="utf-8"))
    tree["archives"].append({"name": "crops.zip", "use": "extract", "into": "crops"})
    (tmp_path / "Toy/files.yaml").write_text(yaml.safe_dump(tree), encoding="utf-8")
    service.data_extract(name, to, tmp_path / "out2", yes=True, alternative="cropped")
    assert written(tmp_path / "out2") == {"crops/y": b"2"}
    (to / "part1.zip").write_bytes(official)
    made = service.data_extract(name, to, tmp_path / "out3", yes=True)
    assert made["skipped"] == {"crops.zip": "of --alternative cropped"}
    assert written(tmp_path / "out3") == {"p1/x": b"1"}
    with pytest.raises(service.ServiceError, match="has no alternative 'small'; it has: cropped"):
        service.data_download(name, to, alternative="small")
    with pytest.raises(service.ServiceError, match="no addresses"):
        service.data_download(name, to, alternative="page")
    listed["cropped"]["archives"] = {"../crops.zip": archive}
    path.write_text(yaml.safe_dump(data | {"alternatives": listed}), encoding="utf-8")
    with pytest.raises(service.ServiceError, match="cannot read the archives"):
        service.data_download(name, to)


def test_a_name_with_accents_and_no_flag(tmp_path: Path) -> None:
    data = zipped({"s/é_ñ.txt": b"one"})  # the flag 0x800, that the name is UTF-8, is taken away
    for mark, at in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        place = data.index(mark) + at
        assert data[place : place + 2] == b"\x00\x08"
        data = data[:place] + b"\x00\x00" + data[place + 2 :]
    (tmp_path / "in").mkdir()
    (tmp_path / "in/part1.zip").write_bytes(data)
    name = card(tmp_path, {"part1.zip": data}, RULE | {"strip": "s"})
    service.data_extract(name, tmp_path / "in", tmp_path / "out", yes=True)
    assert written(tmp_path / "out") == {"p1/é_ñ.txt": b"one"}


def test_extract(tmp_path: Path) -> None:
    a = zipped({"s/f.txt": b"one", "__MACOSX/f": b"", "s/.DS_Store": b""})
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w:gz") as t:
        info = tarfile.TarInfo("deep/g.txt")
        info.size = 3
        t.addfile(info, io.BytesIO(b"two"))
    source, to = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    (source / "part1.zip").write_bytes(a)
    (source / "more.tar.gz").write_bytes(tar.getvalue())
    (source / "partx.zip").write_bytes(a)  # a part has no letters
    name = card(
        tmp_path,
        {"part1.zip": a, "part2.zip": a},
        RULE | {"strip": "s"},
        {"name": "more*", "use": "extract", "flat": True},
    )
    plan = service.data_extract(name, source, to)
    assert plan["todo"] == {
        "more.tar.gz": {"files": 1, "size": 3},
        "part1.zip": {"files": 1, "size": 3},
    }
    assert plan["missing"] == ["part2.zip"] and "partx.zip" in plan["skipped"]
    assert not to.exists()
    service.data_extract(name, source, to, yes=True)
    assert written(to) == {"p1/f.txt": b"one", "g.txt": b"two"}
    again = service.data_extract(name, source, to, yes=True)
    assert again["todo"] == {} and again["ready"] == ["more.tar.gz", "part1.zip"]
    (to / "g.txt").write_bytes(b"mine!")
    with pytest.raises(service.ServiceError, match="never replaced"):
        service.data_extract(name, source, to, yes=True)
    assert (to / "g.txt").read_bytes() == b"mine!"


@pytest.mark.parametrize("inside", ["../f", "/f", "a/../../f", "C:/f", "f:stream"])
def test_a_path_outside_the_folder_is_refused(tmp_path: Path, inside: str) -> None:
    source = tmp_path / "in"
    source.mkdir()
    (source / "part1.zip").write_bytes(zipped({inside: b"x"}))
    with pytest.raises(service.ServiceError, match="unsafe or unexpected path"):
        service.data_extract(card(tmp_path, {}), source, tmp_path / "out", yes=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("system", ["nt", "posix"])
def test_a_name_with_a_colon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str) -> None:
    source, odd = tmp_path / "in", "wiki/1_08:04.jpg"
    source.mkdir()
    (source / "a.zip").write_bytes(zipped({odd: b"x"}))
    name = card(tmp_path, {}, {"name": "a.zip", "use": "extract"})
    monkeypatch.setattr(listed, "os", types.SimpleNamespace(name=system))
    plan = plan_extract(read(name), source, tmp_path / "out")
    ((_, path, _),) = plan.todo[str(source / "a.zip")]
    assert path == ("wiki/1_08%3A04.jpg" if system == "nt" else odd)
    assert listed.card_name(path) == odd  # the scan and the loader read the name of the release


def test_only_some_archives(tmp_path: Path, web: dict[str, bytes]) -> None:
    web |= {"wiki.zip": zipped({"x": b"1"}), "imdb.zip": zipped({"y": b"2"})}
    name, to = card(tmp_path, dict(web), {"name": "*", "use": "extract"}), tmp_path / "in"
    done = service.data_download(name, to, yes=True, only=["wi*"])
    assert written(to).keys() == {"wiki.zip"} and not done["missing"]
    assert service.data_extract(name, to, tmp_path / "all")["missing"] == ["imdb.zip"]
    done = service.data_extract(name, to, tmp_path / "out", yes=True, only=["wi*"])
    assert not done["missing"] and written(tmp_path / "out") == {"x": b"1"}
    with pytest.raises(service.ServiceError, match=r"no archive \['other'\]"):
        service.data_download(name, to, only=["other"])


def test_bad_archives_are_refused(tmp_path: Path) -> None:
    source, to = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    name = card(tmp_path, {}, {"name": "*", "use": "extract"})
    with pytest.raises(service.ServiceError, match="no archive in"):
        service.data_extract(name, source, to)
    (source / "a.zip").write_bytes(zipped({"f": b"1"}))
    (source / "b.zip").write_bytes(zipped({"F": b"2"}))  # one file on Windows and macOS
    with pytest.raises(service.ServiceError, match="both have F"):
        service.data_extract(name, source, to)
    (source / "b.zip").unlink()
    with tarfile.open(source / "c.tar", "w") as t:
        link = tarfile.TarInfo("l")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc"
        t.addfile(link)
    with pytest.raises(service.ServiceError, match="links or devices"):
        service.data_extract(name, source, to)
    (source / "c.tar").unlink()
    raw = bytearray(zipped({"f": b"content of the file"}))
    raw[raw.index(b"content")] ^= 1
    (source / "a.zip").write_bytes(raw)
    with pytest.raises(service.ServiceError, match=r"a\.zip is damaged"):
        service.data_extract(name, source, to, yes=True)
    assert written(to) == {}  # neither the file nor its part


def test_a_wrong_card_is_refused(tmp_path: Path) -> None:
    with pytest.raises(service.ServiceError, match="no addresses"):
        service.data_download(card(tmp_path, {}), tmp_path / "in")
    with pytest.raises(service.ServiceError, match="cannot read the archives"):
        service.data_download(card(tmp_path, {"../x.zip": b"x"}), tmp_path / "in")
    with pytest.raises(service.ServiceError, match="not parts of the name"):
        service.data_extract(card(tmp_path, {}, RULE | {"into": "{day}"}), tmp_path)
    with pytest.raises(service.UsageError):
        service.data_download("Toy", tmp_path / "in")


def test_a_name_is_found_in_the_catalogs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card(tmp_path, {"part1.zip": b"x"})
    monkeypatch.setattr(archives, "catalog_dirs", lambda core=True: [tmp_path])
    assert service.data_download("lab/Toy@v1", tmp_path / "in")["dataset"] == "lab/Toy@v1"
    with pytest.raises(service.ServiceError, match=r"the catalogs have \['v1'\]"):
        service.data_download("lab/Toy@v2", tmp_path / "in")
