"""`load_dataset` with several datasets and with random parts, and the audit of a dataset."""

from __future__ import annotations

import gzip
import shutil
import warnings
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_listed_cards import catalog, photos, sha, write  # noqa: F401  (fixtures)
from typer.testing import CliRunner

from tysirai import service
from tysirai.catalog.listed import file_code
from tysirai.cli.main import app
from tysirai.data.loaders import DataNotFoundError, IdenticalFilesWarning, load_dataset

TOY, NAMED = "lab/Toy@v2", "lab/Named@v1"


@pytest.fixture
def named(photos: Path, tmp_path: Path) -> Path:  # noqa: F811
    """A second dataset, whose names have words: `7_MarieCurié_30_f.png`, four per person."""
    rows = ["size\tcode"]
    source = next((tmp_path / "data").rglob("*_x0*")).read_bytes()
    for n in range(40):
        path = f"images/{n}_Per_{n // 4}é_{20 + n}_{'mf'[n % 2]}.png"
        # the image 3 of the first person is there again as image 20, of another person
        data = source + b"%d" % (3 if n == 20 else n)
        write(tmp_path / "named" / path, data)
        rows.append(f"{len(data)}\t{file_code(path, sha(data))}")
    folder = photos / "Named"
    listed = write(folder / "manifests/release.tsv.gz", gzip.compress("\n".join(rows).encode()))
    place = {"path": "images/{n}_{identity}_{age}_{gender}.png", "field": "image"}
    entry = place | {"labels": "in the name"}
    tree = write(folder / "files.yaml", {"files": "files/1", "card": NAMED, "tree": [entry]})
    card = yaml.safe_load((photos / "Toy/card.yaml").read_text(encoding="utf-8"))
    pattern = r"[0-9]+_(.+)_[0-9]+_[mf]\.png$"
    card |= {
        "name": "lab/Named",
        "version": "v1",
        "samples": card["samples"] | {"cluster": {"unit": "subject", "pattern": pattern}},
        "layers": {
            "age": card["layers"]["age"],
            "gender": card["layers"]["gender"] | {"values": {"m": "a", "f": "b"}},
            "identity": {"type": "face.identity", "scheme": "name"},
        },
        "splits": {"all": {"size": 40}},
        "sha256": {"files.yaml": tree, "manifests/release.tsv.gz": listed},
    }
    write(folder / "card.yaml", card)
    (copy,) = service.data_scan([tmp_path / "named"])["copies"]
    assert copy["splits_ok"] == ["all"]
    return folder


def test_labels_with_words_in_a_file_name(named: Path) -> None:
    row = load_dataset(NAMED, "all")
    first = {r["sample_id"]: r for r in row}["images/5_Per_1é_25_f.png"]
    assert (first["identity"], first["age"], first["gender"]) == ("Per_1é", 25, "b")


def test_several_datasets_as_one_table(named: Path) -> None:
    data = load_dataset([TOY, NAMED], "all", needs=["age"])
    assert data.column_names == ["sample_id", "age", "dataset"]
    assert data["dataset"][:] == [TOY] * 6 + [NAMED] * 40
    shared = load_dataset([TOY, NAMED], "all")
    assert shared.column_names == ["sample_id", "image", "age", "gender", "dataset"]
    assert shared[0]["image"].mode == shared[45]["image"].mode == "RGB"
    with pytest.raises(DataNotFoundError, match=r"lab/Toy@v2.*identity"):
        load_dataset([TOY, NAMED], "all", needs=["identity"])
    with pytest.raises(ValueError, match="twice"):
        load_dataset([TOY, "lab/Toy"], "all")
    with pytest.raises(ValueError, match="not protocols"):
        load_dataset([TOY, "lab/Toy/age@v1"], "all")


def test_labels_with_other_names_are_not_joined(named: Path, tmp_path: Path) -> None:
    card: dict[str, Any] = yaml.safe_load((named / "card.yaml").read_text(encoding="utf-8"))
    names = list(card["layers"]["gender"]["values"].values())
    card["layers"]["gender"]["values"] = {"m": names[0], "f": "Woman"}  # the type is the same
    write(named / "card.yaml", card)
    service.data_scan([tmp_path / "named"])
    with pytest.raises(ValueError, match=r"'gender' has other names.*Woman.*mix="):
        load_dataset([TOY, NAMED], "all", needs=["gender"])
    assert len(load_dataset([TOY, NAMED], "all", needs=["age"])) == 46  # not asked for
    mixed = load_dataset([TOY, NAMED], "all", needs=["gender"], mix=["gender"])
    assert "Woman" in mixed["gender"][:]
    card["layers"]["gender"]["values"] = {"f": names[1], "m": names[0]}  # another order of the keys
    write(named / "card.yaml", card)
    assert len(load_dataset([TOY, NAMED], "all", needs=["gender"])) == 46


def test_another_label_with_the_same_name(named: Path, tmp_path: Path) -> None:
    card: dict[str, Any] = yaml.safe_load((named / "card.yaml").read_text(encoding="utf-8"))
    card["layers"]["age"]["type"] = "age.apparent"
    write(named / "card.yaml", card)
    service.data_scan([tmp_path / "named"])
    with pytest.raises(ValueError, match=r"not the same label.*age\.apparent.*mix="):
        load_dataset([TOY, NAMED], "all", needs=["age"])
    assert len(load_dataset([TOY, NAMED], "all", needs=["age"], mix=["age"])) == 46

    group = {"from": "age", "bins": {"young": [0, 30], "old": [31, 116]}}  # made by both
    for folder, name, kind in ((named, NAMED, "age.of_a"), (named.parent / "Toy", TOY, "age.of_b")):
        fields = {"group": group | {"type": kind}}
        write(
            folder / "protocols.yaml",
            {"protocols": "protocols/1", "dataset": name, "fields": fields},
        )
    with pytest.raises(ValueError, match=r"'group' is not the same label.*age\.of_b.*age\.of_a"):
        load_dataset([TOY, NAMED], "all", needs=["group"])


def test_random_parts(named: Path) -> None:
    shares = {"train": 0.5, "test": 0.5}
    both = load_dataset([TOY, NAMED], "all", needs=["age"], parts=shares, seed=1)
    assert [*both] == ["train", "test"] and sum(map(len, both.values())) == 46
    alone = load_dataset(NAMED, "all", parts=shares, seed=1)
    people = [set(alone[part]["identity"]) for part in shares]
    assert people[0] and people[1] and not people[0] & people[1]  # a person is in one part
    for part, table in both.items():  # the other dataset changes nothing
        ids = [i for i, n in zip(table["sample_id"], table["dataset"], strict=True) if n == NAMED]
        assert ids == alone[part]["sample_id"][:]
        # the same samples as the text of the split, which a recipe and the leak check read
        text = f"all?parts=train:0.5,test:0.5&seed=1&part={part}"
        assert load_dataset(NAMED, text)["sample_id"][:] == ids
    other = load_dataset(NAMED, "all", parts=shares, seed=2)
    assert other["test"]["sample_id"][:] != alone["test"]["sample_id"][:]
    with pytest.raises(ValueError, match="share"):
        load_dataset(NAMED, "all", parts={})


FIRST, AGAIN = "images/3_Per_0é_23_f.png", "images/20_Per_5é_40_m.png"


def test_an_identical_file_is_in_one_part(named: Path) -> None:
    shares = {"train": 0.5, "test": 0.5}
    seen = set()
    for seed in range(12):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parts = load_dataset(NAMED, "all", parts=shares, seed=seed)
        where = {part: {FIRST, AGAIN} & {*parts[part]["sample_id"]} for part in shares}
        said = [w for w in caught if issubclass(w.category, IdenticalFilesWarning)]
        if said:  # the two persons are in different parts: only the sample in train is kept
            assert "1 samples are left out of 'test'" in str(said[0].message)
            assert len(where["train"]) == 1 and not where["test"]
        else:
            assert sorted(map(len, where.values())) == [0, 2]
        seen.add(bool(said))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IdenticalFilesWarning)
            for part, table in parts.items():  # the split of a recipe has the same samples
                text = f"all?parts=train:0.5,test:0.5&seed={seed}&part={part}"
                assert load_dataset(NAMED, text)["sample_id"][:] == table["sample_id"][:]
    assert seen == {True, False}


def test_a_file_of_two_datasets(named: Path, tmp_path: Path) -> None:
    folder = named.parent / "Named2"  # the same files as another dataset
    shutil.copytree(named, folder)
    for file in ("card.yaml", "files.yaml"):
        text = (folder / file).read_text(encoding="utf-8").replace("lab/Named", "lab/Named2")
        write(folder / file, text)
    card = yaml.safe_load((folder / "card.yaml").read_text(encoding="utf-8"))
    card["sha256"]["files.yaml"] = sha((folder / "files.yaml").read_bytes())
    write(folder / "card.yaml", card)
    service.data_scan([tmp_path / "named"])
    names = [NAMED, "lab/Named2@v1"]
    with pytest.warns(IdenticalFilesWarning, match="40 samples have a file"):
        assert len(load_dataset(names, "all")) == 80
    found = service.data_audit(NAMED, [names[1]])["findings"]
    other = next(f for f in found if f["check"] == "identical_in_other_dataset")
    assert (other["samples"], other["of"], other["level"]) == (40, 40, "problem")


def test_a_part_without_a_sample(named: Path) -> None:
    with pytest.raises(ValueError, match=r"no sample is in \['test'\]"):
        load_dataset(TOY, "all", parts={"train": 0.999, "test": 0.001})


def test_audit(named: Path) -> None:
    report = service.data_audit(NAMED)
    assert (report["splits"], report["group"], report["absent"]) == ({"all": 40}, "subject", {})
    found = {(f["check"], f["text"].split()[-1]): f for f in report["findings"]}
    person = found["identical_other_group", "(subject)"]
    assert (person["samples"], person["level"]) == (2, "problem")
    assert person["examples"] == sorted([FIRST, AGAIN])
    labels = found["identical_other_label", "identity"]["text"]
    assert labels.endswith("more than one age, gender, identity")
    out = CliRunner().invoke(app, ["data", "audit", NAMED])
    assert out.exit_code == 0 and "problem all: 2 of 40 (5.0%)" in out.output

    calm = service.data_audit(TOY)
    assert [f["check"] for f in calm["findings"]] == []
    card = yaml.safe_load((named / "card.yaml").read_text(encoding="utf-8"))
    rows = gzip.decompress((named / "manifests/release.tsv.gz").read_bytes()).decode().split("\n")

    def divide(size: int) -> list[dict[str, Any]]:
        split = ["split", *("train" if n < size else "test" for n in range(40))]
        text = "\n".join(f"{s}\t{row}" for s, row in zip(split, rows, strict=True))
        card["splits"] = {"train": {"size": size}, "test": {"size": 40 - size}}
        card["sha256"]["manifests/release.tsv.gz"] = write(
            named / "manifests/release.tsv.gz", gzip.compress(text.encode())
        )
        write(named / "card.yaml", card)
        service.data_scan([named.parent.parent / "named"])
        findings: list[dict[str, Any]] = service.data_audit(NAMED)["findings"]
        return findings

    persons = next(f for f in divide(18) if f["check"] == "group_across_splits")  # four per person
    assert (persons["samples"], persons["of"], len(persons["examples"])) == (2, 22, 2)
    assert "of 1 units (subject)" in persons["text"]
    (across,) = divide(20)
    assert (across["check"], across["where"]) == ("identical_across_splits", "train, test")
    assert (across["samples"], across["of"], across["examples"]) == (1, 20, [AGAIN])
    assert len(load_dataset(NAMED, "test")) == 20  # an official split stays as it is
