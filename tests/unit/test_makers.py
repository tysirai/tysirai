"""Makers: a variant written from its official release, on a small archive in the CIFAR format."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tysirai.catalog.cards import DatasetCard, load_catalog
from tysirai.catalog.scanner import Registry
from tysirai.cli.main import app
from tysirai.core.model import IntegrityError
from tysirai.data.cifar import HEADER
from tysirai.data.loaders import DataNotFoundError, load_dataset
from tysirai.data.makers import MakerError, make_variant, register_maker
from tysirai.eval.evaluator import canonical_hash

ARCHIVE = "toy-binary.tar.gz"
PARTS = ["data_batch_2.bin", "data_batch_1.bin", "test_batch.bin"]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def toy(tmp_path: Path) -> dict:
    """A download folder with an archive of 2 x 3 training and 2 test images, and its card."""
    rng = np.random.default_rng(0)
    records = {
        "data_batch_1.bin": rng.integers(0, 256, (3, 3073), np.uint8),
        "data_batch_2.bin": rng.integers(0, 256, (3, 3073), np.uint8),
        "test_batch.bin": rng.integers(0, 256, (2, 3073), np.uint8),
    }
    files, splits = {}, {"train": [], "test": []}
    for name in PARTS:
        rows = records[name]
        rows[:, 0] %= 10
        split = "test" if name.startswith("test") else "train"
        for row in rows:
            rel = f"{split}/{len(splits[split]):05d}-{row[0]}.ppm"
            pixels = row[1:].reshape(3, 32, 32).transpose(1, 2, 0).tobytes()
            files[rel] = hashlib.sha256(HEADER + pixels).hexdigest()
            splits[split].append(rel)
    source = tmp_path / "downloads"
    source.mkdir()
    with tarfile.open(source / ARCHIVE, "w:gz") as tar:
        for name in reversed(records):  # the official archive is not in order either
            info = tarfile.TarInfo(f"toy/{name}")
            info.size = records[name].nbytes
            tar.addfile(info, io.BytesIO(records[name].tobytes()))
    card = {
        "name": "tysirai/Toy",
        "version": "v1",
        "title": "Toy",
        "tasks": ["image-classification"],
        "license": {
            "name": "CC0-1.0",
            "redistribution": "allowed",
            "commercial": "allowed",
            "checked": "2026-12-28",
        },
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
        "layers": {"label": {"type": "cls.label", "scheme": "one of 10 classes"}},
        "splits": {"train": {"size": 6}, "test": {"size": 2}},
        "variants": {
            "release": {
                "format": "image-folder",
                "labels": "cifar.name",
                "columns": {"image": "path", "label": "label"},
                "splits": splits,
                "files": files,
                "maker": {
                    "name": "cifar.binary",
                    "settings": {"archive": ARCHIVE, "parts": PARTS},
                    "sources": {
                        ARCHIVE: hashlib.sha256((source / ARCHIVE).read_bytes()).hexdigest()
                    },
                },
            }
        },
    }
    return {"card": card, "records": records, "source": source, "tmp": tmp_path}


def _make(toy: dict, card: dict | None = None, variant: str | None = "release") -> Path:
    catalog = toy["tmp"] / "catalog"
    DatasetCard.model_validate(card or toy["card"]).save(catalog / "Toy")
    out = toy["tmp"] / "made"
    make_variant(
        "tysirai/Toy@v1",
        variant,
        toy["source"],
        out,
        registry=toy["tmp"] / "registry.sqlite",
        catalogs=[catalog],
    )
    return out


def test_a_made_variant_loads_in_the_order_of_its_card(toy: dict) -> None:
    pytest.importorskip("datasets")
    _make(toy)
    data = load_dataset(
        "tysirai/Toy@v1",
        "train",
        registry=Registry(toy["tmp"] / "registry.sqlite"),
        catalogs=[toy["tmp"] / "catalog"],
    )
    rows = np.concatenate([toy["records"][name] for name in PARTS[:2]])
    assert data["sample_id"][:] == [f"train/{i}" for i in range(6)]
    assert data["label"][:] == rows[:, 0].tolist()
    for item, row in zip(data, rows, strict=True):
        assert (np.asarray(item["image"]) == row[1:].reshape(3, 32, 32).transpose(1, 2, 0)).all()


def test_a_changed_official_file_is_refused(toy: dict) -> None:
    (toy["source"] / ARCHIVE).write_bytes(b"other")
    with pytest.raises(IntegrityError):
        _make(toy)
    assert not (toy["tmp"] / "made").exists()


def test_files_that_are_not_those_of_the_card_leave_nothing(toy: dict) -> None:
    card = copy.deepcopy(toy["card"])
    card["variants"]["release"]["files"]["test/00000-x.ppm"] = "0" * 64
    with pytest.raises(MakerError, match="1 missing, 0 changed"):
        _make(toy, card)
    assert sorted(p.name for p in toy["tmp"].iterdir()) == ["catalog", "downloads"]


def test_an_existing_folder_is_not_replaced(toy: dict) -> None:
    out = _make(toy)
    before = sorted(out.rglob("*"))
    with pytest.raises(MakerError, match="exists"):
        _make(toy)
    assert sorted(out.rglob("*")) == before


def test_a_variant_without_a_known_maker(toy: dict) -> None:
    card = copy.deepcopy(toy["card"])
    card["variants"]["release"]["maker"]["name"] = "toy.unknown"
    with pytest.raises(MakerError, match=r"no maker 'toy\.unknown'"):
        _make(toy, card)
    del card["variants"]["release"]["maker"]
    with pytest.raises(MakerError, match="has no maker"):
        _make(toy, card)
    with pytest.raises(MakerError, match="no variant 'other'"):
        _make(toy, card, "other")


def test_the_variant_can_be_left_out_when_one_has_a_maker(toy: dict) -> None:
    card = copy.deepcopy(toy["card"])
    card["variants"]["other"] = copy.deepcopy(card["variants"]["release"])
    with pytest.raises(MakerError, match=r"name one: \['other', 'release'\]"):
        _make(toy, card, None)
    del card["variants"]["other"]["maker"], card["variants"]["release"]["maker"]
    with pytest.raises(MakerError, match="has no maker; its official source"):
        _make(toy, card, None)


def test_the_command(toy: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog, out = toy["tmp"] / "core", toy["tmp"] / "made"
    DatasetCard.model_validate(toy["card"]).save(catalog / "datasets" / "Toy")
    (catalog / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", catalog.as_uri())
    monkeypatch.setenv("TYSIRAI_HOME", str(toy["tmp"] / "home"))
    with pytest.raises(DataNotFoundError, match="tysirai data make tysirai/Toy@v1"):
        load_dataset("tysirai/Toy@v1", "test")
    args = ["data", "make", "tysirai/Toy@v1", "--from", str(toy["source"]), "--out", str(out)]
    done = CliRunner().invoke(app, [*args, "--json"])
    assert done.exit_code == 0, done.output
    assert json.loads(done.stdout)["splits_ok"] == ["train", "test"]
    assert Registry().find("tysirai/Toy", "v1", "test")
    again = CliRunner().invoke(app, args)
    assert again.exit_code != 0 and "exists" in again.output


def test_a_name_is_registered_once() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_maker("cifar.binary", print)


def test_the_field_does_not_change_the_hash_of_a_card_without_it(toy: dict) -> None:
    """The hash of a card is in the id of every run."""
    card = load_catalog(ROOT / "catalog" / "datasets")["tysirai/IIIT5K-STR"]
    data = card.model_dump(mode="json")
    assert "maker" not in data["variants"]["parquet"]
    assert canonical_hash(data) == HASH_BEFORE
    made = DatasetCard.model_validate(toy["card"])
    assert DatasetCard.model_validate(made.model_dump(mode="json")) == made


HASH_BEFORE = "d146d79eb6acb995863b1e42ec9e3ed726d6c986e89b332f79313c3a73fdc9ea"
"""The hash of the card of IIIT5K-STR in the runs made before the field existed."""
