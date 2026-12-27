"""Dataset cards: validation, round trip, catalog loading, and the cards of the STR catalog."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from tysirai.catalog.cards import CARD_FILE, CLUSTER_FILE, Cluster, DatasetCard, load_catalog
from tysirai.models.cards import CITATION_NEEDED, CardError

ROOT = Path(__file__).resolve().parents[2]
SHA = "0" * 64

TOY = {
    "name": "tysirai/Toy-STR",
    "version": "v1",
    "title": "Toy words",
    "tasks": ["str/recognition"],
    "license": {
        "name": "CC-BY-4.0",
        "url": "https://example.org/terms",
        "redistribution": "allowed",
        "commercial": "allowed",
        "checked": "2026-12-03",
    },
    "acquire": {"access": "open", "source": "https://example.org"},
    "governance": {"access": "public", "allowed_uses": ["research"]},
    "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
    "layers": {"text": {"type": "text.labels", "scheme": "word transcription"}},
    "splits": {"test": {"size": 2}},
    "variants": {
        "hf-mirror": {
            "host": "huggingface",
            "repo": "org/toy",
            "revision": "abc",
            "format": "parquet",
            "columns": {"image": "image", "text": "text"},
            "splits": {"test": ["data/test-00000-of-00001.parquet"]},
            "files": {"data/test-00000-of-00001.parquet": SHA},
        }
    },
}


def toy(**changes: object) -> dict:
    data = copy.deepcopy(TOY)
    data.update(changes)
    return data


def errors(data: dict) -> str:
    with pytest.raises(CardError) as info:
        DatasetCard.parse(data)
    return "; ".join(info.value.errors)


def test_valid_card_and_defaults() -> None:
    card = DatasetCard.parse(toy())
    assert card.card == "dataset-card/2"
    assert card.short_name == "Toy-STR"
    assert card.lineage.paper == CITATION_NEEDED
    assert card.layers["text"].level == "sample" and card.layers["text"].coverage == 1.0
    assert card.splits["test"].official is True
    assert card.governance.status == "active"


def test_round_trip(tmp_path: Path) -> None:
    card = DatasetCard.parse(toy(notes=["one fact"]))
    path = card.save(tmp_path / "Toy-STR")
    assert path.name == CARD_FILE
    assert DatasetCard.load(path.parent) == card
    assert b"\r\n" not in path.read_bytes()
    assert "notes" not in DatasetCard.parse(toy()).to_yaml()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "Toy-STR"}, "name"),
        ({"name": "tysirai/Toy-STR@v1"}, "without a version"),
        ({"version": "1"}, "version"),
        ({"tasks": []}, "tasks"),
        ({"splits": {"test": {"size": 0}}}, "splits.test.size"),
        ({"extra": 1}, "extra"),
        ({"notes": ["two\nlines"]}, "notes"),
    ],
)
def test_invalid_fields(change: dict, message: str) -> None:
    assert message in errors(toy(**change))


def test_license_terms_are_closed() -> None:
    data = toy()
    data["license"]["redistribution"] = "maybe"
    assert "license.redistribution" in errors(data)


def test_variant_checks() -> None:
    data = toy()
    data["variants"]["hf-mirror"]["files"] = {"data/test-00000-of-00001.parquet": "abc"}
    assert "not a SHA-256" in errors(data)
    data = toy()
    data["variants"]["hf-mirror"]["splits"]["test"] = ["data/other.parquet"]
    assert "not in files" in errors(data)
    data = toy()
    data["variants"]["hf-mirror"]["files"] = {"../escape.parquet": SHA}
    data["variants"]["hf-mirror"]["splits"]["test"] = ["../escape.parquet"]
    assert "files" in errors(data)


def test_variant_location_is_optional_but_complete() -> None:
    data = toy()
    for key in ("host", "repo", "revision"):
        del data["variants"]["hf-mirror"][key]
    assert DatasetCard.parse(data).variants["hf-mirror"].repo is None
    data = toy()
    del data["variants"]["hf-mirror"]["repo"]
    assert "host and repo" in errors(data)
    data = toy()
    del data["variants"]["hf-mirror"]["host"]
    del data["variants"]["hf-mirror"]["repo"]
    assert "revision needs host" in errors(data)


def test_card_without_variants() -> None:
    assert DatasetCard.parse(toy(variants={})).variants == {}


def test_variant_must_match_the_card() -> None:
    data = toy()
    data["variants"]["hf-mirror"]["splits"]["train"] = ["data/test-00000-of-00001.parquet"]
    assert "not splits of the card" in errors(data)
    data = toy()
    del data["variants"]["hf-mirror"]["columns"]["text"]
    assert "no column for ['text']" in errors(data)
    data = toy()
    data["variants"]["hf-mirror"]["columns"]["label"] = "label"
    assert "not media or layers" in errors(data)


def test_layers_and_media_do_not_share_names() -> None:
    data = toy()
    data["layers"]["image"] = {"type": "text.labels", "scheme": "x"}
    assert "also media names" in errors(data)


def test_load_catalog(tmp_path: Path) -> None:
    DatasetCard.parse(toy()).save(tmp_path / "Toy-STR")
    other = toy(name="tysirai/Other-STR")
    DatasetCard.parse(other).save(tmp_path / "Other-STR")
    assert sorted(load_catalog(tmp_path)) == ["tysirai/Other-STR", "tysirai/Toy-STR"]


def test_load_catalog_reports_every_problem(tmp_path: Path) -> None:
    DatasetCard.parse(toy()).save(tmp_path / "Wrong-Folder")
    (tmp_path / "Broken").mkdir()
    (tmp_path / "Broken" / CARD_FILE).write_text(yaml.safe_dump({"name": 1}), encoding="utf-8")
    with pytest.raises(CardError) as info:
        load_catalog(tmp_path)
    text = str(info.value)
    assert "does not match" in text and "Broken" in text


HUB_VARIANTS = {
    # our parquet copy of the official HDF5 files, every patch and label checked against them
    "tysirai/PatchCamelyon-Cls",
    # the eye clip packs exist only on the Hub: their lineage says they are derived from the
    # original releases, which give no clips
    "tysirai/HUST-LBEW-Blink",
    "tysirai/Epan-EyeBlink2-Blink",
    # parquet copies on the Hub pinned by revision and SHA-256 (tysirai/catalog#49)
    "tysirai/CIFAR-10",
    "tysirai/CIFAR-100",
}
IMAGE_CLASSIFICATION = {"tysirai/ImageNet-1K", "tysirai/CIFAR-10", "tysirai/CIFAR-100"}
"""Cards of the literature topic image-classification: named as the literature tables name them,
without a task suffix."""


def test_catalog() -> None:
    """The cards of the catalog (STR, age, face detection, segmentation, kinship from voice,
    medical classification and VQA, eye blinks, image classification) are valid and follow the
    rules."""
    cards = load_catalog(ROOT / "catalog" / "datasets")
    assert sum(n.endswith("-STR") for n in cards) == 13
    assert sum(n.endswith("-Age") for n in cards) >= 7
    for name, card in cards.items():
        suffixes = ("-STR", "-Age", "-Detection", "-Seg", "-Kinship", "-Cls", "-VQA", "-Blink")
        assert name.startswith("tysirai/"), name
        assert name.endswith(suffixes) or name in IMAGE_CLASSIFICATION, name
        if name in IMAGE_CLASSIFICATION:
            assert card.tasks == ["image-classification"], name
        elif name.endswith("-STR"):
            assert card.tasks == ["str/recognition"], name
        elif name.endswith("-Detection"):
            assert card.tasks == ["face/detection"], name
            assert "faces" in card.governance.personal_data, name
        elif name.endswith("-Seg"):
            assert card.tasks == ["medical/segmentation/2d"], name
            assert "health" in card.governance.personal_data, name
        elif name.endswith("-Kinship"):
            assert card.tasks == ["audio/kinship/verification"], name
            assert "voice" in card.governance.personal_data, name
        elif name.endswith(("-Cls", "-VQA")):
            if name.endswith("-Cls"):
                assert all(t.startswith("medical/classification/") for t in card.tasks), name
            else:
                assert card.tasks == ["medical/vqa"], name
            assert "health" in card.governance.personal_data, name
        elif name.endswith("-Blink"):
            assert card.tasks == ["video/blink/classification"], name
            assert "faces" in card.governance.personal_data, name
        else:
            assert all(t.startswith("face/age/") for t in card.tasks), name
            assert "faces" in card.governance.personal_data, name
        # cards name only official sources, but for the Hub copies of HUB_VARIANTS
        for variant in card.variants.values() if name not in HUB_VARIANTS else ():
            assert variant.host is None and variant.repo is None, name
        if card.license.name != "unknown":
            assert card.license.url, f"{name}: the terms must have a source"
        if card.license.redistribution != "allowed":
            assert "no_redistribution" in card.governance.allowed_uses, name
        if card.license.commercial == "forbidden":
            assert "no_commercial" in card.governance.allowed_uses, name


def test_independent_problems_are_reported_apart() -> None:
    data = toy(name="Toy-STR", version="1")
    data["layers"]["image"] = {"type": "text.labels", "scheme": "x"}
    with pytest.raises(CardError) as info:
        DatasetCard.parse(data)
    found = info.value.errors
    assert [e.split(":", 1)[0] for e in found] == ["name", "version", "layers"]
    data = toy()
    data["variants"]["hf-mirror"]["files"] = {"data/test-00000-of-00001.parquet": "abc"}
    del data["variants"]["hf-mirror"]["repo"]
    with pytest.raises(CardError) as info:
        DatasetCard.parse(data)
    found = info.value.errors
    assert "variants.hf-mirror.host: host and repo are given together" in found
    assert any(e.startswith("variants.hf-mirror.files: not a SHA-256") for e in found)


def test_catalog_keeps_one_entry_per_problem(tmp_path: Path) -> None:
    bad = toy(tasks=[], splits={"test": {"size": 0}})
    (tmp_path / "Toy-STR").mkdir()
    (tmp_path / "Toy-STR" / CARD_FILE).write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(CardError) as info:
        load_catalog(tmp_path)
    assert len(info.value.errors) == 2
    assert all(str(tmp_path / "Toy-STR" / CARD_FILE) in e for e in info.value.errors)


def test_documentation_example_loads() -> None:
    text = (ROOT / "docs" / "reference" / "dataset-cards.md").read_text(encoding="utf-8")
    example = text.split("## 2. Example", 1)[1].split("```yaml\n", 1)[1].split("```", 1)[0]
    card = DatasetCard.parse(yaml.safe_load(example))
    assert card.name == "tysirai/Toy-STR"


def test_one_field_per_column() -> None:
    data = toy()
    data["layers"]["transcription"] = {"type": "text.labels", "scheme": "x"}
    data["variants"]["hf-mirror"]["columns"]["transcription"] = "text"
    assert "mapped to more than one field" in errors(data)


def manifest_card(tmp_path: Path, text: str, sha: str | None = None) -> Path:
    import hashlib

    folder = tmp_path / "Toy-STR"
    (folder / "manifests").mkdir(parents=True)
    (folder / "manifests" / "images.tsv").write_text(text, encoding="utf-8", newline="\n")
    variant = {
        "format": "image-folder",
        "columns": {"image": "image", "text": "text"},
        "manifest": {
            "path": "manifests/images.tsv",
            "sha256": sha or hashlib.sha256(text.encode()).hexdigest(),
        },
    }
    data = toy(card="dataset-card/1", variants={"local": variant})
    (folder / CARD_FILE).write_text(yaml.safe_dump(data), encoding="utf-8")
    return folder


def test_a_manifest_gives_the_files_and_splits(tmp_path: Path) -> None:
    text = f"split\tpath\tsha256\ntest\ta/2.jpg\t{SHA}\ntest\ta/1.jpg\t{SHA}\n\tlabels.csv\t{SHA}\n"
    folder = manifest_card(tmp_path, text)
    card = DatasetCard.load(folder)
    variant = card.variants["local"]
    assert variant.splits == {"test": ["a/2.jpg", "a/1.jpg"]}  # in the order of the manifest
    assert set(variant.files) == {"a/2.jpg", "a/1.jpg", "labels.csv"}
    written = yaml.safe_load(card.to_yaml())["variants"]["local"]
    assert "files" not in written and "splits" not in written
    card.save(folder)
    assert DatasetCard.load(folder) == card


def test_a_manifest_is_checked(tmp_path: Path) -> None:
    good = f"split\tpath\tsha256\ntest\ta.jpg\t{SHA}\n"
    with pytest.raises(CardError, match="does not match its SHA-256"):
        DatasetCard.load(manifest_card(tmp_path / "1", good, sha=SHA))
    with pytest.raises(CardError, match="first line"):
        DatasetCard.load(manifest_card(tmp_path / "2", "path\tsha256\n"))
    with pytest.raises(CardError, match="listed twice"):
        DatasetCard.load(manifest_card(tmp_path / "3", good + f"test\ta.jpg\t{SHA}\n"))
    folder = manifest_card(tmp_path / "4", good)
    data = yaml.safe_load((folder / CARD_FILE).read_text(encoding="utf-8"))
    with pytest.raises(CardError, match="folder of the card"):
        DatasetCard.parse(data)


def test_a_cluster_file_groups_samples_without_changing_the_card(tmp_path: Path) -> None:
    folder = DatasetCard.parse(TOY).save(tmp_path / "Toy-STR").parent
    plain = DatasetCard.load(folder)
    assert plain.cluster is None
    listed = folder / CLUSTER_FILE
    listed.write_text("sample_id\tslide\ntest/0\ts1\ntest/1\ts1\n", encoding="utf-8")
    card = DatasetCard.load(folder)
    assert card.cluster is not None and card.cluster.unit == "slide"
    assert [card.cluster.of(f"test/{i}") for i in (0, 1)] == ["s1", "s1"]
    with pytest.raises(ValueError, match="no slide for the sample id 'test/2'"):
        card.cluster.of("test/2")
    assert card.model_dump(mode="json") == plain.model_dump(mode="json")  # the hash of the runs
    for text, problem in {
        "": "first line",
        "sample_id\n": "first line",
        "sample_id\tslide\ntest/0\n": "line 2",
        "sample_id\tslide\ntest/0\t \n": "line 2",
        "sample_id\tslide\ntest/0\ta\ntest/0\tb\n": "listed twice",
    }.items():
        listed.write_text(text, encoding="utf-8")
        with pytest.raises(CardError, match=problem):
            load_catalog(tmp_path)
    listed.write_text("sample_id\tslide\ntest/0\ts1\n", encoding="utf-8")
    samples = {**TOY["samples"], "cluster": {"unit": "slide", "pattern": "^x"}}  # type: ignore[dict-item]
    DatasetCard.parse(toy(samples=samples)).save(folder)
    with pytest.raises(CardError, match=r"samples\.cluster"):
        DatasetCard.load(folder)


def test_a_cluster_gives_the_id_from_the_sample_id() -> None:
    patient = Cluster(unit="patient", pattern=r"([0-9]+)_[0-9]+\.png$")
    assert patient.of("images/00000003_001.png") == "00000003"
    assert Cluster(unit="image", pattern=r"^[^#]+").of("a.png#2") == "a.png"
    with pytest.raises(ValueError, match="no patient in the sample id"):
        patient.of("images/x.jpg")
    with pytest.raises(ValueError, match="an empty patient"):
        Cluster(unit="patient", pattern=r"(x)?\.png$").of("a.png")
    with pytest.raises(ValueError, match=r"cluster\.pattern"):
        Cluster(unit="patient", pattern="(")
