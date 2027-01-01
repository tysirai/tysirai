"""Datasets of other people: subsets, short names, and the draft card. No network."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

pytest.importorskip("datasets")

import datasets
from PIL import Image as PIL

import tysirai
from tysirai.catalog.tiers import CatalogError
from tysirai.data import share
from tysirai.data.dataset import Dataset
from tysirai.data.own import from_files, subset_name
from tysirai.hosts.base import HostError, NotFoundError

COMMIT = "c" * 40


class FakeHub:
    """Dataset repositories in a folder, `<user>/<name>/<subset>/<split>.parquet`."""

    def __init__(self, root: Path) -> None:
        self.root, self.asked = root, []  # type: ignore[var-annotated]

    def dataset_info(self, repo: str, revision: str | None = None) -> Any:
        from huggingface_hub.errors import RepositoryNotFoundError

        self.asked.append(repo)
        if not (self.root / repo).is_dir():
            raise RepositoryNotFoundError("no", response=SimpleNamespace(headers={}, request=None))
        return SimpleNamespace(sha=revision or COMMIT, card_data={"license": "mit"})

    def list_repo_tree(self, repo: str, **_: Any) -> Any:
        base = self.root / repo
        return [
            SimpleNamespace(path=p.relative_to(base).as_posix(), size=p.stat().st_size)
            for p in base.rglob("*.parquet")
        ]

    def hf_hub_download(self, repo: str, rel: str, *, local_dir: Path, **_: Any) -> str:
        target = Path(local_dir) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((self.root / repo / rel).read_bytes())
        return str(target)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    fake = FakeHub(tmp_path / "hub")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda **_: fake)
    for repo, subset, first in (("you/one", "only", 0), ("you/two", "a", 0), ("you/two", "b", 50)):
        for split, count in (("train", 20), ("test", 10)):
            rows = range(first, first + count)
            table = datasets.Dataset.from_dict(
                {"Id": [*range(count)], "x": [float(i) for i in rows], "y": [i % 2 for i in rows]}
            )
            path = fake.root / repo / subset / f"{split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(str(path))

    def names(repo: str, revision: str) -> list[str]:
        if repo == "you/script":
            raise RuntimeError("Dataset scripts are no longer supported, but found script.py")
        return sorted(p.name for p in (fake.root / repo).iterdir())

    def builder(repo: str, name: str, revision: str) -> Any:
        from datasets.packaged_modules.parquet.parquet import Parquet

        made = Parquet.__new__(Parquet)
        files = {
            s: [f"hf://datasets/{repo}@{revision}/{name}/{s}.parquet"] for s in ("train", "test")
        }
        made.config = SimpleNamespace(name=name, data_files=files)
        return made

    (fake.root / "you/script").mkdir()
    monkeypatch.setattr(datasets, "get_dataset_config_names", names)
    monkeypatch.setattr(datasets, "load_dataset_builder", builder)
    return fake


def test_each_subset_is_a_dataset(hub: FakeHub) -> None:
    for name in ("you/two", "hf://datasets/you/two"):
        with pytest.raises(CatalogError, match=r"subsets \['a', 'b'\]: choose one"):
            tysirai.open_dataset(name, inputs=["x"], download=True)
    with pytest.raises(CatalogError, match="'c' is not one of them"):
        tysirai.open_dataset("you/two", subset="c", inputs=["x"], download=True)
    a, b = (
        tysirai.open_dataset("you/two", subset=s, inputs=["x"], download=True) for s in ("a", "b")
    )
    assert (a.ref, b.ref) == ("you/two--a@v1", "you/two--b@v1")
    assert a.split("train", fields=["x"])[0]["x"] == 0.0
    assert b.split("train", fields=["x"])[0]["x"] == 50.0
    assert a.splits == {"train": 20, "test": 10}
    hub.asked.clear()
    again = tysirai.open_dataset("you/two--a@v1")
    assert (
        again.card.model_dump() == a.card.model_dump()
        and len(again.split("test", fields=["y"])) == 10
    )
    assert tysirai.open_dataset("you/two", subset="a").ref == a.ref and not hub.asked
    made = tysirai.open_dataset("hf://datasets/you/two", subset="a", inputs=["x"], download=True)
    assert made.ref == a.ref  # not a second version
    with pytest.raises(HostError, match="name of your own"):
        a.publish()


def test_one_subset_keeps_the_name_and_the_card_is_right(hub: FakeHub, tmp_path: Path) -> None:
    d = tysirai.open_dataset(
        "you/one", subset="only", inputs=["x"], download=True, to=tmp_path / "here"
    )
    assert d.ref == "you/one@v1" and (tmp_path / "here/only/train.parquet").is_file()
    assert d.card.license.name == "mit" and d.card.license.redistribution == "unstated"
    assert [*d.card.layers] == ["y"]  # not `Id`, which counts the rows of each split
    assert d.card.acquire.source.endswith(f"/you/one/tree/{COMMIT}")
    other = tysirai.open_dataset(f"you/one@{'d' * 40}", inputs=["x"], download=True)
    assert other.ref == "you/one@v2" and other.card.acquire.source.endswith("d" * 40)


def test_a_short_name_needs_download_and_a_free_organization(
    hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(CatalogError, match="download=True"):
        tysirai.open_dataset("you/one")
    assert not hub.asked
    with pytest.raises(NotFoundError):
        tysirai.open_dataset("you/nothing", download=True)
    (hub.root / "tysirai/Typo/only").mkdir(parents=True)
    with pytest.raises(NotFoundError, match="has no card of TysirAI"):
        tysirai.open_dataset("tysirai/Typo", download=True)  # never a draft card
    monkeypatch.setattr("tysirai.data.dataset.served", lambda org, hosts: org == "you")
    with pytest.raises(NotFoundError, match="has no card of TysirAI"):
        tysirai.open_dataset("you/one", download=True)


def test_a_repository_with_a_script_is_refused(hub: FakeHub) -> None:
    with pytest.raises(CatalogError, match="scripts are no longer supported"):
        tysirai.open_dataset("you/script", download=True)


def test_names_of_subsets() -> None:
    assert subset_name("you/two", "en.v2_x") == "you/two--en.v2_x"
    assert subset_name("you/two", "a b") != subset_name("you/two", "a-b") == "you/two--a-b"
    assert "/" not in subset_name("you/two", "../../x").partition("/")[2]


def test_an_id_that_is_the_only_label_or_repeats_stays(hub: FakeHub) -> None:
    table = datasets.Dataset.from_dict({"x": [1.0, 2.0], "id": [1, 2]})
    assert [*Dataset.from_hf(table, name="me/a", inputs=["x"]).card.layers] == ["id"]
    table = datasets.Dataset.from_dict({"x": [1.0, 2.0], "id": [1, 1], "y": [0, 1]})
    assert [*Dataset.from_hf(table, name="me/b", inputs=["x"]).card.layers] == ["id", "y"]


@pytest.mark.parametrize(
    ("about", "name"),
    [
        ({"license": ["mit", "cc0-1.0"]}, "mit, cc0-1.0"), ({"license": "unknown"}, None),
        ({"license": "other", "license_name": "own-terms"}, "own-terms"), (None, None),
    ],
)  # fmt: skip
def test_the_license_of_a_page(about: Any, name: str | None) -> None:
    api = SimpleNamespace(dataset_info=lambda repo, revision: SimpleNamespace(card_data=about))
    assert share.HuggingFaceDatasets(api).terms("you/one", COMMIT) == name


def _images(root: Path, *names: str) -> Path:
    for i, name in enumerate(names):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        PIL.new("RGB", (4, 4), (i, 0, 0)).save(root / name)
    return root


@pytest.mark.parametrize("above", ["", "data/", "my [1] set/data/"])
@pytest.mark.parametrize("splits", [(), ("train", "test")])
def test_a_class_with_the_name_of_a_split_is_a_class(
    hub: FakeHub, tmp_path: Path, splits: tuple[str, ...], above: str
) -> None:
    classes = ("bullet train", "car", "crash test")
    files = [f"{above}{s}/{c}/{i}.png" for s in splits or (".",) for c in classes for i in range(2)]
    d = from_files(_images(tmp_path / "mine", *files), "me/mine")
    assert d.splits == dict.fromkeys(splits or ("train",), 6)
    assert [*(d.card.layers["label"].values or {})] == [*classes]


def test_a_folder_beside_the_splits_is_an_error(hub: FakeHub, tmp_path: Path) -> None:
    root = _images(tmp_path / "up/mine", "train/a/0.png", "test/a/0.png", "more/a/0.png")
    with pytest.raises(ValueError, match=r"\['more', 'more/a'\] are beside"):
        from_files(root, "me/mine")
    with pytest.raises(ValueError, match=r"\['mine/more', 'mine/more/a'\] are beside"):
        from_files(tmp_path / "up", "me/mine")


PARTS = [{"split": "train", "path": "part1/**"}, {"split": "test", "path": "part2/**"}]


@pytest.mark.parametrize("file", ["README.md", ".huggingface.yaml"])
@pytest.mark.parametrize("beside", [(), ("train/x/0.png", "test/x/0.png")])
def test_the_splits_that_a_folder_declares_are_taken(
    hub: FakeHub, tmp_path: Path, file: str, beside: tuple[str, ...]
) -> None:
    files = [f"part{n}/{c}/{i}.png" for n, count in ((1, 3), (2, 2)) for c in "xy"
             for i in range(count)]  # fmt: skip
    root = _images(tmp_path / "mine", *files, *beside)
    text = yaml.safe_dump({"configs": [{"config_name": "default", "data_files": PARTS}]})
    (root / file).write_text(f"---\n{text}---\n" if file == "README.md" else text, "utf-8")
    assert from_files(root, "me/mine").splits == {"train": 6, "test": 4}


def test_a_declared_folder_is_taken(hub: FakeHub, tmp_path: Path) -> None:
    root = _images(tmp_path / "mine", "good/x/0.png", "good/y/0.png", "bad/x/0.png")
    text = "---\nconfigs:\n- config_name: default\n  data_dir: good\n---\n"
    (root / "README.md").write_text(text, encoding="utf-8")
    assert from_files(root, "me/mine").splits == {"train": 2}


@pytest.mark.parametrize(
    "text", ["# Mine\n", "---\nlicense: mit\nconfigs:\n- config_name: default\n---\n"]
)
def test_a_page_that_names_no_files_changes_nothing(
    hub: FakeHub, tmp_path: Path, text: str
) -> None:
    files = [f"{s}/{c}/0.png" for s in ("train", "test") for c in ("car", "crash test")]
    root = _images(tmp_path / "mine", *files)
    (root / "README.md").write_text(text, encoding="utf-8")
    assert from_files(root, "me/mine").splits == {"train": 2, "test": 2}


TABLES = [("train.csv", "test.csv"), ("data/train-0.csv", "data/test-0.csv")]


@pytest.mark.parametrize("names", TABLES)
def test_files_with_the_name_of_a_split(
    hub: FakeHub, tmp_path: Path, names: tuple[str, ...]
) -> None:
    for name, rows in zip(names, (3, 2), strict=True):
        (tmp_path / "mine" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "mine" / name).write_text("x,y\n" + "1.5,0\n" * rows, encoding="utf-8")
    assert from_files(tmp_path / "mine", "me/mine", inputs=["x"]).splits == {"train": 3, "test": 2}


def test_many_classes_stay_classes(hub: FakeHub) -> None:
    kind = datasets.ClassLabel(names=[f"c{i:03}" for i in range(250)])
    table = datasets.Dataset.from_dict(
        {"x": [float(i) for i in range(250)], "y": [*range(250)]},
        features=datasets.Features({"x": datasets.Value("float32"), "y": kind}),
    )
    layer = Dataset.from_hf(table, name="me/many", inputs=["x"]).card.layers["y"]
    assert layer.type == "label.class" and len(layer.values or {}) == 250
