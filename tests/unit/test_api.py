"""Loading models by logical name: `tysirai.load`, `tysirai.fetch`, `tysirai models get`."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

import tysirai
from tysirai.api import UnpinnedVersionWarning, fetch, load
from tysirai.cli.main import app
from tysirai.core.model import GraphModel, IntegrityError, UntrustedCodeError, untrusted_types
from tysirai.hosts import NotFoundError
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.names import RefError

runner = CliRunner()


@pytest.fixture
def saved(tmp_path: Path, classifier_doc: dict) -> Path:
    torch.manual_seed(0)
    return GraphModel(classifier_doc).save_pretrained(tmp_path / "saved")


@pytest.fixture
def store(tmp_path: Path, saved: Path) -> FilesystemHost:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(saved, "tysirai/toy", "v1")
    return host


@pytest.fixture
def configured(
    tmp_path: Path, store: FilesystemHost, monkeypatch: pytest.MonkeyPatch
) -> FilesystemHost:
    """The store as the only host of the user configuration, for the command line."""
    home = tmp_path / "home"
    home.mkdir()
    root = (tmp_path / "store").as_posix()
    (home / "config.yaml").write_text(
        f"hosts:\n  - {{name: lab, kind: filesystem, root: '{root}'}}\n", encoding="utf-8"
    )
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cli-cache"))
    return store


def test_load_by_name_matches_a_local_load(
    saved: Path, store: FilesystemHost, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tysirai.eval import prefix

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))  # an empty weights cache

    hashed = []
    real = prefix.weights_hash
    monkeypatch.setattr(prefix, "weights_hash", lambda m: hashed.append(1) or real(m))
    model = load("tysirai/toy@v1", hosts=[store])
    local = GraphModel.from_pretrained(saved)
    assert not any(m.training for loaded in (model, local) for m in loaded.modules())
    x = torch.randn(4, 16)
    assert torch.equal(model(x=x)["cls:probs"], local(x=x)["cls:probs"])
    assert model.loaded_from == "tysirai/toy@v1"
    assert model.provenance is not None and model.provenance["host"] == "lab"
    assert set(model.provenance["files"]) == {"config.json", "model.safetensors", "tysirai.json"}
    assert model.provenance["weights"] == real(local)  # the published weights (#470)
    again = load("tysirai/toy@v1", hosts=[store])  # read from the cache: the same value
    assert again.provenance is not None and again.provenance["weights"] == real(local)
    assert len(hashed) == 1  # hashed once, at the first load
    partial = load("tysirai/toy@v1", hosts=[store], strict=False)
    assert partial.provenance is not None and "weights" not in partial.provenance


def test_the_training_record_of_a_version_is_read(store: FilesystemHost, saved: Path) -> None:
    assert load("tysirai/toy@v1", hosts=[store]).training_record == {}  # this host has none
    (saved / "training.json").write_text('{"data": []}', encoding="utf-8")
    store.publish(saved, "tysirai/toy", "v2")
    read = load("tysirai/toy@v2", hosts=[store]).training_record
    assert read == {"data": [], "selected_on": []}
    note = {"schema": "training-record/1", "model": "tysirai/toy", "version": "v2"}
    (saved / "training.json").write_text(json.dumps(note), encoding="utf-8")
    store.publish(saved, "tysirai/toy", "v3")
    assert load("tysirai/toy@v3", hosts=[store]).training_record == {}  # asked at the host
    (saved / "training.json").write_text("{", encoding="utf-8")
    store.publish(saved, "tysirai/toy", "v4")  # damaged: the model is loaded without it
    damaged = load("tysirai/toy@v4", hosts=[store]).training_record
    assert damaged == {"unread": "the training.json of the model is not valid"}


@pytest.mark.parametrize(
    "part",
    [
        {"data": [{}]},
        {"data": [{"dataset": "lab/Toy@v1"}]},
        {"data": [{"dataset": None, "split": "a"}]},
        {"data": [{"dataset": "lab/Toy@v1", "split": 1}]},
        {"data": [{"dataset": "lab/Toy@v1", "split": "a", "ids": ["1"]}]},
        {"data": [{"dataset": "lab/Toy@v1", "split": "a?part=none"}]},
        {"data": None},
        {"data": {}},
        {"data": ""},
        {"data": [], "selected_on": {}},
        {"data": [], "selected_on": [{}]},
        {"data": [], "arrays": {"depth": 1}},
        {"data": [], "arrays": {"depth": {"sensor": 1}}},
        {"data": [], "arrays": [1]},
    ],
)
def test_a_field_that_the_evaluator_reads_is_checked(part: dict[str, object]) -> None:
    from tysirai.hosts.exporters.huggingface import read_training

    assert read_training(json.dumps(part).encode(), None) is None  # of no known version

    found = read_training(json.dumps(part).encode(), None, own=True)
    assert found is not None and list(found) == ["unread"]
    if "arrays" not in part:
        data = {"train": part["data"], "val": part.get("selected_on", [])}
        note = {"schema": "training-record/1", "model": "a", "version": "v1"}
        recipe = {"recipe": "recipe/1", "select": {"metric": "mae"}, "data": data}
        found = read_training(json.dumps({**note, "recipe": recipe}).encode(), ("a", "v1"))
        assert found is not None and list(found) == ["unread"]


def test_the_record_beside_the_versions_is_read_from_the_given_host(
    store: FilesystemHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1181: the evaluator could not ask a host that is not in the configuration."""
    data = {"train": [{"dataset": "lab/Toy@v1", "split": "train"}]}
    note = {"schema": "training-record/1", "model": "tysirai/toy", "version": "v1"}
    note["recipe"] = {"recipe": "recipe/1", "data": data}
    read = lambda self, repo, rel: json.dumps(note).encode()  # noqa: E731
    monkeypatch.setattr(FilesystemHost, "read_note", read, raising=False)
    record = load("tysirai/toy@v1", hosts=[store]).training_record
    assert record is not None and record["init"] == "scratch"
    assert record["data"] == [{"dataset": "lab/Toy@v1", "split": "train", "ids": None}]


def test_package_level_functions() -> None:
    assert tysirai.load is load and tysirai.fetch is fetch
    with pytest.raises(AttributeError):
        _ = tysirai.missing  # type: ignore[attr-defined]


def test_unpinned_name_warns_and_records_the_version(tmp_path: Path, store: FilesystemHost) -> None:
    store.publish(tmp_path / "saved", "tysirai/toy", "v2")
    with pytest.warns(UnpinnedVersionWarning, match=r"tysirai/toy@v2"):
        model = load("tysirai/toy", hosts=[store])
    assert model.loaded_from == "tysirai/toy@v2"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, resolved = fetch("tysirai/toy@latest", hosts=[store])
    assert resolved is not None and resolved.version == "v2"


def test_hosts_are_tried_in_order(tmp_path: Path, store: FilesystemHost) -> None:
    empty = FilesystemHost("empty", str(tmp_path / "empty"), cache=tmp_path / "c2")
    folder, resolved = fetch("tysirai/toy@v1", hosts=[empty, store])
    assert resolved is not None and resolved.host == "lab"
    assert (folder / "model.safetensors").is_file()


def test_errors(store: FilesystemHost, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError, match="tysirai/toy@v9"):
        load("tysirai/toy@v9", hosts=[store])
    with pytest.raises(RefError):
        load("not a name", hosts=[store])
    with pytest.raises(RefError, match="version tags"):
        fetch("hf://tysirai/toy@main")
    with pytest.raises(FileNotFoundError):
        fetch(f"file://{tmp_path / 'nothing'}")


def test_damaged_files(store: FilesystemHost, tmp_path: Path) -> None:
    folder, _ = fetch("tysirai/toy@v1", hosts=[store])
    (folder / "config.json").write_text("{}", encoding="utf-8")
    model = load("tysirai/toy@v1", hosts=[store])  # a damaged cache is fetched again
    assert model.loaded_from == "tysirai/toy@v1"
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "store" / "tysirai" / "toy" / "v1" / "config.json").write_text(
        "{}", encoding="utf-8"
    )
    with pytest.raises(IntegrityError):  # a damaged host copy is rejected
        load("tysirai/toy@v1", hosts=[store])


def test_file_address(saved: Path) -> None:
    model = load(f"file://{saved}")
    assert model.loaded_from == f"file://{saved}"


def test_cli_models_get(configured: FilesystemHost) -> None:
    result = runner.invoke(app, ["models", "get", "tysirai/toy@v1"])
    assert result.exit_code == 0, result.output
    assert "name: tysirai/toy@v1" in result.output and "host: lab" in result.output
    result = runner.invoke(app, ["models", "get", "--json", "tysirai/toy@v1"])
    record = json.loads(result.output)
    assert record["name"] == "tysirai/toy@v1" and record["host"] == "lab"
    assert (Path(record["folder"]) / "tysirai.json").is_file()


def test_cli_models_get_unpinned_and_errors(configured: FilesystemHost) -> None:
    result = runner.invoke(app, ["models", "get", "tysirai/toy"])
    assert result.exit_code == 0
    assert "has no version" in result.output and "name: tysirai/toy@v1" in result.output
    assert runner.invoke(app, ["models", "get", "tysirai/none@v1"]).exit_code == 1
    assert runner.invoke(app, ["models", "get", "bad name"]).exit_code == 2


def test_hf_address(
    saved: Path, tmp_path: Path, hub_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_huggingface_host import FakeHub

    import tysirai.hosts.huggingface as hfmod

    hub = FakeHub()
    monkeypatch.setattr(hfmod, "HfApi", lambda token=None: hub)
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    hfmod.HuggingFaceHost("hf", "lab", cache=tmp_path / "pub", api=hub).publish(
        saved, "lab/toy", "v1"
    )
    with pytest.warns(UnpinnedVersionWarning, match=r"Write hf://lab/toy@v1 "):
        model = load("hf://lab/toy")
    assert model.loaded_from == "hf://lab/toy@v1"
    assert (tmp_path / "cache" / "addresses" / "hf" / "lab" / "toy" / "v1").is_dir()
    other = FilesystemHost("lab", str(tmp_path / "other"), cache=tmp_path / "c3")
    # not one of these hosts: the evaluator asks the Hub for its training record (#1181)
    assert load("hf://lab/toy@v1", hosts=[other]).training_record is None


@pytest.fixture
def hub_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "dl"
    path.mkdir()
    monkeypatch.setenv("FAKE_HUB_DIR", str(path))
    return path


def test_cli_models_get_checks_the_model(configured: FilesystemHost, tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{}", encoding="utf-8")
    configured.publish(broken, "tysirai/broken", "v1")  # valid host checksums, not a model
    result = runner.invoke(app, ["models", "get", "tysirai/broken@v1"])
    assert result.exit_code == 1


def test_untrusted_code_is_refused(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    path = "torch.nn.modules.activation.ReLU"  # not a plain torch.nn class: untrusted
    classifier_doc["nodes"]["act"]["type"] = path
    host.publish(GraphModel(classifier_doc).save_pretrained(tmp_path / "m"), "tysirai/m", "v1")
    import tysirai.core.registry as registry

    imported: list[str] = []
    real = registry.import_string
    monkeypatch.setattr(registry, "import_string", lambda p: imported.append(p) or real(p))
    with pytest.raises(UntrustedCodeError, match=re.escape(path)):
        load("tysirai/m@v1", hosts=[host])
    assert imported == []  # refused before anything is imported
    model = load("tysirai/m@v1", hosts=[host], trust_code=True)
    assert model.loaded_from == "tysirai/m@v1" and path in imported


def test_untrusted_types(classifier_doc: dict) -> None:
    from tysirai.core.schema import load_document

    assert untrusted_types(load_document(classifier_doc)) == []  # torch.nn and registered
    classifier_doc["nodes"]["proj"]["type"] = "torch.nn.functional.linear"
    classifier_doc["nodes"]["act"]["build"] = "factory"
    assert untrusted_types(load_document(classifier_doc)) == [
        "torch.nn.ReLU",
        "torch.nn.functional.linear",
    ]


def test_host_manifest_must_cover_the_model(saved: Path, tmp_path: Path) -> None:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_bytes((saved / "config.json").read_bytes())
    host.publish(partial, "tysirai/partial", "v1")
    with pytest.raises(IntegrityError, match="does not list"):
        load("tysirai/partial@v1", hosts=[host])


def test_cli_models_get_needs_the_model_files_in_the_manifest(
    configured: FilesystemHost, saved: Path, tmp_path: Path
) -> None:
    import shutil

    partial = tmp_path / "partial"
    partial.mkdir()
    shutil.copy(saved / "config.json", partial / "config.json")
    configured.publish(partial, "tysirai/partial", "v1")
    cached = tmp_path / "cli-cache" / "hosts" / "lab" / "tysirai" / "partial" / "v1"
    cached.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "tysirai.json"):  # a warm, complete cache
        shutil.copy(saved / name, cached / name)
    result = runner.invoke(app, ["models", "get", "tysirai/partial@v1"])
    assert result.exit_code == 1 and "does not list" in result.output


def _rebuild_store(tmp_path: Path, classifier_doc: dict) -> tuple[FilesystemHost, Path, GraphModel]:
    """A rebuild model published on a filesystem host, and its original checkpoint."""
    import yaml
    from safetensors.torch import save_file

    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.cards import make_card
    from tysirai.models.remap import MAP_NAME

    torch.manual_seed(1)
    model = GraphModel(classifier_doc)
    original = tmp_path / "original.safetensors"
    save_file(
        {f"module.{k}": v.contiguous() for k, v in model.executor.state_dict().items()}, original
    )
    folder = model.save_pretrained(tmp_path / "pub")
    (folder / "model.safetensors").unlink()
    wmap = {
        "schema": "weight-map/1",
        "rules": [{"rename": {"match": r"module\.(.*)", "to": r"\1"}}],
    }
    (folder / MAP_NAME).write_text(yaml.safe_dump(wmap), encoding="utf-8")
    source = {"url": "https://example.org/original.safetensors", "sha256": sha256_file(original)}
    licenses = {"code": "Apache-2.0", "weights": "Research only", "training_data": "unknown"}
    rebuild = {"method": "remap", "sources": [source], "map": MAP_NAME}
    make_card(folder, name="tysirai/toyrb", version="v1", licenses=licenses, rebuild=rebuild).save(
        folder
    )
    host = FilesystemHost("lab", str(tmp_path / "rbstore"), cache=tmp_path / "rbcache")
    host.publish(folder, "tysirai/toyrb", "v1")
    return host, original, model


def test_a_rebuild_model_loads_by_name_once_rebuilt(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.api import rebuild_model

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "user-cache"))
    host, original, model = _rebuild_store(tmp_path, classifier_doc)
    with pytest.raises(IntegrityError, match="tysirai models rebuild tysirai/toyrb@v1"):
        load("tysirai/toyrb@v1", hosts=[host])
    out = rebuild_model("tysirai/toyrb@v1", [original], hosts=[host])
    loaded = load("tysirai/toyrb@v1", hosts=[host])
    x = torch.randn(3, 16)
    assert torch.equal(loaded(x=x)["cls:probs"], model(x=x)["cls:probs"])
    assert loaded.loaded_from == "tysirai/toyrb@v1"
    assert loaded.provenance is not None and "model.safetensors" not in loaded.provenance["files"]
    (out / "config.json").write_text("{}", encoding="utf-8")  # a changed rebuilt file
    with pytest.raises(IntegrityError, match="not the published one"):
        load("tysirai/toyrb@v1", hosts=[host])
    with pytest.raises(ValueError, match="not a published rebuild model"):
        rebuild_model("tysirai/toy@v1", [original], hosts=[_hosted(tmp_path, classifier_doc)])


def test_a_rebuild_model_downloads_its_hugging_face_originals(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml
    from safetensors.torch import load_file, save_file

    import tysirai.hosts.pinned
    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.cards import CardError, check_card, make_card
    from tysirai.models.fidelity import check_model, make_fidelity_set

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "user-cache"))
    _, original, model = _rebuild_store(tmp_path, classifier_doc)
    folder = tmp_path / "pub"
    tensors = load_file(original)
    own = sorted(tensors)[-1]  # the part trained by the publisher: a file of the model folder
    save_file({own: tensors.pop(own)}, folder / "head.safetensors")
    save_file(tensors, original)
    url = f"https://huggingface.co/org/encoder/resolve/{'a' * 40}/model.safetensors"
    sources = [
        {"url": url, "sha256": sha256_file(original)},
        {"file": "head.safetensors", "sha256": sha256_file(folder / "head.safetensors")},
    ]
    licenses = {"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"}
    rebuild = {"method": "remap", "sources": sources, "map": "weight_map.yaml"}
    (folder / "tysirai_card.yaml").unlink()
    x = torch.randn(4, 16)
    make_fidelity_set(model, {"x": x}, folder / "fidelity")
    fidelity = {"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6, "rtol": 0.0}}}
    make_card(
        folder, name="tysirai/hub", version="v1", licenses=licenses, rebuild=rebuild,
        fidelity=fidelity,
    ).save(folder)  # fmt: skip
    calls = []

    def fetch(*pinned: str) -> Path:
        calls.append(pinned)
        return original

    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", fetch)
    host = FilesystemHost("lab", str(tmp_path / "hubstore"), cache=tmp_path / "hubcache")
    host.publish(folder, "tysirai/hub", "v1")
    assert check_model("tysirai/hub@v1", hosts=[host])[1].ok
    for _ in range(2):  # both read the weights made by the check
        loaded = load("tysirai/hub@v1", hosts=[host])
        assert torch.equal(loaded(x=x)["cls:probs"], model(x=x)["cls:probs"])
    assert calls == [("org/encoder", "a" * 40, "model.safetensors", sources[0]["sha256"])]
    card = yaml.safe_load((folder / "tysirai_card.yaml").read_text(encoding="utf-8"))
    for bad in ({"file": "gone.safetensors"}, {"file": "head.safetensors", "url": url}):
        card["rebuild"]["sources"][1] = {"sha256": "0" * 64, **bad}
        (folder / "tysirai_card.yaml").write_text(yaml.safe_dump(card), encoding="utf-8")
        with pytest.raises(CardError):
            check_card(folder)


def _hosted(tmp_path: Path, classifier_doc: dict) -> FilesystemHost:
    host = FilesystemHost("lab2", str(tmp_path / "store2"), cache=tmp_path / "cache2")
    host.publish(GraphModel(classifier_doc).save_pretrained(tmp_path / "h"), "tysirai/toy", "v1")
    return host


def test_cli_models_rebuild_and_get(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, original, _ = _rebuild_store(tmp_path, classifier_doc)
    home = tmp_path / "home"
    home.mkdir()
    root = (tmp_path / "rbstore").as_posix()
    (home / "config.yaml").write_text(
        f"hosts:\n  - {{name: lab, kind: filesystem, root: '{root}'}}\n", encoding="utf-8"
    )
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cli-cache"))
    assert runner.invoke(app, ["models", "get", "tysirai/toyrb@v1"]).exit_code == 0
    result = runner.invoke(
        app, ["models", "rebuild", "tysirai/toyrb@v1", "--original", str(original)]
    )
    assert result.exit_code == 0, result.output
    loaded = load("tysirai/toyrb@v1")
    assert loaded.loaded_from == "tysirai/toyrb@v1"
    # boards use a run only if its provenance files are the published files
    from tysirai.runs.leaderboard.build import published_model

    assert loaded.provenance is not None
    assert loaded.provenance["files"] == published_model("tysirai/toyrb@v1").files
    wrong = runner.invoke(app, ["models", "rebuild", "tysirai/toyrb@v1", "--original", __file__])
    assert wrong.exit_code == 1


def test_rebuilt_folders_of_different_hosts_differ() -> None:
    from tysirai.api import rebuilt_folder
    from tysirai.hosts.base import Resolved

    folders = {
        rebuilt_folder(Resolved("tysirai/x", "v1", h)) for h in ("hf://tysirai", "hf___tysirai")
    }
    assert len(folders) == 2


def test_hf_addresses_of_publishers_not_allowed_are_refused(
    saved: Path, tmp_path: Path, hub_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_huggingface_host import FakeHub

    import tysirai.hosts.huggingface as hfmod
    from tysirai.hosts.config import PublisherError

    hub = FakeHub()
    monkeypatch.setattr(hfmod, "HfApi", lambda token=None: hub)
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TYSIRAI_PUBLISHERS", raising=False)
    hfmod.HuggingFaceHost("hf", "lab", cache=tmp_path / "pub", api=hub).publish(
        saved, "lab/toy", "v1"
    )
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.yaml").write_text("publishers: [tysirai]\n", encoding="utf-8")
    with pytest.raises(PublisherError, match=r"hf://lab/toy@v1: the publisher 'lab' is not in "
                       r"publishers \(config\.yaml\)"):  # fmt: skip
        load("hf://lab/toy@v1")
    assert not (tmp_path / "cache" / "addresses").exists()  # refused before any download
    (tmp_path / "home" / "config.yaml").write_text("publishers: [tysirai, Lab]\n", "utf-8")
    assert load("hf://lab/toy@v1").loaded_from == "hf://lab/toy@v1"  # names ignore case
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", "tysirai")  # replaces the file
    with pytest.raises(PublisherError, match="not in TYSIRAI_PUBLISHERS"):
        load("hf://lab/toy@v1")
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", " tysirai , lab ")
    assert load("hf://lab/toy@v1").loaded_from == "hf://lab/toy@v1"
