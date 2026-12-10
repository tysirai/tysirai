"""The training record that `scripts/training_cards.py` builds from a run folder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("huggingface_hub")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "training_cards.py"
_spec = importlib.util.spec_from_file_location("training_cards", SCRIPT)
assert _spec is not None and _spec.loader is not None
training_cards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(training_cards)


def _run(folder: Path, last_step: int) -> Path:
    env = {"gpu": "NVIDIA L4", "cuda": "13.2", "python": "3.11.17", "machine": "x86_64"}
    env["libraries"] = {"torch": "2.15.0"}
    (folder / "train.json").write_text(json.dumps({"steps": 4, "environment": env}))
    (folder / "recipe.json").write_text(json.dumps({"recipe": "recipe/1", "steps": 4}))
    lines = [{"step": s, "loss": 1.0 / s, "lr": 1.0} for s in range(1, last_step + 1)]
    (folder / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return folder


def test_the_record_of_a_run(tmp_path: Path) -> None:
    doc = training_cards.record(_run(tmp_path, 4), "org/m", "v1", "recipes/r.yaml", "a" * 40)
    assert (doc["model"], doc["version"], doc["code_commit"]) == ("org/m", "v1", "a" * 40)
    assert doc["environment"] == {
        "GPU": "NVIDIA L4",
        "CUDA": "13.2",
        "PyTorch": "2.15.0",
        "Python": "3.11.17",
    }  # versions only: no host name and no path
    assert doc["loss"]["final"] == 0.25
    assert doc["loss"]["mean_last_1000"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert str(tmp_path) not in json.dumps(doc)


def test_a_run_that_stopped_early_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="does not reach the 4 steps"):
        training_cards.record(_run(tmp_path, 3), "org/m", "v1", "recipes/r.yaml", "a" * 40)


def test_a_cpu_run_has_no_gpu_or_cuda(tmp_path: Path) -> None:
    run = _run(tmp_path, 4)
    train = json.loads((run / "train.json").read_text())
    train["environment"].update(gpu=None, cuda=None)
    (run / "train.json").write_text(json.dumps(train))
    doc = training_cards.record(run, "org/m", "v1", "recipes/r.yaml", "a" * 40)
    assert doc["environment"] == {"PyTorch": "2.15.0", "Python": "3.11.17"}


class _Api:
    """The Hub calls of `main`: the head and the commit, recorded."""

    def __init__(self) -> None:
        self.commits: list[str] = []

    def model_info(self, model: str) -> SimpleNamespace:
        return SimpleNamespace(sha="h" * 40)

    def create_commit(self, model: str, operations: list, **kwargs: object) -> None:
        self.commits.append(model)


def _main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: _Api, version: str, config: str
) -> None:
    """Run `main --apply` on a run whose weights match the head manifest (version v1)."""
    run = _run(tmp_path, 4)
    (run / "model").mkdir()
    (run / "model" / "model.safetensors").write_bytes(b"weights")
    (run / "model" / "config.json").write_text(config)
    sha = training_cards.sha256_file
    manifest = {
        "version": "v1",
        "files": {
            "model.safetensors": sha(run / "model" / "model.safetensors"),
            "config.json": sha(run / "model" / "config.json") if config == "graph" else "other",
        },
    }
    texts = {training_cards.HOST_MANIFEST: json.dumps(manifest), training_cards.CARD_NAME: "{}"}
    monkeypatch.setattr(training_cards, "HfApi", lambda: api)
    monkeypatch.setattr(training_cards, "at_commit", lambda commit, path: True)
    monkeypatch.setattr(training_cards, "_text", lambda repo, name, rev: texts.get(name))
    monkeypatch.setattr(training_cards, "ModelCard", SimpleNamespace(parse=lambda *a, **k: None))
    monkeypatch.setattr(training_cards, "training_section", lambda doc, card: "## Training")
    monkeypatch.setattr(training_cards, "export_readme", lambda *a: "---\nlicense: mit\n---\n")
    monkeypatch.setattr(training_cards.HubCard, "validate", lambda self: None)  # no network
    argv = ["training_cards.py", "org/m", "--version", version, "--run", str(run)]
    argv += ["--recipe-file", "recipes/r.yaml", "--commit", "a" * 40, "--apply"]
    monkeypatch.setattr(sys, "argv", argv)
    training_cards.main()


def test_a_matching_run_is_written(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    api = _Api()
    _main(monkeypatch, tmp_path, api, "v1", "graph")
    assert api.commits == ["org/m"]


@pytest.mark.parametrize(
    ("version", "config", "message"),
    [("v2", "graph", "the head is v1, not v2"), ("v1", "another graph", "config.json is not")],
)
def test_another_version_or_graph_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str, config: str, message: str
) -> None:
    api = _Api()
    with pytest.raises(SystemExit, match=message):
        _main(monkeypatch, tmp_path, api, version, config)
    assert api.commits == []  # nothing written


@pytest.mark.parametrize(
    ("answer", "public"),
    [({"type": "file"}, True), ([{"type": "file"}], False), ({"type": "dir"}, False), (404, False)],
)
def test_only_a_public_file_at_the_commit_counts(
    monkeypatch: pytest.MonkeyPatch, answer: object, public: bool
) -> None:
    import io
    from urllib.error import HTTPError

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        assert url.startswith("https://api.github.com/repos/tysirai/tysirai/contents/")
        assert url.endswith("?ref=" + "a" * 40)
        if answer == 404:
            raise HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(training_cards, "urlopen", urlopen)
    assert training_cards.at_commit("a" * 40, "src/tysirai/g.json") is public
