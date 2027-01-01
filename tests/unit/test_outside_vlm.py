"""Vision-language models by name and `vlm.External@3`, with a processor and a network that count
words: no network and no download."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")
import transformers as tf
from huggingface_hub import constants
from test_outside import NEW, FakeHub

import tysirai
from tysirai import api
from tysirai.core.executor import ExecutionError
from tysirai.core.model import GraphModel
from tysirai.hosts import outside
from tysirai.hosts.base import NotFoundError
from tysirai.models.outside import OutsideModelError
from tysirai.vlm.generate import External3

CONFIG = {"model_type": "smolvlm", "text_config": {"dtype": "bfloat16"}}
IMAGES = [torch.zeros(3, 20, 30, dtype=torch.uint8), torch.zeros(3, 16, 16, dtype=torch.uint8)]


class Batch(dict[str, torch.Tensor]):
    def to(self, device: Any) -> Batch:
        return self


class Processor:
    """One token per word, padded on `side`, whatever its tokenizer says, or as it says."""

    def __init__(self, side: str | None) -> None:
        self.side, self.tokenizer = side, type("Tokenizer", (), {"padding_side": "right"})()

    def apply_chat_template(self, chats: list[Any], **kwargs: Any) -> Batch:
        words = [len(chat[-1]["content"][-1]["text"].split()) for chat in chats]
        mask = [[1] * n + [0] * (max(words) - n) for n in words]
        if (self.side or self.tokenizer.padding_side) == "left":
            mask = [row[::-1] for row in mask]
        found = torch.tensor(mask)
        return Batch(input_ids=found * 5, attention_mask=found)

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool) -> list[str]:
        return [" ".join(str(i) for i in row if i != 2) for row in ids.tolist()]


class Net(torch.nn.Module):
    """Answers with the number of words of the question, then the end token."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = type("Config", (), {})()
        self.generation_config = type("Generation", (), {"eos_token_id": 2})()
        self.device = torch.device("cpu")

    def generate(self, *, input_ids: torch.Tensor, attention_mask: Any, **kwargs: Any) -> Any:
        count = attention_mask.sum(1, keepdim=True) + 10
        return torch.cat([input_ids, count, torch.full_like(count, 2)], 1)


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The loaders of transformers, with the side of the processor and the missing weights."""
    about: dict[str, Any] = {"side": None, "missing": [], "calls": []}

    def processor(folder: str, **kwargs: Any) -> Processor:
        assert kwargs == {"local_files_only": True, "trust_remote_code": False}
        return Processor(about["side"])

    def network(folder: str, **kwargs: Any) -> tuple[Net, dict[str, Any]]:
        assert Path(folder, "model.safetensors").is_file()
        assert kwargs["local_files_only"] and kwargs["use_safetensors"]
        assert kwargs["trust_remote_code"] is False
        about["calls"].append(kwargs["dtype"])
        return Net(), {"missing_keys": about["missing"], "mismatched_keys": []}

    monkeypatch.setattr(tf.AutoProcessor, "from_pretrained", processor)
    monkeypatch.setattr(tf.AutoModelForImageTextToText, "from_pretrained", network)
    return about


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TYSIRAI_PUBLISHERS", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    fake = FakeHub()
    fake.commits[NEW] = {
        "config.json": json.dumps(CONFIG).encode(),
        "chat_template.jinja": b"{{ messages }}",
        "tokenizer.json": b"{}",
        "model.safetensors": b"weights",
    }
    host = outside.HuggingFaceRepositories(api=fake, cache=tmp_path / "cache")
    monkeypatch.setattr(outside, "HuggingFaceRepositories", lambda: host)

    def ours(ref: Any, hosts: Any = None) -> Any:
        raise NotFoundError(f"{ref} has no versions")

    monkeypatch.setattr(api, "resolve_ref", ours)
    return fake


def test_a_question_for_each_image(hub: FakeHub, library: dict[str, Any], tmp_path: Path) -> None:
    model = tysirai.load(f"lab/Model@{NEW}")
    out = model(images=IMAGES, questions=["what is it ?", "why"])
    assert out["text"] == ["14", "11"] and out["cut"].tolist() == [False, False]
    assert library["calls"] == [torch.bfloat16]  # the dtype of the repository
    args = model.document.nodes["model"].args
    assert {*args["source"]["files"]} == {*hub.commits[NEW]}  # also the template and the tokenizer
    assert model.provenance is not None and model.provenance["license"] == "apache-2.0"

    model.save_pretrained(tmp_path / "out")
    draft = (tmp_path / "out" / "tysirai_card.draft.yaml").read_text(encoding="utf-8")
    assert f"revision: {NEW}" in draft
    again = tysirai.load(f"file://{(tmp_path / 'out').as_posix()}")
    assert again(images=IMAGES, questions=["what is it ?", "why"])["text"] == out["text"]
    with pytest.raises(ValueError, match="saved without its weights"):
        model.save_pretrained(tmp_path / "full", full=True)


def test_a_vocabulary_that_is_not_json_is_part_of_the_graph(
    hub: FakeHub, library: dict[str, Any], tmp_path: Path
) -> None:
    files = hub.commits[NEW]
    del files["tokenizer.json"]
    files["tokenizer.model"] = b"pieces"
    folder = tmp_path / "local"
    folder.mkdir()
    for name, data in files.items():
        (folder / name).write_bytes(data)
    for name in (f"lab/Model@{NEW}", f"file://{folder.as_posix()}"):
        found = tysirai.load(name).document.nodes["model"].args["source"]["files"]
        assert found["tokenizer.model"] == hashlib.sha256(b"pieces").hexdigest()


def test_a_changed_template_is_refused(hub: FakeHub, library: dict[str, Any]) -> None:
    graph = tysirai.load(f"lab/Model@{NEW}").document
    graph.nodes["model"].args["source"]["files"]["chat_template.jinja"] = "0" * 64
    model = GraphModel(graph)
    with pytest.raises(ExecutionError, match=r"chat_template\.jinja is not the file of this graph"):
        model(images=IMAGES[:1], questions=["why"])


@pytest.mark.parametrize("side", ["right", "left", None])
def test_a_processor_with_its_own_side(
    hub: FakeHub, library: dict[str, Any], side: str | None
) -> None:
    library["side"] = side
    if side == "right":
        with pytest.raises(OutsideModelError, match="Processor pads a batch on the right side"):
            tysirai.load(f"lab/Model@{NEW}")
        return
    assert tysirai.load(f"lab/Model@{NEW}").executor.node("model")._loaded is not None


def test_missing_weights_are_an_error(hub: FakeHub, library: dict[str, Any]) -> None:
    library["missing"] = ["lm_head.weight"]
    with pytest.raises(OutsideModelError, match="lm_head"):
        tysirai.load(f"lab/Model@{NEW}")


def test_a_folder_has_no_graph_of_its_own(
    hub: FakeHub, library: dict[str, Any], tmp_path: Path
) -> None:
    folder = tmp_path / "vlm"
    folder.mkdir()
    for rel, data in hub.commits[NEW].items():
        (folder / rel).write_bytes(data)
    model = tysirai.load(f"file://{folder.as_posix()}")
    assert model(images=IMAGES[:1], questions=["why"])["text"] == ["11"]
    assert str(tmp_path.name) not in model.document.to_json()
    with pytest.raises(ValueError, match="by the name of its repository"):
        model.save_pretrained(tmp_path / "out")
    with pytest.raises(ExecutionError, match="comes from a local folder"):
        GraphModel(model.document)(images=IMAGES[:1], questions=["why"])


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ({"host": "other", "files": {}}, "source.host"),
        ({"host": "huggingface", "repository": "a/b", "files": {}}, "commit"),
        ({"host": "folder"}, "files"),
    ],
)
def test_the_source_is_complete(source: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        External3(source)
