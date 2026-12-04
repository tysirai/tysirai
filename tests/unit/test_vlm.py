"""VLM nodes: chat prompt, external generation and the STR word parser."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.eval.complexity import complexity
from tysirai.eval.evaluator import model_identity
from tysirai.packs.str.nodes.vlm import WordParser, parse_word
from tysirai.vlm.generate import External
from tysirai.vlm.prompts import ChatPrompt

TINY = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
TINY_REVISION = "a2ae4f40e2b25c3b89a204dc3ed798b4ebc20318"

GRAPH: dict[str, Any] = {
    "schema": "graph/1",
    "task": "str/recognition",
    "inputs": {"images": "image"},
    "nodes": {
        "prompt": {
            "type": "vlm.ChatPrompt@1",
            "args": {"text": "Read the word in the image. Answer with the word only."},
            "inputs": {"images": "images"},
        },
        "generate": {
            "type": "vlm.External@1",
            "args": {"model": TINY, "revision": TINY_REVISION, "max_new_tokens": 4},
            "inputs": {"chat": "prompt:chat"},
        },
        "parse": {"type": "str.WordParser@1", "inputs": {"text": "generate:text"}},
    },
    "outputs": {"text:labels": "parse:labels", "text:clean": "parse:clean"},
}


@pytest.mark.parametrize(
    ("text", "word", "clean"),
    [
        ("HELLO", "HELLO", True),
        ("  hello \n", "hello", True),
        ("", "", False),
        ("   ", "", False),
        ('The word is "Coffee".', "Coffee", False),
        ("The text in the image is: STOP.", "STOP", False),
        ("**Exit**", "Exit", False),
        ("“Hotel”", "Hotel", False),
        ("OPEN\nThe image shows a sign.", "OPEN", False),
        ("hello.", "hello", False),
        ("two words", "two words", False),
    ],
)
def test_extract_mode(text: str, word: str, clean: bool) -> None:
    assert parse_word(text, "extract") == (word, clean)


def test_strip_mode_keeps_the_answer() -> None:
    assert parse_word(' "Coffee". ', "strip") == ('"Coffee".', False)
    assert parse_word("Coffee", "strip") == ("Coffee", True)


def test_word_parser_node() -> None:
    out = WordParser()(text=["CAT", "It says DOG.", ""])
    assert out["labels"] == ["CAT", "It says DOG", ""]
    assert out["clean"].tolist() == [True, False, False]
    with pytest.raises(ValueError, match="unknown mode"):
        WordParser(mode="guess")


def test_chat_prompt_builds_one_conversation_per_image() -> None:
    node = ChatPrompt("Read the word.", system="You read text.", name="str_word_v1")
    images = torch.zeros((2, 3, 32, 100), dtype=torch.uint8)
    chats = node(images=images)["chat"]
    assert len(chats) == 2
    system, user = chats[0]
    assert system == {"role": "system", "content": [{"type": "text", "text": "You read text."}]}
    assert user["role"] == "user"
    image, text = user["content"]
    assert image["type"] == "image" and image["image"].size == (100, 32)
    assert text == {"type": "text", "text": "Read the word."}
    assert len(ChatPrompt("Read.")(images=images)["chat"][0]) == 1  # no system message


def test_chat_prompt_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="empty"):
        ChatPrompt("  ")
    with pytest.raises(ValueError, match="system"):
        ChatPrompt("Read.", system="")


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ({"revision": "main"}, "commit SHA"),
        ({"engine": "vllm"}, "engine"),
        ({"dtype": "int8"}, "dtype"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"padding_side": "up"}, "padding_side"),
    ],
)
def test_external_checks_its_arguments(args: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        External(**{"model": TINY, "revision": TINY_REVISION, **args})


def test_external_model_is_not_in_the_graph_state() -> None:
    model = GraphModel(GRAPH)
    assert model.state_dict() == {}  # identified by repository and commit, not by bytes
    node = model.executor.nodes["generate"]
    assert node.kind == "external" and node._loaded is None  # lazy: nothing downloaded yet


def test_prompt_and_settings_are_part_of_the_identity() -> None:
    base = model_identity(GraphModel(GRAPH))["graph"]
    for path, value in [
        (("prompt", "text"), "Read the word."),
        (("generate", "revision"), "0" * 40),
        (("generate", "max_new_tokens"), 8),
        (("parse", "mode"), "strip"),
    ]:
        doc = copy.deepcopy(GRAPH)
        doc["nodes"][path[0]].setdefault("args", {})[path[1]] = value
        assert model_identity(GraphModel(doc))["graph"] != base, path


def test_tiny_vlm_end_to_end_on_cpu() -> None:
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(TINY, revision=TINY_REVISION)
    except Exception as exc:  # no network: the rest of the suite still runs
        pytest.skip(f"cannot download {TINY}: {type(exc).__name__}")
    model = GraphModel(GRAPH).to("cpu").eval()
    generator = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (20, 3, 32, 100), dtype=torch.uint8, generator=generator)
    with torch.inference_mode():
        first = model(images=images)
        second = model(images=images)
    assert len(first["text:labels"]) == 20 and all(isinstance(t, str) for t in first["text:labels"])
    assert first["text:labels"] == second["text:labels"]  # greedy decoding is deterministic
    assert first["text:clean"].shape == (20,)
    measured = complexity(model, {"images": images[:1]})
    assert measured["parameters"] > 0 and measured["weights_bytes"] > 0 and measured["flops"] > 0


class _Batch(dict):  # type: ignore[type-arg]
    def to(self, device: Any) -> _Batch:
        return self


class _Processor:
    def apply_chat_template(self, chats: list[Any], **kwargs: Any) -> _Batch:
        assert kwargs["return_tensors"] == "pt"
        return _Batch(input_ids=torch.full((len(chats), 3), 7))  # a 3-token prompt

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool) -> list[str]:
        return [" ".join(str(int(i)) for i in row) for row in ids]


class _Model:
    device = torch.device("cpu")

    def __init__(self, encoder_decoder: bool) -> None:
        self.config = type("Config", (), {"is_encoder_decoder": encoder_decoder})()
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.calls.append(kwargs)
        b = kwargs["input_ids"].shape[0]
        answer = torch.tensor([[1, 2]]).repeat(b, 1)
        if self.config.is_encoder_decoder:
            return answer  # the decoder tokens only
        return torch.cat([kwargs["input_ids"], answer], dim=1)


@pytest.mark.parametrize("encoder_decoder", [False, True])
def test_external_keeps_the_whole_answer(encoder_decoder: bool) -> None:
    node = External(model=TINY, revision=TINY_REVISION)
    fake = _Model(encoder_decoder)
    node._loaded = (fake, _Processor())
    assert node(chat=[[], []])["text"] == ["1 2", "1 2"]
    (call,) = fake.calls
    assert call["do_sample"] is False and call["return_dict_in_generate"] is False


def test_external_refuses_a_local_folder(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "org" / "model").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    node = External(model="org/model", revision=TINY_REVISION)
    with pytest.raises(ValueError, match="local path"):
        node.load()
