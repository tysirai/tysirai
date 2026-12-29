"""VLM nodes: chat prompt, external generation and the STR word parser."""

from __future__ import annotations

import copy
import sys
import types
from typing import Any

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.eval.complexity import complexity
from tysirai.eval.evaluator import model_identity
from tysirai.packs.str.nodes.vlm import WordParser, WordParser2, parse_word
from tysirai.vlm.generate import External, External2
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


@pytest.mark.parametrize("word", ["OPEN", "DON'T", "12:30", "TEL:555", "ROCK'N'ROLL", "http://a.b"])
def test_version_2_keeps_a_clean_answer(word: str) -> None:
    assert parse_word(f" {word}\n", version=2) == (word, True)
    assert parse_word(f'The word is "{word}".', version=2) == (word, False)
    assert parse_word(f"It's the word: {word}", version=2) == (word, False)


def test_version_2_reads_single_quotes_and_colons_outside_a_word() -> None:
    assert parse_word("It's the word 'OPEN'", version=2) == ("OPEN", False)
    assert parse_word("It's the word 'OPEN'") == ("s the word", False)  # version 1 stays
    assert parse_word("It says 'DON'T'.", version=2) == ("DON'T", False)
    assert parse_word("**Exit**", version=2) == ("Exit", False)
    out = WordParser2()(text=["12:30", "The word is: OPEN"])
    assert out["labels"] == ["12:30", "OPEN"] and out["clean"].tolist() == [True, False]
    assert WordParser()(text=["12:30"])["labels"] == ["30"]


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
        ({"device_map": "gpu"}, "device_map"),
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
        (("generate", "device_map"), "auto"),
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
    dtype = torch.float32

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


class _PlainProcessor(_Processor):
    """A processor called without a chat template, as Florence-2 and GOT-OCR 2.0 are."""

    def __init__(self, stop_id: int = 9) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.tokenizer = type(
            "Tok",
            (),
            {
                "unk_token_id": 0,
                "pad_token_id": None,
                "convert_tokens_to_ids": staticmethod(lambda s: stop_id),
            },
        )()

    def __call__(self, *args: Any, **kwargs: Any) -> _Batch:
        self.calls.append((args, kwargs))
        images = kwargs.get("images", args[0] if args else None)
        n = len(images)
        return _Batch(input_ids=torch.full((n, 3), 7), pixel_values=torch.zeros(n, 3, 2, 2))


def _chats(n: int) -> list[Any]:
    node = ChatPrompt("<OCR>")
    return node(images=torch.zeros((n, 3, 8, 8), dtype=torch.uint8))["chat"]


def test_prompt_mode_sends_the_text_and_images_without_template() -> None:
    node = External(model=TINY, revision=TINY_REVISION, input_mode="prompt")
    processor, fake = _PlainProcessor(), _Model(encoder_decoder=True)
    node._loaded = (fake, processor)
    assert node(chat=_chats(2))["text"] == ["1 2", "1 2"]
    ((args, kwargs),) = processor.calls
    assert kwargs["text"] == ["<OCR>", "<OCR>"] and len(kwargs["images"]) == 2
    assert kwargs["padding"] is True and not args


def test_image_only_mode_and_stop_strings() -> None:
    node = External(
        model=TINY, revision=TINY_REVISION, input_mode="image_only", stop_strings="<|im_end|>"
    )
    processor, fake = _PlainProcessor(), _Model(encoder_decoder=False)
    node._loaded = (fake, processor)
    assert node(chat=_chats(2))["text"] == ["1 2", "1 2"]
    ((args, _),) = processor.calls
    assert len(args[0]) == 2  # images only: the processor builds the prompt
    (call,) = fake.calls
    # one known token: the end token only, no stop-string criteria (they are slow, #169)
    assert "stop_strings" not in call and call["tokenizer"] is processor.tokenizer
    assert call["eos_token_id"] == 9 and call["pad_token_id"] == 9  # no pad token: the stop one


def test_unknown_stop_token_keeps_the_stop_strings() -> None:
    node = External(model=TINY, revision=TINY_REVISION, input_mode="image_only", stop_strings="END")
    processor, fake = _PlainProcessor(stop_id=0), _Model(encoder_decoder=False)  # 0: unknown
    node._loaded = (fake, processor)
    node(chat=_chats(1))
    (call,) = fake.calls
    assert call["stop_strings"] == "END" and call["tokenizer"] is processor.tokenizer
    assert "eos_token_id" not in call and "pad_token_id" not in call


def test_stop_strings_of_the_repository_are_replaced() -> None:
    node = External(
        model=TINY, revision=TINY_REVISION, input_mode="image_only", stop_strings="<|im_end|>"
    )
    processor, fake = _PlainProcessor(), _Model(encoder_decoder=False)
    fake.generation_config = types.SimpleNamespace(stop_strings=["END"])  # type: ignore[attr-defined]
    node._loaded = (fake, processor)
    node(chat=_chats(1))
    (call,) = fake.calls
    assert call["stop_strings"] == "<|im_end|>" and call["eos_token_id"] == 9


def test_input_mode_and_stop_strings_are_checked() -> None:
    with pytest.raises(ValueError, match="input_mode"):
        External(model=TINY, revision=TINY_REVISION, input_mode="audio")
    with pytest.raises(ValueError, match="stop_strings"):
        External(model=TINY, revision=TINY_REVISION, stop_strings="")


def test_trim_mode_is_the_dtr_post_processing() -> None:
    assert parse_word(' "Coffee." ', "trim") == ("Coffee", False)
    assert parse_word("two words!", "trim") == ("two words", False)
    assert parse_word("(word)", "trim") == ("(word)", False)  # brackets are not trimmed
    assert parse_word("--x--", "trim", chars="-") == ("x", True)  # clean: "-" is no edge mark


def test_max_batch_splits_the_generation_in_order() -> None:
    node = External(model=TINY, revision=TINY_REVISION, max_batch=2)
    fake = _Model(encoder_decoder=True)
    node._loaded = (fake, _Processor())
    assert node(chat=[[]] * 5)["text"] == ["1 2"] * 5
    assert [c["input_ids"].shape[0] for c in fake.calls] == [2, 2, 1]
    with pytest.raises(ValueError, match="max_batch"):
        External(model=TINY, revision=TINY_REVISION, max_batch=0)


class _Loaded:
    """A model as `from_pretrained` returns it; records the calls of `to`."""

    def __init__(self, device: str) -> None:
        self.device = torch.device(device)
        self.moved: list[Any] = []

    def eval(self) -> _Loaded:
        return self

    def to(self, device: Any) -> _Loaded:
        self.moved.append(device)
        return self


@pytest.mark.parametrize("device_map", [None, "auto"])
def test_device_map_is_passed_and_a_placed_model_stays_put(
    device_map: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    # a placed model reports its first device, which is not the node's ("meta" here)
    loaded = _Loaded("meta" if device_map else "cpu")

    def model_from_pretrained(*args: Any, **kwargs: Any) -> _Loaded:
        calls.append(kwargs)
        return loaded

    fake = types.ModuleType("transformers")
    fake.AutoModelForImageTextToText = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=model_from_pretrained
    )
    fake.AutoProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *a, **k: types.SimpleNamespace(tokenizer=None)
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    node = External(model=TINY, revision=TINY_REVISION, device_map=device_map)
    node.load()
    node.load()
    (kwargs,) = calls
    assert kwargs.get("device_map") == device_map
    assert ("device_map" in kwargs) == (device_map is not None)  # the default adds nothing
    assert loaded.moved == []  # cpu: already on the node's device; auto: never moved


def test_cut_marks_an_answer_without_its_end() -> None:
    class Row(_Model):
        """Gives the rows of `answers`, after the prompt."""

        def __init__(self, answers: list[list[int]], forced: int | None = None, **kwargs: Any):
            super().__init__(**kwargs)
            self.answers, self.at = answers, 0
            self.generation_config = types.SimpleNamespace(
                eos_token_id=[8, 9], forced_eos_token_id=forced, stop_strings=None
            )

        def generate(self, **kwargs: Any) -> torch.Tensor:
            prompt = kwargs["input_ids"]
            rows = torch.tensor(self.answers[self.at : self.at + len(prompt)])
            self.at += len(prompt)
            return rows if self.config.is_encoder_decoder else torch.cat([prompt, rows], dim=1)

    def cut(fake: Row, processor: Any = None, **args: Any) -> list[bool]:
        node = External2(model=TINY, revision=TINY_REVISION, max_new_tokens=3, **args)
        node._loaded = (fake, processor or _Processor())
        chats = _chats(len(fake.answers)) if processor else [[] for _ in fake.answers]
        return node(chat=chats)["cut"].tolist()

    # cut; the end token is the last one allowed; a short answer padded in the batch
    rows = [[1, 2, 3], [1, 2, 9], [8, 0, 0]]
    assert cut(Row(rows, encoder_decoder=False)) == [True, False, False]
    assert cut(Row(rows, encoder_decoder=False), max_batch=1) == [True, False, False]
    assert External2(model=TINY, revision=TINY_REVISION)(chat=[])["cut"].shape == (0,)
    # an encoder-decoder answer starts with a given token, here the end token
    rows = [[9, 1, 2, 3], [9, 1, 9, 0]]
    assert cut(Row(rows, encoder_decoder=True)) == [True, False]
    # an end token forced at the limit says nothing
    rows = [[9, 1, 2, 9], [9, 1, 9, 0]]
    assert cut(Row(rows, forced=9, encoder_decoder=True)) == [True, False]
    # a stop string of several tokens, found in the text; one known token replaces the end tokens
    words = _PlainProcessor(stop_id=0)
    rows = [[1, 2, 3], [1, 4, 5]]
    args = {"input_mode": "image_only", "stop_strings": "4 5"}
    assert cut(Row(rows, encoder_decoder=False), words, **args) == [True, False]
    rows = [[1, 2, 9], [1, 6, 0]]
    known = _PlainProcessor(stop_id=6)
    assert cut(Row(rows, encoder_decoder=False), known, **args) == [True, False]


def test_cut_with_a_tiny_vlm() -> None:
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(TINY, revision=TINY_REVISION)
    except Exception as exc:  # no network: the rest of the suite still runs
        pytest.skip(f"cannot download {TINY}: {type(exc).__name__}")
    generator = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (4, 3, 32, 100), dtype=torch.uint8, generator=generator)
    chats = ChatPrompt("Read the word.")(images=images)["chat"]
    node = External2(model=TINY, revision=TINY_REVISION, max_new_tokens=6)
    old = External(model=TINY, revision=TINY_REVISION, max_new_tokens=6)
    with torch.inference_mode():
        first = node(chat=chats)
        assert first["cut"].tolist() == [True] * 4  # it never ends its answers
        assert first["text"] == old(chat=chats)["text"]
        model, processor = node.load()
        batch = node._batch(processor, chats)
        ids = model.generate(**batch, max_new_tokens=6, do_sample=False)[:, -6:]
        assert ids[3, 0] != ids[3, 1]  # for this seed
        model.generation_config.eos_token_id = int(ids[3, 1])
        # the last answer ends at its second token and is padded; the others go on
        assert node(chat=chats)["cut"].tolist() == [True, True, True, False]
        node.max_batch = 1
        assert node(chat=chats)["cut"].tolist() == [True, True, True, False]
        node.max_new_tokens = 2  # the end token is the last one allowed
        assert node(chat=chats[3:])["cut"].tolist() == [False]
        node.max_new_tokens = 1
        assert node(chat=chats[3:])["cut"].tolist() == [True]
