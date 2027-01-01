"""vlm.YesNoScore and vlm.ChoiceScore: class scores from the next-token logits, and what @2 adds."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.vlm.score import YesNoScore

TINY = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
TINY_REVISION = "a2ae4f40e2b25c3b89a204dc3ed798b4ebc20318"
QUESTIONS = ["Is there a cat? Answer yes or no.", "Is there a dog? Answer yes or no."]
VOCAB = {"Yes": 1, "yes": 2, "No": 3, "no": 4, " yes": 5}  # " Yes" etc. are two tokens here


class _Batch(dict):  # type: ignore[type-arg]
    def to(self, device: Any) -> _Batch:
        return self


class _Tokenizer:
    def encode(self, word: str, add_special_tokens: bool) -> list[int]:
        return [VOCAB[word]] if word in VOCAB else [8, 9]


class _Processor:
    tokenizer = _Tokenizer()

    def __init__(self) -> None:
        self.chats: list[Any] = []

    def apply_chat_template(self, chats: list[Any], **kwargs: Any) -> _Batch:
        assert kwargs["add_generation_prompt"] is True
        self.chats += chats
        start = len(self.chats) - len(chats)
        return _Batch(index=torch.arange(start, len(self.chats)))


class _Model:
    """Logits whose answer tokens make P(yes) of conversation `i` equal to `WANT[i]`."""

    device = torch.device("cpu")

    def __init__(self, want: torch.Tensor) -> None:
        self.want = want
        self.batches: list[int] = []

    def forward(self, index: torch.Tensor) -> Any:  # no logits_to_keep: the fallback
        return self(index)

    def __call__(self, index: torch.Tensor) -> Any:
        self.batches.append(len(index))
        logits = torch.full((len(index), 2, 10), -30.0)
        p = self.want[index]
        # yes spread over two spellings, no over one: the sums give p and 1 - p
        logits[:, -1, 1] = logits[:, -1, 5] = (p / 2).log()
        logits[:, -1, 3] = (1 - p).log()
        return type("Out", (), {"logits": logits})()


def test_the_score_is_the_probability_of_yes_against_no() -> None:
    want = torch.tensor([0.9, 0.2, 0.5, 0.01, 0.7, 0.3])  # 3 images x 2 questions
    node = YesNoScore(TINY, TINY_REVISION, QUESTIONS, image_size=16, max_batch=4)
    model, processor = _Model(want), _Processor()
    node._loaded = (model, processor)
    images = torch.randint(0, 256, (3, 3, 20, 30), dtype=torch.uint8)
    probs = node(images=images)["probs"]
    assert probs.shape == (3, 2)
    torch.testing.assert_close(probs.flatten(), want, atol=1e-4, rtol=0)
    assert model.batches == [4, 2]  # 6 conversations, at most 4 at once
    first = processor.chats[1][-1]["content"]  # image 0, question 1
    assert first[1]["text"] == QUESTIONS[1] and first[0]["image"].size == (16, 16)
    assert node.answer_ids(processor.tokenizer) == ([1, 2, 5], [3, 4])
    assert node(images=images[:0])["probs"].shape == (0, 2)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ({"questions": []}, "questions"),
        ({"questions": [" "]}, "questions"),
        ({"questions": QUESTIONS, "image_size": 0}, "image_size"),
        ({"questions": QUESTIONS, "system": ""}, "system"),
        ({"questions": QUESTIONS, "revision": "main"}, "revision"),
    ],
)
def test_the_arguments_are_checked(args: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        YesNoScore(**({"model": TINY, "revision": TINY_REVISION} | args))


def test_a_model_without_a_one_token_answer_is_refused() -> None:
    node = YesNoScore(TINY, TINY_REVISION, QUESTIONS)

    class Split:
        def encode(self, word: str, add_special_tokens: bool) -> list[int]:
            return [1, 2]

    with pytest.raises(ValueError, match="one-token spelling"):
        node.answer_ids(Split())


def test_tiny_vlm_scores_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(TINY, revision=TINY_REVISION)
    except Exception as exc:  # no network: the rest of the suite still runs
        pytest.skip(f"cannot download {TINY}: {type(exc).__name__}")
    graph = {
        "schema": "graph/1",
        "task": "medical/classification/multilabel",
        "inputs": {"images": "image"},
        "nodes": {
            "score": {
                "type": "vlm.YesNoScore@1",
                "args": {"model": TINY, "revision": TINY_REVISION, "questions": QUESTIONS,
                         "image_size": 56, "max_batch": 3},
                "inputs": {"images": "images"},
            }
        },
        "outputs": {"multilabel:probs": "score:probs"},
    }  # fmt: skip
    model = GraphModel(graph).eval()
    images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    with torch.inference_mode():
        first = model(images=images)["multilabel:probs"]
        alone = model(images=images[1:])["multilabel:probs"]
    assert first.shape == (2, 2) and ((first > 0) & (first < 1)).all()
    torch.testing.assert_close(first[1:], alone, atol=1e-4, rtol=1e-3)  # batching aside
    score = model.executor.node("score")
    hf, _ = score.load()
    assert "logits_to_keep" in inspect.signature(hf.forward).parameters
    monkeypatch.setattr("tysirai.vlm.score._keeps_logits", lambda m: False)
    with torch.inference_mode():
        full = model(images=images)["multilabel:probs"]  # every position's logits
    torch.testing.assert_close(first, full, atol=1e-5, rtol=1e-4)


def test_the_tiny_vlm_gives_the_same_scores_with_version_2() -> None:
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download

    from tysirai.vlm.score import YesNoScore2

    try:
        snapshot_download(TINY, revision=TINY_REVISION)
    except Exception as exc:  # no network: the rest of the suite still runs
        pytest.skip(f"cannot download {TINY}: {type(exc).__name__}")
    images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    args: Any = {"questions": QUESTIONS, "image_size": 56}
    old = YesNoScore(TINY, TINY_REVISION, **args)(images=images)
    new = YesNoScore2(TINY, TINY_REVISION, **args)(images=images)
    assert torch.equal(old["probs"], new["probs"])
    assert ((new["mass"] > 0) & (new["mass"] < 0.5)).all()  # random weights: no answer
    assert all(isinstance(t, str) for row in new["first"] for t in row)


def test_the_cxr_questions_follow_the_findings_of_the_protocol() -> None:
    from tysirai.packs.cxr import NIH14_FINDINGS
    from tysirai.packs.cxr.vlm import yesno_questions

    questions = yesno_questions()
    assert len(questions) == len(NIH14_FINDINGS) == 14
    assert questions[0] == "Does this chest X-ray show atelectasis? Answer with yes or no."
    assert "show pleural thickening?" in questions[12]


LETTER_VOCAB = {"A": 1, " A": 2, "B": 3, "C": 4, " C": 5}  # " B" is two tokens here


class _LetterTokenizer:
    def encode(self, word: str, add_special_tokens: bool) -> list[int]:
        return [LETTER_VOCAB[word]] if word in LETTER_VOCAB else [8, 9]


class _LetterModel(_Model):
    """Logits whose letter tokens give option `k` of conversation `i` the mass `WANT[i, k]`."""

    def __call__(self, index: torch.Tensor) -> Any:
        self.batches.append(len(index))
        logits = torch.full((len(index), 2, 10), -30.0)
        p = self.want[index] * 0.5  # half the mass on other tokens: the softmax renormalizes
        logits[:, -1, 1] = logits[:, -1, 2] = (p[:, 0] / 2).log()
        logits[:, -1, 3] = p[:, 1].log()
        logits[:, -1, 4] = logits[:, -1, 5] = (p[:, 2] / 2).log()
        logits[:, -1, 7] = (0.5 * torch.ones(len(index))).log()
        return type("Out", (), {"logits": logits})()


CHOICE_QUESTION = "Which animal is it?\n{options}\nAnswer with the letter."


def test_the_choice_score_is_the_softmax_over_the_option_letters() -> None:
    from tysirai.vlm.score import ChoiceScore

    want = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3]])
    node = ChoiceScore(TINY, TINY_REVISION, CHOICE_QUESTION, ["cat", "dog", "bird"], max_batch=2)
    processor = _Processor()
    processor.tokenizer = _LetterTokenizer()  # type: ignore[assignment]
    model = _LetterModel(want)
    node._loaded = (model, processor)
    images = torch.randint(0, 256, (3, 3, 20, 30), dtype=torch.uint8)
    probs = node(images=images)["probs"]
    torch.testing.assert_close(probs, want, atol=1e-4, rtol=0)
    assert model.batches == [2, 1]  # one conversation per image
    text = processor.chats[0][-1]["content"][1]["text"]
    assert text == "Which animal is it?\nA. cat\nB. dog\nC. bird\nAnswer with the letter."
    assert node.letter_ids(processor.tokenizer) == [[1, 2], [3], [4, 5]]
    assert node(images=images[:0])["probs"].shape == (0, 3)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ({"question": "No options here.", "choices": ["a", "b"]}, "options"),
        ({"question": "{options} {options}", "choices": ["a", "b"]}, "options"),
        ({"question": CHOICE_QUESTION, "choices": ["a"]}, "choices"),
        ({"question": CHOICE_QUESTION, "choices": ["a", " "]}, "choices"),
        ({"question": CHOICE_QUESTION, "choices": ["a", "b"], "system": ""}, "system"),
    ],
)
def test_the_choice_arguments_are_checked(args: dict[str, Any], match: str) -> None:
    from tysirai.vlm.score import ChoiceScore

    with pytest.raises(ValueError, match=match):
        ChoiceScore(**({"model": TINY, "revision": TINY_REVISION} | args))


def test_option_letters_must_be_distinct_single_tokens() -> None:
    from tysirai.vlm.score import ChoiceScore

    class Split:
        def encode(self, word: str, add_special_tokens: bool) -> list[int]:
            return [1, 2]

    class Same:
        def encode(self, word: str, add_special_tokens: bool) -> list[int]:
            return [7]

    with pytest.raises(ValueError, match="not one token"):
        ChoiceScore(TINY, TINY_REVISION, CHOICE_QUESTION, ["a", "b"]).letter_ids(Split())
    with pytest.raises(ValueError, match="share a token"):
        ChoiceScore(TINY, TINY_REVISION, CHOICE_QUESTION, ["a", "b"]).letter_ids(Same())


def test_tiny_vlm_scores_choices_on_cpu() -> None:
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(TINY, revision=TINY_REVISION)
    except Exception as exc:  # no network: the rest of the suite still runs
        pytest.skip(f"cannot download {TINY}: {type(exc).__name__}")
    graph = {
        "schema": "graph/1",
        "task": "medical/classification/multiclass",
        "inputs": {"images": "image"},
        "nodes": {
            "score": {
                "type": "vlm.ChoiceScore@1",
                "args": {"model": TINY, "revision": TINY_REVISION, "question": CHOICE_QUESTION,
                         "choices": ["cat", "dog", "bird"], "image_size": 56},
                "inputs": {"images": "images"},
            }
        },
        "outputs": {"cls:probs": "score:probs"},
    }  # fmt: skip
    model = GraphModel(graph).eval()
    images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    with torch.inference_mode():
        probs = model(images=images)["cls:probs"]
    assert probs.shape == (2, 3)
    torch.testing.assert_close(probs.sum(-1), torch.ones(2), atol=1e-5, rtol=0)


WORDS = ["Yes", "yes", "No", "no", "The", "<think>", "A", "B", "C"]


class _Words:
    """A tokenizer whose tokens are `WORDS`; the other spellings are two tokens."""

    def encode(self, word: str, add_special_tokens: bool) -> list[int]:
        return [WORDS.index(word)] if word in WORDS else [98, 99]

    def decode(self, ids: list[int]) -> str:
        return WORDS[ids[0]]


def _asked(node: Any, *rows: dict[str, float]) -> dict[str, Any]:
    """The outputs of `node` when the first token of conversation `i` has the probabilities
    `rows[i]` (the table of #953)."""
    p = torch.tensor([[r.get(w, 1e-12) for w in WORDS] for r in rows], dtype=torch.float64)
    log_p = (p / p.sum(-1, keepdim=True)).log().float()
    node.load = lambda: (None, type("P", (), {"tokenizer": _Words()})())
    node._next_log_probs = lambda model, processor, chats: log_p
    images = torch.zeros(len(rows) // len(node.questions), 3, 8, 8, dtype=torch.uint8)
    found: dict[str, Any] = node(images=images)
    return found


def test_yes_no_2_shows_that_the_answers_hold_almost_nothing() -> None:
    from tysirai.vlm.score import YesNoScore2

    rows = [
        {"Yes": 0.6, "No": 0.4},  # answers directly
        {"The": 0.9999, "Yes": 6e-5, "No": 4e-5},
        {"<think>": 1.0},
        {"yes": 0.5, "No": 0.2, "The": 0.3},
    ]
    found = _asked(YesNoScore2(TINY, TINY_REVISION, QUESTIONS), *rows)
    old = _asked(YesNoScore(TINY, TINY_REVISION, QUESTIONS), *rows)
    assert set(old) == {"probs"} and torch.equal(old["probs"], found["probs"])
    want = torch.tensor([[1.0, 1e-4], [0.0, 0.7]])  # 2 images x 2 questions
    torch.testing.assert_close(found["mass"], want, atol=1e-6, rtol=1e-3)
    assert found["first"] == [["Yes", "The"], ["<think>", "yes"]]


def test_choice_2_shows_that_a_letter_began_a_sentence() -> None:
    from tysirai.vlm.score import ChoiceScore, ChoiceScore2

    rows = [{"A": 0.2, "B": 0.7, "C": 0.1}, {"A": 0.05, "The": 0.94, "B": 0.007, "C": 0.003}]
    args = (TINY, TINY_REVISION, CHOICE_QUESTION, ["cat", "dog", "bird"])
    found, old = _asked(ChoiceScore2(*args), *rows), _asked(ChoiceScore(*args), *rows)
    assert set(old) == {"probs"} and torch.equal(old["probs"], found["probs"])
    torch.testing.assert_close(found["mass"], torch.tensor([1.0, 0.06]), atol=1e-6, rtol=1e-3)
    assert found["first"] == ["B", "The"]


def test_the_new_outputs_without_an_image() -> None:
    from tysirai.vlm.score import ChoiceScore2, YesNoScore2

    none = torch.zeros(0, 3, 8, 8, dtype=torch.uint8)
    found = YesNoScore2(TINY, TINY_REVISION, QUESTIONS)(images=none)
    assert (found["probs"].shape, found["mass"].shape, found["first"]) == ((0, 2), (0, 2), [])
    found = ChoiceScore2(TINY, TINY_REVISION, CHOICE_QUESTION, ["cat", "dog"])(images=none)
    assert (found["probs"].shape, found["mass"].shape, found["first"]) == ((0, 2), (0,), [])


def test_a_sample_without_a_prediction_has_no_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The prefix found nothing for the second sample, so its answer is not scored."""
    from types import SimpleNamespace

    from tysirai.eval import evaluator

    def predict(*args: Any) -> Any:
        args[-2].update({0: {"mass": 0.9}, 1: {"mass": 0.1}})
        return [[0.2, 0.8], [0.6, 0.4]], [True, False], None

    monkeypatch.setattr(evaluator, "_predict_scores", predict)
    protocol = SimpleNamespace(
        target="y", is_multiclass=True, prefix_found=True, class_numbers=lambda labels: labels
    )
    batch: Any = SimpleNamespace(
        model=None, protocol=protocol, media=[], device=None, prefix=None, cache=None,
        rows={"sample_id": ["a", "b"], "y": [1, 0]}, asked={}, match=None,
    )  # fmt: skip
    records, _ = evaluator._records_scores(batch)
    assert [r["prediction"] for r in records] == [[0.2, 0.8], None]
    assert batch.asked == {0: {"mass": 0.9}}


def test_a_mass_that_is_not_finite_is_not_noted() -> None:
    from tysirai.eval.evaluator import FIRST, MASS, _answer_mass, _note_mass

    nan = float("nan")
    one: dict[int, dict[str, Any]] = {}
    found = {MASS: torch.tensor([nan, 0.25, 0.75]), FIRST: ["?", "A", "B"]}
    _note_mass(found, [4, 5, 6], one)
    assert one == {5: {"mass": 0.25, "first": "A"}, 6: {"mass": 0.75, "first": "B"}}
    several: dict[int, dict[str, Any]] = {}
    found = {MASS: torch.tensor([[nan, 0.25], [nan, nan]]), FIRST: [["?", "No"], ["?", "?"]]}
    _note_mass(found, [0, 1], several)
    assert several[0] == {"mass": [None, 0.25], "first": [None, "No"]}
    assert _answer_mass(several.values()) == {"median": 0.25, "below_half": 1, "first": {"No": 1}}
    assert _answer_mass([several[1]]) == {"median": None, "below_half": None, "first": {}}
