"""vlm.YesNoScore@1: one probability of yes per image and question, from the next-token logits."""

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


def test_the_cxr_questions_follow_the_findings_of_the_protocol() -> None:
    from tysirai.packs.cxr import NIH14_FINDINGS
    from tysirai.packs.cxr.vlm import yesno_questions

    questions = yesno_questions()
    assert len(questions) == len(NIH14_FINDINGS) == 14
    assert questions[0] == "Does this chest X-ray show atelectasis? Answer with yes or no."
    assert "show pleural thickening?" in questions[12]
