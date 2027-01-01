"""Scoring nodes: a VLM scores the classes of a task from its next-token probabilities.

    "score": {"type": "vlm.YesNoScore@1",
              "args": {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "<commit>",
                       "questions": ["Does this chest X-ray show atelectasis? ...", ...],
                       "dtype": "bfloat16", "image_size": 448},
              "inputs": {"images": "images"}}

Each image is asked every question of `questions` (one conversation per pair, through the chat
template of the model). The model is run once on each conversation, without generation: the
score of a class is the probability of the answer "yes" against "no" at the first answer token,
`sigmoid(log P(yes) - log P(no))`, where each side sums the probabilities of its spellings that
are one token (`Yes`, `yes`, ...). A ranking metric such as AUROC needs such a score; a
generated yes or no would give only two values.

`vlm.ChoiceScore@1` is the multiclass case: one question lists the classes as lettered options,
and the probability of a class is the softmax, over the options, of the probability of its letter
at the first answer token. The probabilities of the classes sum to 1.

    "score": {"type": "vlm.ChoiceScore@1",
              "args": {"model": "google/medgemma-4b-it", "revision": "<commit>",
                       "question": "Which tumor is it?\n{options}\nAnswer with the letter.",
                       "choices": ["meningioma", "glioma", "pituitary tumor"]},
              "inputs": {"images": "images"}}

A model that starts its answer with another word ("The image shows...") leaves almost no probability
to the counted answers, and the score still looks normal. `vlm.YesNoScore@2` and
`vlm.ChoiceScore@2` give the same `probs` and two more outputs (#953): `mass`, the probability that
all counted spellings hold together, and `first`, the most likely first token as text.

The models are loaded as by `vlm.External@1`: a repository at a pinned commit, safetensors only,
no code of the repository run.

Built on: transformers (through `vlm.External@1`), torch, torchvision (`to_pil_image`).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text, register_tag
from tysirai.vlm.generate import External

__all__ = ["NO", "YES", "ChoiceScore", "ChoiceScore2", "YesNoScore", "YesNoScore2"]

YES = ("Yes", "yes", "YES", " Yes", " yes")
NO = ("No", "no", "NO", " No", " no")
"""Spellings of the two answers; those that are one token of the model count."""


@register_node("vlm.YesNoScore@1", roles={"backbone": "vlm", "head": "multilabel"})
class YesNoScore(External):
    """One probability of "yes" per image and question, `(B, K)` for `K` questions.

    `questions` are the instructions, one per class in the order of the task. `image_size`
    resizes each image to a square of that side before the processor (None: as given), which
    bounds the image tokens of models with a dynamic resolution. `system` is an optional system
    message. `max_batch` is the most conversations run at once. `model`, `revision`, `dtype`
    and `device_map` are those of `vlm.External@1`.
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {
        "probs": Tensor("B", "K", semantic="multilabel.probs"),
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self,
        model: str,
        revision: str,
        questions: list[str],
        dtype: str = "float32",
        image_size: int | None = None,
        system: str | None = None,
        max_batch: int | None = None,
        device_map: str | None = None,
    ) -> None:
        super().__init__(model, revision, dtype=dtype, max_batch=max_batch, device_map=device_map)
        if not questions or any(not q.strip() for q in questions):
            raise ValueError("questions: one non-empty question per class")
        if image_size is not None and image_size < 1:
            raise ValueError("image_size must be positive")
        if system is not None and not system.strip():
            raise ValueError("the system message is empty; leave it out instead")
        self.questions = list(questions)
        self.image_size = image_size
        self.system = system
        self._answers: tuple[list[int], list[int]] | None = None

    def _conversation(self, image: Any, question: str) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if self.system is not None:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system}]})
        content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
        return [*messages, {"role": "user", "content": content}]

    def answer_ids(self, tokenizer: Any) -> tuple[list[int], list[int]]:
        """The token ids of the spellings of yes and of no that are one token."""
        if self._answers is None:

            def single(words: tuple[str, ...]) -> list[int]:
                ids = [tokenizer.encode(w, add_special_tokens=False) for w in words]
                return sorted({i[0] for i in ids if len(i) == 1})

            yes, no = single(YES), single(NO)
            if not yes or not no:
                raise ValueError(f"{self.model_id}: no one-token spelling of yes or of no")
            self._answers = (yes, no)
        return self._answers

    def _pictures(self, images: Any) -> list[Any]:
        """The images as RGB PIL images, resized to `image_size` if it is set."""
        from torchvision.transforms.functional import to_pil_image

        pictures = []
        for image in images:
            picture = to_pil_image(image.detach().cpu())
            if self.image_size is not None:
                picture = picture.resize((self.image_size, self.image_size))
            pictures.append(picture.convert("RGB"))
        return pictures

    def _next_log_probs(self, model: Any, processor: Any, chats: list[Any]) -> torch.Tensor:
        """The log-probabilities of the first answer token of each conversation, `(N, V)`."""
        size = self.max_batch or len(chats)
        # only the logits of the last position are needed: the others are not computed
        last = {"logits_to_keep": 1} if _keeps_logits(model) else {}
        out = []
        for start in range(0, len(chats), size):
            batch = self._batch(processor, chats[start : start + size]).to(model.device)
            with torch.no_grad():
                logits = model(**batch, **last).logits[:, -1, :].float()  # left padding
            out.append(logits.log_softmax(-1))
        return torch.cat(out)

    def _scored(
        self, tokenizer: Any, log_p: torch.Tensor | None, counted: list[int], probs: torch.Tensor
    ) -> dict[str, Any]:
        """The outputs of the node: `counted` are the tokens of all answers, and `log_p` the
        log-probabilities of the first token of each conversation (None without an image)."""
        return {"probs": probs}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        pictures = self._pictures(inputs["images"])
        if not pictures:
            return self._scored(None, None, [], torch.zeros(0, len(self.questions)))
        model, processor = self.load()
        yes, no = self.answer_ids(processor.tokenizer)
        chats = [self._conversation(p, q) for p in pictures for q in self.questions]
        log_p = self._next_log_probs(model, processor, chats)
        scores = log_p[:, yes].logsumexp(-1) - log_p[:, no].logsumexp(-1)
        probs = scores.sigmoid().view(len(pictures), len(self.questions))
        return self._scored(processor.tokenizer, log_p, [*yes, *no], probs.cpu())


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@register_node("vlm.ChoiceScore@1", roles={"backbone": "vlm", "head": "zero_shot"})
class ChoiceScore(YesNoScore):
    """One probability per class, `(B, K)` for `K` choices, summing to 1 over the classes.

    `question` holds `{options}` once; it is replaced by one line per class, `A. <choice>`,
    with the letters in the order of `choices` (the order of the task). The probability of a
    class is the softmax over the options of `log P(letter)` at the first answer token, where
    each letter sums its spellings that are one token (`A`, ` A`). The other arguments are those
    of `vlm.YesNoScore@1`.
    """

    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", "K", semantic="cls.probs")}

    def __init__(
        self,
        model: str,
        revision: str,
        question: str,
        choices: list[str],
        dtype: str = "float32",
        image_size: int | None = None,
        system: str | None = None,
        max_batch: int | None = None,
        device_map: str | None = None,
    ) -> None:
        if question.count("{options}") != 1:
            raise ValueError("question: put {options} once, where the lettered options go")
        if not 2 <= len(choices) <= len(LETTERS) or any(not c.strip() for c in choices):
            raise ValueError(f"choices: 2 to {len(LETTERS)} non-empty class names")
        options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
        text = question.replace("{options}", options)
        super().__init__(model, revision, [text], dtype, image_size, system, max_batch, device_map)
        self.choices = list(choices)
        self._letters: list[list[int]] | None = None

    def letter_ids(self, tokenizer: Any) -> list[list[int]]:
        """The token ids of the spellings of each option letter that are one token."""
        if self._letters is None:
            letters = []
            for letter in LETTERS[: len(self.choices)]:
                ids = [
                    tokenizer.encode(w, add_special_tokens=False) for w in (letter, " " + letter)
                ]
                letters.append(sorted({i[0] for i in ids if len(i) == 1}))
            if not all(letters):
                raise ValueError(f"{self.model_id}: an option letter is not one token")
            if len({i for ids in letters for i in ids}) != sum(map(len, letters)):
                raise ValueError(f"{self.model_id}: two option letters share a token")
            self._letters = letters
        return self._letters

    def forward(self, **inputs: Any) -> dict[str, Any]:
        pictures = self._pictures(inputs["images"])
        if not pictures:
            return self._scored(None, None, [], torch.zeros(0, len(self.choices)))
        model, processor = self.load()
        letters = self.letter_ids(processor.tokenizer)
        chats = [self._conversation(p, self.questions[0]) for p in pictures]
        log_p = self._next_log_probs(model, processor, chats)
        scores = torch.stack([log_p[:, ids].logsumexp(-1) for ids in letters], dim=-1)
        counted = [i for ids in letters for i in ids]
        return self._scored(processor.tokenizer, log_p, counted, scores.softmax(-1).cpu())


MASS = register_tag("answer.mass")
FIRST = register_tag("answer.first")


def _first_token(
    tokenizer: Any, log_p: torch.Tensor | None, counted: list[int]
) -> tuple[torch.Tensor, list[str]]:
    """Per conversation, the probability of the `counted` tokens together and the most likely
    token as text."""
    if log_p is None:
        return torch.zeros(0), []
    mass = log_p[:, counted].exp().sum(-1).clamp(max=1).cpu()
    return mass, [tokenizer.decode([i]) for i in log_p.argmax(-1).tolist()]


@register_node("vlm.YesNoScore@2", roles={"backbone": "vlm", "head": "multilabel"})
class YesNoScore2(YesNoScore):
    """`vlm.YesNoScore@1` with two more outputs per image and question: `mass`, the probability of
    all counted spellings of yes and no together at the first answer token, and `first`, the most
    likely first token. `probs` is the same."""

    outputs: ClassVar[dict[str, Port]] = {
        **YesNoScore.outputs,
        "mass": Tensor("B", "K", semantic=MASS),
        "first": Text("B", "K", semantic=FIRST),
    }

    def _scored(
        self, tokenizer: Any, log_p: torch.Tensor | None, counted: list[int], probs: torch.Tensor
    ) -> dict[str, Any]:
        mass, first = _first_token(tokenizer, log_p, counted)
        k = len(self.questions)
        rows = [first[i : i + k] for i in range(0, len(first), k)]
        return {"probs": probs, "mass": mass.view(-1, k), "first": rows}


@register_node("vlm.ChoiceScore@2", roles={"backbone": "vlm", "head": "zero_shot"})
class ChoiceScore2(ChoiceScore):
    """`vlm.ChoiceScore@1` with two more outputs per image: `mass`, the probability of all option
    letters together at the first answer token, and `first`, the most likely first token. `probs`
    is the same."""

    outputs: ClassVar[dict[str, Port]] = {
        **ChoiceScore.outputs,
        "mass": Tensor("B", semantic=MASS),
        "first": Text("B", semantic=FIRST),
    }

    def _scored(
        self, tokenizer: Any, log_p: torch.Tensor | None, counted: list[int], probs: torch.Tensor
    ) -> dict[str, Any]:
        mass, first = _first_token(tokenizer, log_p, counted)
        return {"probs": probs, "mass": mass, "first": first}


def _keeps_logits(model: Any) -> bool:
    """Whether the forward of `model` takes `logits_to_keep` (most transformers models)."""
    import inspect

    return "logits_to_keep" in inspect.signature(model.forward).parameters
