"""Yes/no scoring node: a VLM scores one question per class of a multi-label task.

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

The model is loaded as by `vlm.External@1`: a repository at a pinned commit, safetensors only,
no code of the repository run.

Built on: transformers (through `vlm.External@1`), torch, torchvision (`to_pil_image`).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.vlm.generate import External

__all__ = ["NO", "YES", "YesNoScore"]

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

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms.functional import to_pil_image

        pictures = []
        for image in inputs["images"]:
            picture = to_pil_image(image.detach().cpu())
            if self.image_size is not None:
                picture = picture.resize((self.image_size, self.image_size))
            pictures.append(picture.convert("RGB"))
        if not pictures:
            return {"probs": torch.zeros(0, len(self.questions))}
        model, processor = self.load()
        yes, no = self.answer_ids(processor.tokenizer)
        chats = [self._conversation(p, q) for p in pictures for q in self.questions]
        size = self.max_batch or len(chats)
        # only the logits of the last position are needed: the others are not computed
        last = {"logits_to_keep": 1} if _keeps_logits(model) else {}
        scores = []
        for start in range(0, len(chats), size):
            batch = self._batch(processor, chats[start : start + size]).to(model.device)
            with torch.no_grad():
                out = model(**batch, **last)
                logits = out.logits[:, -1, :].float()  # left padding: the last token
            log_p = logits.log_softmax(-1)
            scores.append(log_p[:, yes].logsumexp(-1) - log_p[:, no].logsumexp(-1))
        probs = torch.cat(scores).sigmoid().view(len(pictures), len(self.questions))
        return {"probs": probs.cpu()}


def _keeps_logits(model: Any) -> bool:
    """Whether the forward of `model` takes `logits_to_keep` (most transformers models)."""
    import inspect

    return "logits_to_keep" in inspect.signature(model.forward).parameters
