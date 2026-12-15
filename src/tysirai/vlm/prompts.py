"""Chat prompts: images and a fixed instruction become chat conversations for a VLM.

`vlm.QuestionPrompt@1` asks each image its own question (visual question answering): the
user message holds the image, then the question, then the fixed instruction.

The prompt text is an argument of the node, so it is part of the graph and of the run identity:
changing one word of the prompt gives another run.

Built on: torchvision (`to_pil_image`); the chat template itself is applied by the processor of
the model, in `vlm.External`.
"""

from __future__ import annotations

from typing import Any, ClassVar

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Chat, Port, Tensor, Text

__all__ = ["ChatPrompt", "QuestionPrompt"]


@register_node("vlm.ChatPrompt@1", roles={"prompt": "chat"})
class ChatPrompt(Node):
    """One conversation per image: an optional system message, then a user message with the
    image and the instruction `text`.

    `images` are `uint8` tensors `(C, H, W)` (RGB, as the evaluator feeds them), or float
    tensors in [0, 1]: a batch tensor, or a list of images of different sizes (`ragged`).
    `name` labels the prompt in reports (for example `str_word_v1`); it does not change the
    conversation.
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"chat": Chat("B", semantic="chat")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})  # each image is handled alone

    def __init__(self, text: str, system: str | None = None, name: str | None = None) -> None:
        super().__init__()
        if not text.strip():
            raise ValueError("the prompt text is empty")
        if system is not None and not system.strip():
            raise ValueError("the system message is empty; leave it out instead")
        self.text = text
        self.system = system
        self.name = name

    def conversation(self, image: Any, text: str | None = None) -> list[dict[str, Any]]:
        """The messages of one image (a PIL image), with `text` in place of the instruction."""
        messages: list[dict[str, Any]] = []
        if self.system is not None:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.text if text is None else text},
                ],
            }
        )
        return messages

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms.functional import to_pil_image

        images = inputs["images"]
        return {"chat": [self.conversation(to_pil_image(img.detach().cpu())) for img in images]}


@register_node("vlm.QuestionPrompt@1", roles={"prompt": "chat"})
class QuestionPrompt(ChatPrompt):
    """One conversation per image and its question: an optional system message, then a user
    message with the image, the question and, when given, the instruction `text` on a new line
    (for example `Answer with one word or a short phrase.`).

    `images` as in `vlm.ChatPrompt@1`; `questions` one string per image.
    """

    inputs: ClassVar[dict[str, Port]] = {
        "images": Tensor("B", "C", "H", "W"),
        "questions": Text("B", semantic="text"),
    }

    def __init__(
        self, text: str | None = None, system: str | None = None, name: str | None = None
    ) -> None:
        Node.__init__(self)
        if text is not None and not text.strip():
            raise ValueError("the instruction is empty; leave it out instead")
        if system is not None and not system.strip():
            raise ValueError("the system message is empty; leave it out instead")
        self.instruction = text
        self.system = system
        self.name = name

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms.functional import to_pil_image

        images, questions = inputs["images"], list(inputs["questions"])
        if len(images) != len(questions):
            raise ValueError(f"{len(images)} images for {len(questions)} questions")
        if not all(q.strip() for q in questions):
            raise ValueError("a question is empty")
        tail = "" if self.instruction is None else f"\n{self.instruction}"
        return {
            "chat": [
                self.conversation(to_pil_image(img.detach().cpu()), q.strip() + tail)
                for img, q in zip(images, questions, strict=True)
            ]
        }
