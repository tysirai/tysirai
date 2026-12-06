"""Chat prompts: images and a fixed instruction become chat conversations for a VLM.

The prompt text is an argument of the node, so it is part of the graph and of the run identity:
changing one word of the prompt gives another run.

Built on: torchvision (`to_pil_image`); the chat template itself is applied by the processor of
the model, in `vlm.External`.
"""

from __future__ import annotations

from typing import Any, ClassVar

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Chat, Port, Tensor

__all__ = ["ChatPrompt"]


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

    def conversation(self, image: Any) -> list[dict[str, Any]]:
        """The messages of one image (a PIL image)."""
        messages: list[dict[str, Any]] = []
        if self.system is not None:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system}]})
        messages.append(
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": self.text}],
            }
        )
        return messages

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms.functional import to_pil_image

        images = inputs["images"]
        return {"chat": [self.conversation(to_pil_image(img.detach().cpu())) for img in images]}
