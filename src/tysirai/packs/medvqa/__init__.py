"""Medical visual question answering pack: a VLM answers a question about a medical image.

The graph of a model is the VLM blueprint: `vlm.QuestionPrompt@1` asks each image its own
question, `vlm.External@1` generates the answer, and `medvqa.AnswerParser@1` keeps its first
non-empty line, trimmed. The protocols (`medvqa/<dataset>@v1`) score the answers with the VQA
metrics (`tysirai.eval.metrics.vqa`), which normalize case, spaces and end punctuation.

Built on: torch.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.taxonomy import register_taxonomy
from tysirai.core.types import Port, Tensor, Text, register_tag

__all__ = ["MEDVQA_SHORT_V1", "AnswerParser", "parse_answer"]

register_taxonomy(files("tysirai.packs.medvqa") / "taxonomy.yaml")

MEDVQA_SHORT_V1 = "Answer with one word or a short phrase."
"""The instruction `medvqa_short_v1`, after each question."""
CLEAN = register_tag("text.clean")


def parse_answer(text: str) -> tuple[str, bool]:
    """The first non-empty line of one answer, trimmed, and whether the answer was that line
    alone."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    answer = lines[0] if lines else ""
    return answer, len(lines) == 1


@register_node("medvqa.AnswerParser@1", roles={"parser": "answer"})
class AnswerParser(Node):
    """One answer per question (`answers`) and whether the answer was one line (`clean`)."""

    inputs: ClassVar[dict[str, Port]] = {"text": Text("B", semantic="text")}
    outputs: ClassVar[dict[str, Port]] = {
        "answers": Text("B", semantic="text"),
        "clean": Tensor("B", dtype="bool", semantic=CLEAN),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        parsed = [parse_answer(t) for t in inputs["text"]]
        return {
            "answers": [answer for answer, _ in parsed],
            "clean": torch.tensor([clean for _, clean in parsed], dtype=torch.bool),
        }
