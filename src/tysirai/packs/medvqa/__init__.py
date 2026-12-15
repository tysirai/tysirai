"""Medical visual question answering pack: a VLM answers a question about a medical image.

The graph of a model is the VLM blueprint: `vlm.QuestionPrompt@1` asks each image its own
question, `vlm.External@1` generates the answer, and `medvqa.AnswerParser@1` keeps its first
non-empty line, trimmed. The protocols (`medvqa/<dataset>@v1`) score the answers with the VQA
metrics (`tysirai.eval.metrics.vqa`), which normalize case, spaces and end punctuation.

The records reader `medvqa.slake` gives the English questions of a split of SLAKE: the split
file (`test.json`, ...) and the images it names (`imgs/<img_name>`, next to it) are the files
of the split; each row is one question with its image, answer, `answer_type` (`OPEN` or
`CLOSED`), `content_type` and `qid`.

Built on: torch, the standard library (json).
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.taxonomy import register_taxonomy
from tysirai.core.types import Port, Tensor, Text, register_tag
from tysirai.data.loaders import register_records

__all__ = ["MEDVQA_SHORT_V1", "AnswerParser", "parse_answer", "read_slake"]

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


def read_slake(root: Path, rels: list[str]) -> list[dict[str, Any]]:
    """The records reader `medvqa.slake`: the English questions of the one JSON file of the
    split, in file order, each with the path of its image."""
    found = [rel for rel in rels if rel.endswith(".json")]
    if len(found) != 1:
        raise ValueError(f"expected one JSON file in the split, found {found}")
    folder = PurePosixPath(found[0]).parent / "imgs"
    records = json.loads((root / found[0]).read_text(encoding="utf-8"))
    return [
        {
            "image": str(folder / r["img_name"]),
            "question": r["question"],
            "answer": str(r["answer"]),
            "answer_type": r["answer_type"],
            "content_type": r["content_type"],
            "qid": r["qid"],
        }
        for r in records
        if r["q_lang"] == "en"
    ]


register_records("medvqa.slake", read_slake)
