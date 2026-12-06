"""The age prompt and the parser of VLM answers: generated text to one age in years.

`AGE_INTEGER_V1` is the fixed instruction of the age protocols for VLMs (`age_integer_v1`): it
asks for one integer. `age.IntegerParser@1` reads the first integer of each answer; an answer
without a number gives NaN, which the evaluator counts as a failure and does not score.

Built on: re, torch.
"""

from __future__ import annotations

import math
import re
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text, register_tag

__all__ = ["AGE_INTEGER_V1", "IntegerParser", "parse_integer"]

AGE_INTEGER_V1 = (
    "How old is the person in this image? Reply with only one integer, the age in years, "
    "nothing else."
)
"""The prompt `age_integer_v1`."""
CLEAN = register_tag("text.clean")
_INTEGER = re.compile(r"\d+")
_ONLY = re.compile(r"\s*\d+\s*\.?\s*")


def parse_integer(text: str) -> tuple[float, bool]:
    """The first integer of one answer (NaN when there is none), and whether the answer was
    only that integer (white space and a final full stop allowed). `3.5` gives 3: the first
    run of digits."""
    match = _INTEGER.search(text)
    value = float(match.group()) if match else math.nan
    return value, _ONLY.fullmatch(text) is not None


@register_node("age.IntegerParser@1", roles={"parser": "integer"})
class IntegerParser(Node):
    """One age per answer (`years`, NaN without a number) and whether the answer was clean."""

    inputs: ClassVar[dict[str, Port]] = {"text": Text("B", semantic="text")}
    outputs: ClassVar[dict[str, Port]] = {
        "years": Tensor("B", semantic="age.real"),
        "clean": Tensor("B", dtype="bool", semantic=CLEAN),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        parsed = [parse_integer(t) for t in inputs["text"]]
        return {
            "years": torch.tensor([v for v, _ in parsed], dtype=torch.float32),
            "clean": torch.tensor([c for _, c in parsed], dtype=torch.bool),
        }
