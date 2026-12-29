"""Parser of VLM answers for scene text recognition: generated text to one word.

The rules are declared by the `mode` argument, so they are part of the graph and saved with
every run: post-processing must be visible.

Built on: re.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text, register_tag

__all__ = ["CLEAN", "WordParser", "WordParser2", "parse_word"]

CLEAN = register_tag("text.clean")
"""Semantic tag of a flag per answer: the VLM answered with one word, as the prompt asked."""
MODES = frozenset({"strip", "trim", "extract"})
TRIM = "\"'.,!?"
"""Default characters that `trim` removes at both ends (as DTR's `VLMRecognizer`)."""
_QUOTED = re.compile(r"\"([^\"]+)\"|\u201c([^\u201d]+)\u201d|`([^`]+)`|\*\*([^*]+)\*\*|'([^']+)'")
_QUOTED_2 = re.compile(_QUOTED.pattern.replace("'([^']+)'", r"(?<!\w)'(.+?)'(?!\w)"))
"""Of version 2: a single quote inside a word (`ROCK'N'ROLL`) is a letter of the word."""
_EDGES = ".,;:!?\"'`*()[]{}\u201c\u201d\u2018\u2019"


def parse_word(
    text: str, mode: str = "extract", chars: str = TRIM, *, version: int = 1
) -> tuple[str, bool]:
    """The word of one answer and whether the answer was clean.

    An answer is clean when, after removing the surrounding white space, it is one non-empty
    token without quotes or punctuation at its ends, whatever the mode. The word is:

    - `strip`: the answer without the surrounding white space (the protocol's normalization
      does the rest);
    - `trim`: the answer without the surrounding white space, then without the characters of
      `chars` at both ends (DTR's post-processing of VLM answers);
    - `extract`: the first non-empty line; in it, the first quoted span (`"..."`, `“...”`,
      `` `...` ``, `**...**`, `'...'`) if there is one, else the text after the last colon;
      then without the punctuation at both ends.

    With `version` 2 (`str.WordParser@2`), `extract` keeps a clean answer as it is, a single quote
    opens and closes a span only outside a word, and a colon counts only before white space, so
    `12:30` and `ROCK'N'ROLL` stay whole. Version 1 cuts them.
    """
    raw = text.strip()
    clean = bool(raw) and raw.strip(_EDGES) == raw and not any(c.isspace() for c in raw)
    if mode == "strip" or (mode == "extract" and clean and version > 1):
        word = raw
    elif mode == "trim":
        word = raw.strip(chars)
    elif mode == "extract":
        line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
        quoted = (_QUOTED if version == 1 else _QUOTED_2).search(line)
        if quoted:
            line = next(g for g in quoted.groups() if g is not None)
        elif version == 1:
            line = line.rsplit(":", 1)[-1]
        else:
            line = re.split(r":\s", line)[-1]
        word = line.strip().strip(_EDGES).strip()
    else:
        raise ValueError(f"unknown mode {mode!r}; known: {sorted(MODES)}")
    return word, clean


@register_node("str.WordParser@1", roles={"parser": "word"})
class WordParser(Node):
    """One word per answer (`labels`) and whether the answer was clean (`clean`).

    `clean` is false when the answer was empty or had to be cut (a sentence, quotes, more
    lines): the rate of false values over a dataset is the rate of answers that did not
    follow the prompt.
    """

    version: ClassVar[int] = 1
    inputs: ClassVar[dict[str, Port]] = {"text": Text("B", semantic="text")}
    outputs: ClassVar[dict[str, Port]] = {
        "labels": Text("B", semantic="text"),
        "clean": Tensor("B", dtype="bool", semantic=CLEAN),
    }

    def __init__(self, mode: str = "extract", chars: str = TRIM) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; known: {sorted(MODES)}")
        self.mode = mode
        self.chars = chars

    def forward(self, **inputs: Any) -> dict[str, Any]:
        parsed = [
            parse_word(t, self.mode, self.chars, version=self.version) for t in inputs["text"]
        ]
        return {
            "labels": [word for word, _ in parsed],
            "clean": torch.tensor([clean for _, clean in parsed], dtype=torch.bool),
        }


@register_node("str.WordParser@2", roles={"parser": "word"})
class WordParser2(WordParser):
    """`str.WordParser@1` whose mode `extract` does not cut a word that holds a colon or single
    quotes (`parse_word`); `trim` and `strip` are the same."""

    version: ClassVar[int] = 2
