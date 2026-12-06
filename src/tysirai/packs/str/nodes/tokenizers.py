"""Decoders of the DTR STR models: from per-step scores to strings.

Sources:

- `CTCTokenizer`, `AttentionTokenizer`: DTR `tokenizers/ctc.py` and `tokenizers/attn.py`
  (Apache-2.0), from the `CTCLabelConverter` and `AttnLabelConverter` of
  clovaai/deep-text-recognition-benchmark (Apache-2.0, Copyright (c) 2019-present NAVER Corp.).
- `ASTERTokenizer`: DTR `tokenizers/aster.py` (Apache-2.0), after ayumiymk/aster.pytorch
  (MIT, Copyright (c) 2019 Mingkun Yang).
- `DANTokenizer`: DTR `tokenizers/dan.py` (Apache-2.0), after
  Wang-Tianwei/Decoupled-attention-network (MIT, Copyright (c) 2019 wangtianwei).
- `SRNTokenizer`: DTR `tokenizers/srn.py` (Apache-2.0).
- `AttentionTokenizerModel`: DTR `models/custom/attention_tokenizer.py` and
  `text_converter.py` (Apache-2.0), after Canjie-Luo/MORAN_v2 (MIT, Copyright (c) 2019
  Canjie Luo).

Built on: torch, itertools.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text, register_tag

_SCORES = Tensor("B", "T", "K")
_LABELS = Text("B", semantic="text")
END = 1
"""Class index of the end token `[s]` of the attention tokenizer."""
CONFIDENCE = register_tag("text.confidence")
"""Semantic tag of a confidence score per text, in [0, 1]."""
DAN_CHARACTERS = "abcdefghijklmnopqrstuvwxyz1234567890"
"""DTR's default characters of `DANTokenizer` (DAN's `dic_36.txt`)."""
MORAN_CHARACTERS = "0123456789abcdefghijklmnopqrstuvwxyz$"
"""DTR's default characters of `AttentionTokenizerModel` (MORAN's alphabet, `$` the end)."""


@register_node("str.CTCTokenizer@1", roles={"prediction": "ctc", "decoder": "ctc"})
class CTCTokenizer(Node):
    """Greedy CTC decoding: the best class at each step, repeats merged, blanks removed.

    Class 0 is the blank and class `i` is `characters[i - 1]`. `characters` is a string or a
    list of characters. `max_length` is the label length used to encode labels for training
    (not ported yet); decoding does not use it.

    Source: DTR `CTCTokenizer` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"logits": _SCORES}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}

    def __init__(self, characters: str | Sequence[str], max_length: int) -> None:
        super().__init__()
        self.character = ["[blank]", *characters]
        self.max_length = max_length

    def forward(self, **inputs: Any) -> dict[str, Any]:
        indices = torch.argmax(inputs["logits"], dim=-1)
        texts = [
            "".join(self.character[k] for k, _ in groupby(seq) if k != 0)
            for seq in indices.tolist()
        ]
        return {"labels": texts}


@register_node("str.AttentionTokenizer@1", roles={"decoder": "attention"})
class AttentionTokenizer(Node):
    """Decoding of attention scores: the best class at each of the first `max_length + 1`
    steps, cut at the first end token `[s]`.

    Class 0 is `[GO]`, class 1 is `[s]` and class `i` is `characters[i - 2]`. As in DTR, a
    predicted `[GO]` is written as the text `[GO]`.

    Source: DTR `AttentionTokenizer` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"logits": _SCORES}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}

    def __init__(self, characters: str | Sequence[str], max_length: int = 25) -> None:
        super().__init__()
        self.character = ["[GO]", "[s]", *characters]
        self.max_length = max_length

    def forward(self, **inputs: Any) -> dict[str, Any]:
        _, indices = inputs["logits"].max(2)
        texts = []
        for row in indices[:, : self.max_length + 1].tolist():
            end = row.index(END) if END in row else len(row)  # the end class, not its text
            texts.append("".join(self.character[i] for i in row[:end]))
        return {"labels": texts}


@register_node("str.ASTERTokenizer@1", roles={"decoder": "attention"}, method="aster")
class ASTERTokenizer(Node):
    """Decoding of ASTER: the best class at each step, cut at the end class.

    Class `i` is `characters[i]`; the end class is the index of `EOS` in `characters` (or
    `len(characters) - 3` if there is none), and a class outside `characters` is written `?`.
    `max_length` is the label length used to encode labels for training (not ported yet);
    decoding does not use it.

    Source: DTR `ASTERTokenizer` (Apache-2.0), after the label conversion of
    ayumiymk/aster.pytorch (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"probabilities": _SCORES}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}

    def __init__(self, characters: str | Sequence[str], max_length: int = 25) -> None:
        super().__init__()
        self.character = list(characters)
        self.eos = (
            self.character.index("EOS") if "EOS" in self.character else len(self.character) - 3
        )
        self.max_length = max_length

    def forward(self, **inputs: Any) -> dict[str, Any]:
        texts = []
        for row in inputs["probabilities"].argmax(dim=-1).tolist():
            end = row.index(self.eos) if self.eos in row else len(row)
            texts.append(
                "".join(self.character[i] if i < len(self.character) else "?" for i in row[:end])
            )
        return {"labels": texts}


@register_node("str.DANTokenizer@1", roles={"decoder": "decoupled"}, method="dan")
class DANTokenizer(Node):
    """Decoding of DAN's packed scores (`DTDModel`): for each image, the softmax of its steps,
    the best class at each step, and a confidence, the geometric mean of the best
    probabilities.

    Class `i + 1` is `characters[i]`; class 0 (the end predicted by `DTDModel`) is skipped,
    and decoding stops at the classes `len(characters) + 1` (`EOS`) and `+ 2` (`PAD`).
    `case_sensitive` is used to encode labels for training (not ported yet); decoding does not
    use it.

    Differences from DTR: `probabilities` is one tensor `(B,)`; DTR returned a list of 0-d
    tensors with the same values.

    Source: DTR `DANTokenizer` (Apache-2.0), after the `cha_encdec` class of
    Wang-Tianwei/Decoupled-attention-network (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {
        "predictions": Tensor("B", "K"),
        "lengths": Tensor("B", dtype="float32"),
    }
    outputs: ClassVar[dict[str, Port]] = {
        "labels": _LABELS,
        "probabilities": Tensor("B", semantic=CONFIDENCE),
    }

    def __init__(
        self, characters: str | Sequence[str] | None = None, case_sensitive: bool = True
    ) -> None:
        super().__init__()
        self.characters = list(characters) if characters is not None else list(DAN_CHARACTERS)
        self.case_sensitive = case_sensitive

    def forward(self, **inputs: Any) -> dict[str, Any]:
        scores = torch.softmax(inputs["predictions"], dim=1)
        n = len(self.characters)
        texts, confidence = [], []
        start = 0
        for length in inputs["lengths"].tolist():
            best, index = scores[start : start + int(length)].topk(1)
            best, index = best[:, 0], index[:, 0]
            start += int(length)
            chars = []
            for k in index.tolist():
                if k - 1 in (n, n + 1):  # EOS or PAD
                    break
                if 0 <= k - 1 < n:
                    chars.append(self.characters[k - 1])
            texts.append("".join(chars))
            confidence.append(torch.exp(torch.log(best).sum() / best.size(0)))
        return {"labels": texts, "probabilities": torch.stack(confidence)}


@register_node("str.SRNTokenizer@1", roles={"decoder": "srn"}, method="srn")
class SRNTokenizer(Node):
    """Decoding of SRN, as DTR decoded: the best class at each step, stopped at the class
    `pad_token`, then the text cut at the first occurrence of the text of the second-to-last
    class.

    Class `i` is `characters[i]`; if `characters` has no more than `pad_token` entries, `[GO]`
    and `[s]` are appended (with 36 characters, class 36 is `[GO]`, the padding, and 37 is
    `[s]`). The second-to-last class is then `[GO]`, the padding class itself, so after the
    stop at `pad_token` the cut never applies, and a predicted class 37 is written as the
    literal text `[s]`: classes `[0, 37, 1]` give `"0[s]1"`, as in DTR. Decoding is stopped
    by the padding class only. `max_length` is used to encode labels for training (not ported
    yet); decoding does not use it.

    Source: DTR `SRNTokenizer` (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"logits": _SCORES}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}

    def __init__(
        self, characters: str | Sequence[str], max_length: int, pad_token: int = 36
    ) -> None:
        super().__init__()
        self.character = list(characters)
        if len(self.character) <= pad_token:
            self.character += ["[GO]", "[s]"]
        self.max_length = max_length
        self.pad_token = pad_token

    def forward(self, **inputs: Any) -> dict[str, Any]:
        end = self.character[-2]
        texts = []
        for row in inputs["logits"].max(2)[1].tolist():
            if self.pad_token in row:
                row = row[: row.index(self.pad_token)]
            text = "".join(self.character[i] for i in row if i < len(self.character))
            cut = text.find(end)
            texts.append(text if cut == -1 else text[:cut])
        return {"labels": texts}


@register_node("str.AttentionTokenizerModel@1", roles={"decoder": "attention"})
class AttentionTokenizerModel(Node):
    """Decoding of MORAN's scores (`CustomASRNModel`, `(B, max_length, K)`): the best class at
    each step of each image, written with the alphabet, cut at the first `$` (the end) and
    stripped of surrounding spaces. Scores with another number of steps than `max_length`
    are rejected, so that steps are never grouped across images.

    Differences from DTR: DTR took the scores packed, `(B * max_length, K)`, and grouped them
    by `max_length` rows, which mixes images when the decoder ran another number of steps.
    In the MORAN configuration both are 20, and the labels are the same.

    The alphabet is `separator.join(characters).split(separator)`, as in MORAN; class `i` is
    its entry `i`. Encoding labels for training is not ported yet.

    Source: DTR `AttentionTokenizerModel` (Apache-2.0), after `strLabelConverterForAttention`
    of Canjie-Luo/MORAN_v2 (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "S", "K")}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}
    sizes: ClassVar[dict[str, str]] = {"S": "max_length"}

    def __init__(
        self,
        characters: str | Sequence[str] | None = None,
        separator: str = ":",
        max_length: int = 25,
    ) -> None:
        super().__init__()
        if max_length <= 0:
            raise ValueError(
                f"AttentionTokenizerModel: max_length must be positive, got {max_length}"
            )
        chars = list(characters) if characters is not None else list(MORAN_CHARACTERS)
        self.alphabet = separator.join(chars).split(separator)
        self.separator = separator
        self.max_length = max_length

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits: torch.Tensor = inputs["logits"]
        if logits.dim() != 3 or logits.size(1) != self.max_length:
            raise ValueError(
                f"AttentionTokenizerModel: expected scores (B, {self.max_length}, K), got "
                f"{tuple(logits.shape)}; max_length must be the number of decoder steps"
            )
        texts = []
        for row in logits.max(2)[1].tolist():
            text = "".join(self.alphabet[i] for i in row)
            texts.append(text.split("$")[0].strip())
        return {"labels": texts}
