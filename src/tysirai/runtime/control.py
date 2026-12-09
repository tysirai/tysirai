"""Control messages of the stream executor (TYSIR.md 7.5).

`SetParam` changes an attribute of a built node (a threshold, for example). The executor of the
node applies it between two steps, so one step never mixes two values.

Built on: dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# shortcut: only set_param; add pause, resume, swap_constant and cancel when the demo needs them


@dataclass(frozen=True)
class SetParam:
    node: str
    name: str
    value: Any
