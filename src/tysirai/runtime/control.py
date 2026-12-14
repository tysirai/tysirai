"""Control messages of the stream executor (TYSIR.md 7.5).

`SetParam` changes an attribute of a built node (a threshold, for example). The executor of the
node applies it between two steps, so one step never mixes two values. A `CONSTANT` link is
swapped with `StreamExecutor.swap_constant`, and a pipeline run is paused, resumed and cancelled
with its live commands (`tysirai.runtime.pipeline`).

Built on: dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SetParam:
    node: str
    name: str
    value: Any
