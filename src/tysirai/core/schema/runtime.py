"""The `runtime` section: how a graph is served. Read by execution engines only.

Built on: pydantic.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Policy = Literal["FIFO", "LIFO", "CONSTANT", "BATCH", "BROADCAST"]


class EdgeSpec(BaseModel):
    """Link policy of the buffer of one producer key (`node:port`)."""

    model_config = ConfigDict(extra="forbid")

    policy: Policy = "FIFO"
    max: int | None = Field(default=None, ge=1)
    timeout_ms: int | None = Field(default=None, ge=0)


class RuntimeSpec(BaseModel):
    """Serving profile: devices, placement, link policies, serving-only overrides, taps."""

    model_config = ConfigDict(extra="forbid")

    devices: dict[str, list[int]] = Field(default_factory=dict)
    placement: dict[str, str] = Field(default_factory=dict)
    edges: dict[str, EdgeSpec] = Field(default_factory=dict)
    nodes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    taps: list[str] = Field(default_factory=list)
    deterministic: bool = False
