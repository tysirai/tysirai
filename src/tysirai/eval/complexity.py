"""Model complexity: parameters, size of the weights, and FLOPs of one forward pass.

FLOPs are counted by `torch.utils.flop_counter` on one sample, with the input of the protocol;
operations it does not count (for example Pillow resizing in a processor node) are not included.
The count depends on the PyTorch version (its rules per operation change), so the version is
recorded with it.

Built on: torch.utils.flop_counter.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["complexity"]


def complexity(model: nn.Module, inputs: dict[str, Any]) -> dict[str, Any]:
    """Parameters, bytes of the state dict, and FLOPs of `model(**inputs)` (one sample)."""
    from torch.utils.flop_counter import FlopCounterMode

    seen: set[int] = set()
    parameters = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            parameters += p.numel()
    size = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), counter:
        model(**inputs)
    return {
        "parameters": parameters,
        "weights_bytes": size,
        "flops": counter.get_total_flops(),
        "flops_counter": f"torch {torch.__version__}",  # the count depends on the version
    }
