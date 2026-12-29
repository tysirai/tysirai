"""Model complexity: parameters, size of the weights, and FLOPs of one forward pass.

FLOPs are counted by `torch.utils.flop_counter` on one sample, with the input of the protocol;
operations it does not count (for example Pillow resizing in a processor node) are not included.
The fused attention and LSTM kernels of PyTorch have no rule there and would count as 0, so they
are off during the count: the layers then run as matrix products.
The count depends on the PyTorch version (its rules per operation change), so the version is
recorded with it.

Built on: torch.utils.flop_counter.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

__all__ = ["METHOD", "complexity"]

METHOD = 2
"""Version of the count, part of the key of a kept value. 2: without the fused kernels."""

_ATTENTION = (  # the fused attention kernels behind `scaled_dot_product_attention`
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_cudnn_attention",
)


def _attention_flops(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> int:
    """FLOPs of attention whose key and value heads are shared by groups of query heads.

    Older torch (2.9, for example) asserts that the query, key and value have the same number
    of heads; the kernel repeats the key and value heads, so the count does the same.
    """
    from torch.utils.flop_counter import sdpa_flop_count

    heads = query[1]
    return int(sdpa_flop_count(query, (key[0], heads, *key[2:]), (value[0], heads, *value[2:])))


@contextmanager
def _unfused() -> Iterator[None]:
    """Attention and recurrent layers as matrix products, which the counter knows."""
    mha, mkldnn, cudnn = torch.backends.mha, torch.backends.mkldnn, torch.backends.cudnn
    before = mha.get_fastpath_enabled(), mkldnn.enabled, cudnn.enabled
    try:
        mha.set_fastpath_enabled(False)
        mkldnn.enabled = cudnn.enabled = False  # type: ignore[assignment]
        yield
    finally:
        mha.set_fastpath_enabled(before[0])
        mkldnn.enabled, cudnn.enabled = before[1:]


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
    ops = [getattr(torch.ops.aten, name) for name in _ATTENTION if hasattr(torch.ops.aten, name)]
    counter = FlopCounterMode(display=False, custom_mapping=dict.fromkeys(ops, _attention_flops))
    # The counter's module tracker hooks the gradient of every module input that requires one;
    # an input made from a parameter (SRN's reading-order embedding) breaks those hooks. No
    # gradient is needed here, so parameters stop requiring one during the count.
    requires = [(p, p.requires_grad) for p in model.parameters()]
    try:
        for p, _ in requires:
            p.requires_grad_(False)
        with torch.inference_mode(), _unfused(), counter:
            model(**inputs)
    finally:
        for p, flag in requires:
            p.requires_grad_(flag)
    # Nodes that load a model from its own repository (`vlm.External`) keep it out of the
    # state dict; they report its size themselves. Its FLOPs are counted above like any other.
    for module in model.modules():
        external = getattr(module, "external_size", None)
        if callable(external):
            extra = external()
            parameters += extra["parameters"]
            size += extra["weights_bytes"]
    return {
        "parameters": parameters,
        "weights_bytes": size,
        "flops": counter.get_total_flops(),
        "flops_counter": f"torch {torch.__version__}",  # the count depends on the version
    }
