"""Training: trainer, recipes, losses, checkpoints.

`tysirai.train(recipe, out)` is `tysirai.train.trainer.train`: the package is callable, so the
public name and the package name are the same (TYSIR.md, Section 3).
"""

from __future__ import annotations

import sys
import types
from typing import Any


class _Callable(types.ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from tysirai.train.trainer import train

        return train(*args, **kwargs)


sys.modules[__name__].__class__ = _Callable
