"""TysirAI: one framework for the datasets and models of a field."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("tysirai")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "build", "evaluate", "fetch", "load", "load_dataset", "train"]


def __getattr__(name: str) -> Any:
    # `import tysirai` stays light: torch is imported on first use of `load` or `fetch`.
    if name in ("build", "load", "fetch"):
        from tysirai import api

        return getattr(api, name)
    if name == "evaluate":
        from tysirai.eval.evaluator import evaluate

        return evaluate
    if name == "train":  # the package, callable as the training function
        from importlib import import_module

        return import_module("tysirai.train")
    if name == "load_dataset":
        from tysirai.data.loaders import load_dataset

        return load_dataset
    raise AttributeError(f"module 'tysirai' has no attribute {name!r}")
