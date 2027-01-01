"""TysirAI: one framework for the datasets and models of a field."""

from __future__ import annotations

import atexit
import contextlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def _version() -> str:
    """The version of the code that runs. In a source checkout it is the one of its
    `pyproject.toml`: the metadata of an editable install keeps the version of the day it was
    installed, so runs would record an old version (#418)."""
    import tomllib

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject.is_file():  # else an installed package: no pyproject.toml next to it
        try:
            project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
            if project["name"] == "tysirai":
                return str(project["version"])
        except (OSError, UnicodeDecodeError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
            import warnings

            warnings.warn(
                f"pyproject.toml of the checkout cannot be read ({exc!r}); "
                "the version comes from the installed metadata",
                stacklevel=2,
            )
    try:
        return version("tysirai")
    except PackageNotFoundError:  # a source tree without pyproject.toml or installation
        return "0.0.0+unknown"


__version__ = _version()

__all__ = [
    "__version__",
    "build",
    "evaluate",
    "fetch",
    "load",
    "load_dataset",
    "new_protocol",
    "open_dataset",
    "open_protocol",
    "sample",
    "train",
]


def _wait_for_gpu() -> None:
    """Wait for the pending GPU work. On the ROCm build of PyTorch for Windows a process that
    ends while an output nobody read is still computed never ends (#689)."""
    torch = sys.modules.get("torch")  # not imported here: nothing to wait for without it
    if torch is not None and torch.cuda.is_initialized():
        for device in range(torch.cuda.device_count()):
            with contextlib.suppress(RuntimeError):  # a device in error has nothing to wait for
                torch.cuda.synchronize(device)


if sys.platform == "win32":
    atexit.register(_wait_for_gpu)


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
    if name == "sample":
        from tysirai.sampling import sample

        return sample
    if name == "open_dataset":
        from tysirai.data.dataset import open_dataset

        return open_dataset
    if name in ("new_protocol", "open_protocol"):
        from tysirai.eval import several

        return getattr(several, name)
    if name == "load_dataset":
        from tysirai.data.loaders import load_dataset

        return load_dataset
    raise AttributeError(f"module 'tysirai' has no attribute {name!r}")
