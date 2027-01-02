"""No model of transformers is loaded with layers from `kernels-community` (#1230): code of another
repository, which transformers downloads by default since 5.27 and the graph does not name."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

import tysirai

NO_NETWORK = ("Tokenizer", "Processor", "Config", "GraphModel")
"""Classes whose `from_pretrained` builds no network of transformers."""


def _loads() -> list[tuple[str, ast.Call]]:
    found = []
    root = Path(tysirai.__file__).parent
    for file in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_pretrained"
                and not ast.unparse(node.func.value).endswith((*NO_NETWORK, "cls"))
            ):
                found.append((f"{file.relative_to(root).as_posix()}:{node.lineno}", node))
    return found


def test_every_load_of_a_model_turns_the_kernels_off() -> None:
    loads = _loads()
    assert len(loads) >= 5  # the search finds them
    for where, call in loads:
        given = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert given.get("use_kernels") == "False", f"{where}: pass use_kernels=False"


def test_transformers_gets_the_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed version, and the lowest one in the CI, turn the kernels off with it."""
    tf = pytest.importorskip("transformers")
    from transformers.modeling_utils import PreTrainedModel

    config = tf.ViTConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        image_size=32, patch_size=8,
    )  # fmt: skip
    tf.ViTForImageClassification(config).save_pretrained(tmp_path)
    tf.ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(tmp_path)
    seen: list[Any] = []
    was = PreTrainedModel.set_use_kernels

    def record(self: Any, use_kernels: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(use_kernels)
        return was(self, False)

    monkeypatch.setattr(PreTrainedModel, "set_use_kernels", record)
    tysirai.load(f"file://{tmp_path.as_posix()}", task="classification")
    assert seen == [False]
