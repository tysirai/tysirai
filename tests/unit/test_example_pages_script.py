"""`scripts/example_pages.py` changes the example and the Hub task of a page, nothing else."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tysirai.models.cards import ModelCard

pytest.importorskip("huggingface_hub")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "example_pages.py"
_spec = importlib.util.spec_from_file_location("example_pages", SCRIPT)
assert _spec is not None and _spec.loader is not None
example_pages = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example_pages)

CARD = ModelCard.model_validate(
    {
        "card": "model-card/3",
        "name": "tysirai/X-PCam",
        "version": "v1",
        "kind": "hosted",
        "task": "medical/classification/multiclass",
        "interface": {"inputs": {"images": "image"}, "outputs": {"cls:probs": "Tensor"}},
        "lineage": {"paper": "P", "training_data": "undisclosed"},
        "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        "files": {},
    }
)
HEAD = "---\nlicense: mit\n{task}tags:\n- tysirai\nmodel-index:\n- name: 'x'  \n---\n\n# X\n\n"
OLD = """```python
import tysirai

model = tysirai.load("hf://tysirai/X-PCam@v1")
outputs = model(images=images)
outputs["cls:probs"]
```

`images` is an input of type `image`.

"""
REST = "## Interface\n\n| a |  \n\n## Notes\n\n- By hand: ```python\n## Interface\n\n\n"


def test_only_the_example_and_the_hub_task_change() -> None:
    old = HEAD.format(task="") + OLD + REST
    new = example_pages.changed_page(old, CARD)
    assert new.startswith(HEAD.format(task="pipeline_tag: image-classification\n") + "```python\n")
    assert new.endswith("\n\n" + REST) and "samples-v1/samples/histo/lymph-node.png" in new
    assert example_pages.changed_page(new, CARD) == new  # a second run changes nothing


def test_a_hub_task_of_the_page_is_kept() -> None:
    old = HEAD.format(task="pipeline_tag: other\n") + OLD + REST
    assert example_pages.changed_page(old, CARD).count("pipeline_tag") == 1


def test_an_example_written_by_hand_is_refused() -> None:
    old = HEAD.format(task="") + OLD.replace("image`.", "image`. Mine.") + REST
    with pytest.raises(ValueError, match="not the one of the exporter"):
        example_pages.changed_page(old, CARD)
