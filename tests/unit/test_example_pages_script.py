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
OUTPUT = "### Output\n\n```text\ncls:label  [0]\n```\n"
REST = "## Interface\n\n| a |  \n\n## Notes\n\n- By hand: ```python\n## Interface\n\n\n"


def test_only_the_example_and_the_hub_task_change() -> None:
    old = HEAD.format(task="") + OLD + REST
    new = example_pages.changed_page(old, CARD)
    assert new.startswith(HEAD.format(task="pipeline_tag: image-classification\n") + "```python\n")
    assert new.endswith("\n\n" + REST) and "samples-v1/samples/histo/lymph-node.png" in new
    assert example_pages.changed_page(new, CARD) == new  # a second run changes nothing


def test_another_sample_file_is_replaced() -> None:
    new = example_pages.changed_page(HEAD.format(task="") + OLD + REST, CARD)
    old = new.replace("samples-v1", "samples-v0").replace("histo/lymph-node.png", "old/x.jpg")
    assert old.count("old/x.jpg") == 3 and example_pages.changed_page(old, CARD) == new
    shown = old.replace("\n" + REST, "\n" + OUTPUT + "\n" + REST)
    assert example_pages.changed_page(shown, CARD) == new  # the output was of the other file
    with pytest.raises(ValueError, match="not the one of the exporter"):
        example_pages.changed_page(old.replace("x.jpg).", "x.jpg). Mine."), CARD)


def test_a_hub_task_of_the_page_is_kept() -> None:
    old = HEAD.format(task="pipeline_tag: other\n") + OLD + REST
    assert example_pages.changed_page(old, CARD).count("pipeline_tag") == 1


def test_an_example_written_by_hand_is_refused() -> None:
    old = HEAD.format(task="") + OLD.replace("image`.", "image`. Mine.") + REST
    with pytest.raises(ValueError, match="not the one of the exporter"):
        example_pages.changed_page(old, CARD)


def test_an_output_is_added_once_and_kept() -> None:
    page = example_pages.changed_page(HEAD.format(task="") + OLD + REST, CARD)
    shown = example_pages.changed_page(page, CARD, OUTPUT)
    assert shown == page.replace("\n" + REST, "\n" + OUTPUT + "\n" + REST)
    assert example_pages.changed_page(shown, CARD, OUTPUT) == shown
    assert example_pages.changed_page(shown, CARD) == shown
    other = example_pages.changed_page(shown, CARD, OUTPUT.replace("[0]", "[1]"))
    assert other == shown.replace("[0]", "[1]")


def test_an_output_needs_the_example_it_was_run_with() -> None:
    old = HEAD.format(task="") + OLD + REST
    with pytest.raises(ValueError, match="change it first"):
        example_pages.changed_page(old, CARD, OUTPUT)
    page = example_pages.changed_page(old, CARD)
    for text in ("text\n", OUTPUT + "\n" + OUTPUT, OUTPUT + "\n## Interface\n"):
        with pytest.raises(ValueError, match="not one section"):
            example_pages.changed_page(page, CARD, text)


def test_a_section_after_the_output_is_not_taken_for_it() -> None:
    page = example_pages.changed_page(HEAD.format(task="") + OLD + REST, CARD)
    commented = OUTPUT.replace("cls:label", "# a comment\n### Output\ncls:label")
    shown = example_pages.changed_page(page, CARD, commented)  # headings in a code block are text
    assert example_pages.split_output(shown) == (page, "\n" + commented)
    by_hand = shown.replace("\n" + REST, "\n### Caveat\n\nMine.\n\n" + REST)
    without, section = example_pages.split_output(by_hand)
    assert section == "\n" + commented and "\n### Caveat\n\nMine.\n" in without
    with pytest.raises(ValueError, match="not the one of the exporter"):
        example_pages.changed_page(by_hand, CARD, OUTPUT)
