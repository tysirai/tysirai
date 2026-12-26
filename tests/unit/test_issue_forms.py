"""The request forms offer every board: GitHub reads them as static files, so nothing else
keeps their list up to date."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
# the folder of each board Space, and its option in the forms
BOARDS = {
    "str": "STR (scene text recognition)",
    "age": "Age (facial age estimation)",
    "face-detection": "Face detection",
    "cxr": "Chest X-ray",
    "medvqa": "Medical VQA",
    "histo": "Histopathology",
    "retina": "Retina",
    "brain": "Brain MRI",
}


def test_every_board_space_has_an_option() -> None:
    spaces = {p.parent.name for p in (ROOT / "boards/spaces").glob("*/index.html")}
    assert spaces == set(BOARDS), "add the board here and to both request forms"


@pytest.mark.parametrize("form", ["request-model", "request-dataset"])
def test_the_form_lists_the_boards(form: str) -> None:
    path = ROOT / f".github/ISSUE_TEMPLATE/{form}.yml"
    fields = {f.get("id"): f for f in yaml.safe_load(path.read_text(encoding="utf-8"))["body"]}
    options = fields["board"]["attributes"]["options"]
    assert options == [*BOARDS.values(), "Other (name it in Task)"]
    assert "tasks.yaml" in fields["task"]["attributes"]["description"]
