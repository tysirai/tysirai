"""Every example graph validates and runs, so the documentation cannot go out of date."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.core.graph import Graph
from tysirai.core.model import GraphModel

EXAMPLES = sorted(
    p
    for p in (Path(__file__).resolve().parents[2] / "examples").iterdir()
    if p.suffix in {".json", ".yaml", ".yml"}
)


def test_examples_exist() -> None:
    assert len(EXAMPLES) >= 2


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_validates_with_cli(path: Path) -> None:
    result = CliRunner().invoke(app, ["validate", str(path)])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_runs(path: Path) -> None:
    graph = Graph.build(path)
    model = GraphModel(graph)
    first = next(iter(graph.document.nodes.values()))
    features = first.args["in_features"]
    out = model(x=torch.randn(2, features))
    assert set(out) == set(graph.document.outputs)
