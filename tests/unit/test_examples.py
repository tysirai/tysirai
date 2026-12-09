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
    if "images" in graph.document.inputs:  # a face graph: a plain image, so no face is found
        pytest.importorskip("cv2")
        import urllib.error

        from tysirai.core.executor import ExecutionError

        try:
            out = model(images=[torch.full((3, 64, 80), 128, dtype=torch.uint8)])
        except ExecutionError as exc:  # the node wraps the error of the download
            if isinstance(exc.__cause__, urllib.error.URLError | TimeoutError):
                pytest.skip(f"the model file cannot be downloaded: {exc.__cause__}")
            raise
    else:
        first = next(iter(graph.document.nodes.values()))
        out = model(x=torch.randn(2, first.args["in_features"]))
    assert set(out) == set(graph.document.outputs)


def test_the_porting_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    from packaging.version import Version

    from tysirai.models.safety import SAFE_TORCH

    if Version(torch.__version__).release < SAFE_TORCH.release:
        pytest.skip("the example reads a pickle checkpoint: torch 2.6 or later")

    monkeypatch.chdir(tmp_path)
    examples = Path(__file__).resolve().parents[2] / "examples"
    script = examples / "porting" / "port_tiny_classifier.py"
    runpy.run_path(str(script), run_name="__main__")
    assert (tmp_path / "tiny-classifier" / "tysirai_card.yaml").is_file()
