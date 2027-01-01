"""`tysirai sample` (#880): the seeds, the parts, the shards, a resume and the solvers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("datasets")

from typer.testing import CliRunner

import tysirai
from tysirai import sampling
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor
from tysirai.sampling import Sampler, SamplingError, load_samples, sample


@register_node("samplingtest.Pull@1")
class Pull(Node):
    """The exact network for data that are all `value`: the velocity, or the noise of `ddpm`."""

    inputs = {"x": Tensor("B", ELLIPSIS), "t": Tensor("B")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", ELLIPSIS, semantic="features")}  # noqa: RUF012

    def __init__(self, value: float = 0.5, ddpm: bool = False, bad: bool = False) -> None:
        super().__init__()
        self.value, self.ddpm, self.bad = value, ddpm, bad
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x, t = inputs["x"], inputs["t"].view(-1, *[1] * (inputs["x"].dim() - 1))
        if self.bad:
            return {"out": x * float("nan")}
        if not self.ddpm:
            return {"out": self.weight * (x - self.value) / t}
        from diffusers import DDPMScheduler

        a = DDPMScheduler(num_train_timesteps=100).alphas_cumprod[t]
        return {"out": self.weight * (x - a.sqrt() * self.value) / (1 - a).sqrt()}


@register_node("samplingtest.Mix@1")
class Mix(Node):
    """A network whose samples depend on their noise."""

    inputs = {"x": Tensor("B", ELLIPSIS), "t": Tensor("B")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", ELLIPSIS, semantic="features")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((1,), 0.3))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        t = inputs["t"].float().view(-1, *[1] * (inputs["x"].dim() - 1))
        return {"out": torch.tanh(self.weight * inputs["x"] + 0.01 * t)}


@register_node("samplingtest.Two@1")
class Two(Node):
    """A network whose velocity is an optional output, computed only when it is wanted."""

    inputs = {"x": Tensor("B", ELLIPSIS), "t": Tensor("B")}  # noqa: RUF012
    outputs: dict[str, Port] = {  # noqa: RUF012
        "out": Tensor("B", ELLIPSIS, semantic="features", optional=True),
        "same": Tensor("B", ELLIPSIS, semantic="features"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        found = {"same": self.weight * inputs["x"]}
        return {**found, "out": found["same"]} if "out" in self.wanted else found


LINE: list[torch.dtype] = []
"""The dtypes that the network `samplingtest.Line@1` gave."""


@register_node("samplingtest.Line@1")
class Line(Node):
    """A network with a linear layer, which autocast runs in half precision."""

    inputs = {"x": Tensor("B", ELLIPSIS), "t": Tensor("B")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", ELLIPSIS, semantic="features")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.line = torch.nn.Linear(3, 3)
        torch.nn.init.eye_(self.line.weight)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        found = self.line(inputs["x"]) * 0.3
        LINE.append(found.dtype)
        return {"out": found}


@register_node("samplingtest.Unit@1")
class Unit(Node):
    """[-1, 1] to [0, 255], or its inverse."""

    inputs = {"x": Tensor("B", ELLIPSIS)}  # noqa: RUF012
    outputs: dict[str, Port] = {"x": Tensor("B", ELLIPSIS, semantic="features")}  # noqa: RUF012

    def __init__(self, back: bool = False) -> None:
        super().__init__()
        self.back = back

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"]
        return {"x": (x + 1) * 127.5 if self.back else x.float() / 127.5 - 1}


FLOW = {"type": "flow_matching"}
DDPM = {"type": "ddpm", "steps": 100}


def saved(
    folder: Path,
    objective: dict[str, Any] = FLOW,
    net: str = "samplingtest.Mix@1",
    shape: tuple[int, ...] = (2, 3),
    kind: str = "tensor",
    **args: Any,
) -> str:
    """A generative model as `tysirai train` saves it; gives its address."""
    graph = {
        "schema": "graph/1", "inputs": {"x": kind, "t": "time"},
        "nodes": {
            "prepare": {"type": "samplingtest.Unit@1", "inputs": {"x": "x"}},
            "net": {"type": net, "args": args, "inputs": {"x": "prepare:x", "t": "t"}},
            "restore": {"type": "samplingtest.Unit@1", "args": {"back": True},
                        "inputs": {"x": "prepare:x"}},
        },
        "outputs": {"out": "net:same" if net == "samplingtest.Two@1" else "net:out",
                    "sample": "restore:x"},
    }  # fmt: skip
    GraphModel(graph).save_pretrained(folder)
    record = {
        "schema": "generation/1", "times": {"data": 0, "noise": 1}, "shape": list(shape),
        "objective": {**objective, "input": "x", "time": "t", "output": "net:out",
                      "prepare": "prepare:x", "restore": "restore:x"},
    }  # fmt: skip
    (folder / "generation.json").write_text(json.dumps(record), encoding="utf-8")
    return f"file://{folder}"


def values(folder: Path) -> Any:
    rows = load_samples(folder)
    assert rows["seed"][:] == sorted(rows["seed"][:])
    return np.stack([np.asarray(x) for x in rows["sample"]])


@pytest.fixture(autouse=True)
def small_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sampling, "PART", 4)


@pytest.mark.parametrize("objective", [FLOW, DDPM])
def test_shards_a_resume_and_batches_give_the_same_samples(
    tmp_path: Path, objective: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = saved(tmp_path / "model", objective)
    given: dict[str, Any] = {"n": 18, "first_seed": 5, "steps": 7, "device": "cpu"}
    report = tysirai.sample(model, tmp_path / "whole", **given)
    assert report["complete"] and report["parts"] == report["done"] == 5
    whole = values(tmp_path / "whole")
    assert load_samples(tmp_path / "whole")["seed"][:] == list(range(5, 23))
    assert len(np.unique(whole.reshape(18, -1), axis=0)) == 18

    first = sample(model, tmp_path / "shards", shard=(2, 2), **given)
    assert not first["complete"] and first["done"] == 2
    with pytest.raises(SamplingError, match="3 parts are missing"):
        load_samples(tmp_path / "shards")
    assert sample(model, tmp_path / "shards", shard=(1, 2), **given)["complete"]
    np.testing.assert_array_equal(values(tmp_path / "shards"), whole)
    record = json.loads((tmp_path / "shards" / "sample.json").read_text(encoding="utf-8"))
    assert [m["parts"] for m in record["made_by"]] == [[1, 3], [0, 2, 4]]

    draw, calls = Sampler.draw, []

    def stopping(self: Sampler, seeds: Any, *more: Any) -> torch.Tensor:
        calls.append(seeds)
        if len(calls) == 6:  # in the middle of the third part
            raise KeyboardInterrupt
        return draw(self, seeds, *more)

    monkeypatch.setattr(Sampler, "draw", stopping)
    with pytest.raises(KeyboardInterrupt):
        sample(model, tmp_path / "stopped", batch_size=2, **given)
    monkeypatch.setattr(Sampler, "draw", draw)
    with pytest.raises(SamplingError, match="resume keeps them"):
        sample(model, tmp_path / "stopped", **given)
    kept = (tmp_path / "stopped" / "part-00000.arrow").stat().st_mtime_ns
    assert sample(model, tmp_path / "stopped", resume=True, **given)["complete"]
    assert (tmp_path / "stopped" / "part-00000.arrow").stat().st_mtime_ns == kept
    np.testing.assert_allclose(values(tmp_path / "stopped"), whole, rtol=1e-5)

    sample(model, tmp_path / "ones", batch_size=1, **given)
    np.testing.assert_allclose(values(tmp_path / "ones"), whole, rtol=1e-5)


@pytest.mark.parametrize("steps", [1, 3, 7, 60, 99, 100])
def test_the_solvers_end_at_the_data(tmp_path: Path, steps: int) -> None:
    for objective, ddpm in ((FLOW, False), (DDPM, True)):
        folder = tmp_path / objective["type"]
        saved(folder, objective, "samplingtest.Pull@1", ddpm=ddpm)
        model = tysirai.load(f"file://{folder}")
        found = Sampler(model, steps=steps).draw(range(3))
        assert found.shape == (3, 2, 3)
        np.testing.assert_allclose(found.numpy(), 1.5 * 127.5, rtol=1e-3)


def test_the_sampler_takes_the_schedule_of_the_record(tmp_path: Path) -> None:
    model = tysirai.load(saved(tmp_path / "model", DDPM))
    assert float(Sampler(model).objective.scheduler.betas[-1]) == pytest.approx(0.02)  # older
    assert model.generation is not None
    model.generation |= {"beta_start": 0.001, "beta_end": 0.2}
    assert Sampler(model).objective.scheduler.betas[[0, -1]].tolist() == pytest.approx([0.001, 0.2])


def test_images_are_png(tmp_path: Path) -> None:
    model = saved(tmp_path / "model", net="samplingtest.Pull@1", shape=(3, 4, 6), kind="image")
    sample(model, tmp_path / "out", n=2, steps=2, device="cpu")
    image = load_samples(tmp_path / "out")[0]["sample"]
    assert image.format == "PNG" and image.size == (6, 4) and image.mode == "RGB"
    assert set(np.asarray(image).ravel()) == {191}
    record = json.loads((tmp_path / "out" / "sample.json").read_text(encoding="utf-8"))
    assert record["column"] == "image"


def test_the_record_repeats_the_run(tmp_path: Path) -> None:
    model = saved(tmp_path / "model", DDPM)
    sample(model, tmp_path / "a", n=3, first_seed=9, steps=5, batch_size=2, device="cpu")
    r = json.loads((tmp_path / "a" / "sample.json").read_text(encoding="utf-8"))
    assert r["schema"] == "sample/1" and len(r["weights"]) == len(r["graph"]) == 64
    assert r["precision"]["dtype"] == ["float32"] and r["made_by"][0]["environment"]["python"]
    made = r["made_by"][0]
    again = {k: r[k] for k in ("n", "first_seed", "solver", "steps")}
    sample(
        r["model"], tmp_path / "b", batch_size=made["batch_size"], device=made["device"], **again
    )
    np.testing.assert_array_equal(values(tmp_path / "a"), values(tmp_path / "b"))


def test_the_record_has_the_changed_arguments(tmp_path: Path) -> None:
    address = saved(tmp_path / "model", net="samplingtest.Pull@1")
    changed = tysirai.load(address, overrides={"net.value": 0.75})
    sample(changed, tmp_path / "a", n=2, steps=2, device="cpu")
    r = json.loads((tmp_path / "a" / "sample.json").read_text(encoding="utf-8"))
    assert r["overrides"] == {"net.value": 0.75}
    again = tysirai.load(r["model"], overrides=r["overrides"])
    sample(again, tmp_path / "b", n=2, steps=2, device="cpu")
    np.testing.assert_array_equal(values(tmp_path / "a"), values(tmp_path / "b"))
    with pytest.raises(SamplingError, match="made with another graph, overrides"):
        sample(address, tmp_path / "a", n=2, steps=2, device="cpu", resume=True)
    changed.loaded_from = None
    with pytest.raises(SamplingError, match="has no address"):
        sample(changed, tmp_path / "c", n=2, device="cpu")
    assert not (tmp_path / "c").exists()


def test_an_optional_port_that_no_output_reads(tmp_path: Path) -> None:
    address = saved(tmp_path / "model", net="samplingtest.Two@1")
    sample(address, tmp_path / "out", n=2, steps=2, device="cpu")
    assert values(tmp_path / "out").shape == (2, 2, 3)


@pytest.mark.parametrize("objective", [FLOW, DDPM])
def test_half_precision_is_that_of_the_network_only(
    tmp_path: Path, objective: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from diffusers import DDPMScheduler, FlowMatchEulerDiscreteScheduler

    model = saved(tmp_path / "model", objective, "samplingtest.Line@1", shape=(4, 3))
    solver: Any = DDPMScheduler if objective is DDPM else FlowMatchEulerDiscreteScheduler
    step, seen = solver.step, []

    def watched(self: Any, given: torch.Tensor, t: Any, x: torch.Tensor, **more: Any) -> Any:
        seen.append((given.dtype, x.dtype))
        return step(self, given, t, x, **more)

    monkeypatch.setattr(solver, "step", watched)
    LINE.clear()
    given: dict[str, Any] = {"n": 6, "steps": 9, "device": "cpu"}
    sample(model, tmp_path / "full", **given)
    assert set(LINE) == {torch.float32}
    LINE.clear()
    sample(model, tmp_path / "half", precision="bf16", **given)
    assert set(LINE) == {torch.bfloat16}  # the network ran in it, the solver did not
    assert set(seen) == {(torch.float32, torch.float32)}
    full, half = values(tmp_path / "full"), values(tmp_path / "half")
    assert not np.array_equal(full, half)
    np.testing.assert_allclose(half, full, atol=0.02 * full.std())
    said = [json.loads((tmp_path / d / "sample.json").read_text(encoding="utf-8"))["precision"]
            for d in ("full", "half")]  # fmt: skip
    assert [p["autocast"] for p in said] == [None, "bfloat16"]
    assert [p["dtype"] for p in said] == [["float32"], ["float32"]]
    with pytest.raises(SamplingError, match="another precision"):
        sample(model, tmp_path / "half", resume=True, **given)
    for precision, match in (("fp16", "needs a GPU"), ("float16", "expected one of no, fp16")):
        with pytest.raises(ValueError, match=match):
            sample(model, tmp_path / "refused", precision=precision, **given)
    assert not (tmp_path / "refused").exists()


def test_a_call_cut_off_in_its_first_write(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "sample.json.tmp").write_text("{", encoding="utf-8")
    assert sample(saved(tmp_path / "model"), tmp_path / "out", n=2, steps=2, device="cpu")[
        "complete"
    ]


def test_what_is_refused(tmp_path: Path) -> None:
    model = saved(tmp_path / "model")
    out = tmp_path / "out"
    sample(model, out, n=4, steps=2, device="cpu")
    with pytest.raises(SamplingError, match="made with another steps"):
        sample(model, out, n=4, steps=3, device="cpu", resume=True)
    with pytest.raises(SamplingError, match="needs 'euler'"):
        sample(model, tmp_path / "x", n=4, solver="ancestral", device="cpu")
    with pytest.raises(ValueError, match="too few for 2 shards"):
        sample(model, tmp_path / "x", n=4, shard=(1, 2), device="cpu")
    with pytest.raises(ValueError, match="n must be at least 1"):
        sample(model, tmp_path / "x", n=0)
    with pytest.raises(SamplingError, match=r"trained with 100"):
        sample(saved(tmp_path / "d", DDPM), tmp_path / "x", n=1, steps=101, device="cpu")
    bad = saved(tmp_path / "bad", net="samplingtest.Pull@1", bad=True)
    with pytest.raises(SamplingError, match="not finite"):
        sample(bad, tmp_path / "x", n=1, device="cpu")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "file").touch()
    with pytest.raises(SamplingError, match="is not empty"):
        sample(model, tmp_path / "other", n=1, device="cpu")
    (tmp_path / "model" / "generation.json").unlink()
    with pytest.raises(SamplingError, match="is not generative"):
        sample(model, tmp_path / "x", n=1, device="cpu")


def test_the_command(tmp_path: Path) -> None:
    given = ["sample", saved(tmp_path / "model"), "--steps", "2", "--device", "cpu"]
    given += ["--n", "8", "--out", str(tmp_path / "out"), "--json"]
    result = CliRunner().invoke(app, [*given, "--shard", "2/2"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["done"] == 1
    assert CliRunner().invoke(app, [*given, "--shard", "2"]).exit_code == 2
    assert CliRunner().invoke(app, [*given, "--steps", "0"]).exit_code == 2
    result = CliRunner().invoke(app, [*given, "--precision", "fp16"])
    assert result.exit_code == 2 and "needs a GPU" in result.output
    assert CliRunner().invoke(app, [*given, "--shard", "2/2"]).exit_code == 1  # without --resume
