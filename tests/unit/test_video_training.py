"""Training on video clips: epochs, augmentation, a validation split and the selected epoch,
seeds, and exact resume. The clips are made here with PyAV; no real clip is used."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
av = pytest.importorskip("av")

import tysirai.nodes.video  # noqa: E402, F401  (video.SampleOrPad@1)
from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train import trainer as trainer_module  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, _augment, _best, select_ids, train  # noqa: E402


@register_node("videotraintest.Brightness@1")
class Brightness(Node):
    """Two classes from the mean level of a clip, with dropout (the random states matter)."""

    inputs: ClassVar[dict[str, Port]] = {"video": Tensor("B", "N", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", 2),
        "label": Tensor("B", dtype="int64", semantic="cls.label"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, 2)
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        level = inputs["video"].float().mean(dim=(1, 2, 3, 4)) / 255
        logits = self.linear(self.dropout(level[:, None] * 4 - 2))
        return {"logits": logits, "label": logits.argmax(-1)}


GRAPH = {
    "schema": "graph/1",
    "inputs": {"video": "video"},
    "nodes": {
        "sample": {"type": "video.SampleOrPad@1", "args": {"num_frames": 4},
                   "inputs": {"video": "video"}},
        "cls": {"type": "videotraintest.Brightness@1", "inputs": {"video": "sample:video"}},
    },
    "outputs": {"cls:label": "cls:label"},
}  # fmt: skip


def _clip(frames: int, level: int) -> bytes:
    out = io.BytesIO()
    with av.open(out, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for _ in range(frames):
            image = np.full((16, 16, 3), level, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())
    return out.getvalue()


def _clips(n: int, start: int = 0) -> Any:
    """Bright clips are class 1, dark clips class 0; 3 to 6 frames each."""
    rng = np.random.default_rng(start)
    labels = [i % 2 for i in range(n)]
    videos = [
        {"bytes": _clip(3 + i % 4, int(rng.integers(150, 230) if y else rng.integers(20, 100))),
         "path": None}
        for i, y in enumerate(labels)
    ]  # fmt: skip
    ids = [f"clip/{start + i}" for i in range(n)]
    return datasets.Dataset.from_dict({"video": videos, "label": labels, "path": ids})


def _recipe(tmp_path: Path, **changes: Any) -> Recipe:
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    split = {"dataset": "toy/Clips@v1", "split": "train"}
    data = {
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {
            "train": [split],
            "val": [split],
            "media": "video",
            "target": "label",
            "augment": {"hflip": 0.5, "brightness": [0.8, 1.2], "contrast": [0.8, 1.2]},
        },
        "loss": {"type": "cross_entropy", "logits": "cls:logits"},
        "optimizer": {"name": "adamw", "lr": 0.05},
        "schedule": {"name": "linear"},
        "epochs": 3,
        "batch_size": 4,
        "select": {"metric": "f1", "mode": "max"},
        "seed": 42,
    }
    return Recipe.model_validate({**data, **changes})


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _weights(folder: Path) -> dict[str, torch.Tensor]:
    return GraphModel.from_pretrained(folder).state_dict()


def test_epochs_validation_and_the_selected_epoch(tmp_path: Path) -> None:
    out = tmp_path / "run"
    folder = train(_recipe(tmp_path), out, data=_clips(12), val_data=_clips(8, 100), device="cpu")
    assert len(_lines(out / "log.jsonl")) == 9  # 3 epochs of 12 // 4 steps
    scores = _lines(out / "val.jsonl")
    assert [r["epoch"] for r in scores] == [1, 2, 3] and [r["step"] for r in scores] == [3, 6, 9]
    assert all(r["n"] == 8 and set(r) >= {"accuracy", "f1", "specificity"} for r in scores)
    best = max(scores, key=lambda r: (r["f1"], -r["step"]))
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert record["selected"] == {"epoch": best["epoch"], "step": best["step"]}
    assert record["epochs"] == 3 and record["steps"] == 9
    kept = sorted(p.name for p in (out / "checkpoints").iterdir())
    assert kept == ["step-000000003", "step-000000006", "step-000000009"]  # one per epoch
    from safetensors.torch import load_file

    chosen = load_file(str(out / "checkpoints" / f"step-{best['step']:09d}" / "model.safetensors"))
    model = _weights(folder)
    assert all(torch.equal(model[k], chosen[k]) for k in model)


def test_the_selection_rule(tmp_path: Path) -> None:
    def pick(lines: list[dict[str, Any]], mode: str = "max") -> int:
        path = tmp_path / "val.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        recipe = _recipe(tmp_path, select={"metric": "f1", "mode": mode})
        return int(_best(path, recipe)["epoch"])

    lines = [{"epoch": 1, "step": 3, "f1": 0.5}, {"epoch": 2, "step": 6, "f1": 0.8},
             {"epoch": 3, "step": 9, "f1": 0.8}, {"epoch": 4, "step": 12, "f1": None}]  # fmt: skip
    assert pick(lines) == 2  # a tie keeps the earlier epoch; None is never chosen
    assert pick(lines, "min") == 1
    with pytest.raises(TrainingError, match="no epoch"):
        pick([{"epoch": 1, "step": 3, "f1": None}])
    nan = [{"epoch": 1, "step": 3, "f1": float("nan")}, {"epoch": 2, "step": 6, "f1": 0.1}]
    assert pick(nan) == 2 and pick(nan, "min") == 2  # NaN is never chosen


def test_the_same_seed_gives_the_same_weights_and_scores(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, epochs=2)
    a = train(recipe, tmp_path / "a", data=_clips(12), val_data=_clips(8, 100), device="cpu")
    b = train(recipe, tmp_path / "b", data=_clips(12), val_data=_clips(8, 100), device="cpu")
    assert _lines(tmp_path / "a" / "val.jsonl") == _lines(tmp_path / "b" / "val.jsonl")
    assert _lines(tmp_path / "a" / "log.jsonl") == _lines(tmp_path / "b" / "log.jsonl")
    wa, wb = _weights(a), _weights(b)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


@pytest.mark.parametrize("redraw", ["per_run", "per_epoch"])
def test_a_resumed_run_equals_an_uninterrupted_one(tmp_path: Path, redraw: str) -> None:
    augment = {"hflip": 0.5, "brightness": [0.8, 1.2], "contrast": [0.8, 1.2], "redraw": redraw}
    recipe = _recipe(tmp_path, data={**_recipe(tmp_path).data.model_dump(), "augment": augment},
                     checkpoint_every=100)  # fmt: skip
    rows, val = _clips(12), _clips(8, 100)
    whole = train(recipe, tmp_path / "whole", data=rows, val_data=val, device="cpu")
    parts = tmp_path / "parts"
    train(recipe, parts, data=rows, val_data=val, device="cpu", stop_after=4)  # into epoch 2
    (parts / "val.jsonl").open("a").write('{"epoch": 9, "step": 99, "f1": 1.0}\n')  # torn write
    done = train(recipe, parts, data=rows, val_data=val, device="cpu", resume=True)
    assert _lines(parts / "log.jsonl") == _lines(tmp_path / "whole" / "log.jsonl")
    assert _lines(parts / "val.jsonl") == _lines(tmp_path / "whole" / "val.jsonl")
    wa, wb = _weights(whole), _weights(done)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_resume_reads_an_older_recipe_and_a_torn_validation_line(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, checkpoint_every=100)
    rows, val, out = _clips(12), _clips(8, 100), tmp_path / "run"
    train(recipe, out, data=rows, val_data=val, device="cpu", stop_after=4)
    saved = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
    del saved["seeds"], saved["data"]["augment"]["redraw"]  # as written before these fields
    (out / "recipe.json").write_text(json.dumps(saved), encoding="utf-8")
    with (out / "val.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"epoch": 2, "st')  # the process died while writing
    train(recipe, out, data=rows, val_data=val, device="cpu", resume=True)
    assert [r["epoch"] for r in _lines(out / "val.jsonl")] == [1, 2, 3]
    lines = (out / "val.jsonl").read_text(encoding="utf-8").splitlines()
    (out / "val.jsonl").write_text("broken\n" + "\n".join(lines) + "\n", encoding="utf-8")
    from tysirai.train.trainer import _cut_val

    with pytest.raises(TrainingError, match="line 1"):  # damage before the end is refused
        _cut_val(out / "val.jsonl", 9)


def test_a_run_of_the_older_redraw_default_goes_on_with_it(tmp_path: Path) -> None:
    """Before v0.1.9 a recipe without `redraw` drew once per run (#942)."""
    recipe = _recipe(tmp_path, checkpoint_every=100)
    assert recipe.data.augment is not None and recipe.data.augment.redraw == "per_epoch"

    def redraw(value: str) -> Any:
        data = recipe.data.model_dump()
        return _recipe(
            tmp_path, checkpoint_every=100,
            data={**data, "augment": {**data["augment"], "redraw": value}},
        )  # fmt: skip

    rows, val, out, said = _clips(12), _clips(8, 100), tmp_path / "run", list[str]()
    whole = train(redraw("per_run"), tmp_path / "whole", data=rows, val_data=val, device="cpu")
    train(redraw("per_run"), out, data=rows, val_data=val, device="cpu", stop_after=4)
    with pytest.raises(TrainingError, match="differs from the run"):
        train(redraw("per_epoch"), out, data=rows, val_data=val, device="cpu", resume=True)
    done = train(recipe, out, data=rows, val_data=val, device="cpu", resume=True,
                 progress=said.append)  # fmt: skip
    assert _lines(out / "log.jsonl") == _lines(tmp_path / "whole" / "log.jsonl")
    wa, wb = _weights(whole), _weights(done)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert "augment: one draw per row for the whole run (redraw: per_run)" in said
    saved = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
    assert saved["data"]["augment"]["redraw"] == "per_run"


def test_the_augmentation_draw(tmp_path: Path) -> None:
    clip = torch.arange(2 * 3 * 4 * 4, dtype=torch.uint8).reshape(2, 3, 4, 4) * 2
    run = _recipe(tmp_path, data={**_recipe(tmp_path).data.model_dump(),
                                  "augment": {"hflip": 1.0}})  # fmt: skip
    assert torch.equal(_augment(clip, run, row=0, epoch=0), clip.flip(-1))  # every frame
    jitter = {"brightness": [0.5, 1.5], "contrast": [0.5, 1.5]}
    per_run = _recipe(
        tmp_path, data={**run.data.model_dump(), "augment": {**jitter, "redraw": "per_run"}}
    )
    a, b = _augment(clip, per_run, 3, 0), _augment(clip, per_run, 3, 2)
    assert torch.equal(a, b)  # per_run: the epoch does not change the draw
    assert not torch.equal(a, _augment(clip, per_run, 4, 0))  # another row, another draw
    per_epoch = _recipe(tmp_path, data={**run.data.model_dump(), "augment": jitter})  # default
    assert not torch.equal(_augment(clip, per_epoch, 3, 0), _augment(clip, per_epoch, 3, 1))
    same = torch.stack([clip[0], clip[0]])  # one draw per clip: equal frames stay equal
    out = _augment(same, per_run, 3, 0)
    assert out.shape == same.shape and out.dtype == torch.uint8 and torch.equal(out[0], out[1])


def test_recipe_transforms_are_drawn_from_the_seed_row_and_epoch(tmp_path: Path) -> None:
    clip = torch.arange(2 * 3 * 8 * 8, dtype=torch.uint8).reshape(2, 3, 8, 8)
    data = _recipe(tmp_path).data.model_dump()
    crop = [{"name": "RandomCrop", "args": {"size": 4}}]
    run = _recipe(tmp_path, data={**data, "augment": {"transforms": crop}})
    torch.manual_seed(0)
    a = _augment(clip, run, row=3, epoch=0)
    torch.manual_seed(1)  # the global state does not change the draw, and is restored
    state = torch.get_rng_state()
    assert torch.equal(a, _augment(clip, run, row=3, epoch=0))
    assert torch.equal(torch.get_rng_state(), state)
    assert a.shape == (2, 3, 4, 4) and torch.equal(a[0] + 192, a[1])  # one crop for the clip
    rows = {_augment(clip, run, row=r, epoch=0)[0, 0, 0, 0].item() for r in range(20)}
    assert len(rows) > 1  # another row, another crop
    for bad, match in [({"name": "Lambda", "args": {}}, "not a torchvision v2"),
                       ({"name": "os", "args": {}}, "not a torchvision v2"),
                       ({"name": "FiveCrop", "args": {"size": 4}}, "several images"),
                       ({"name": "ToPILImage", "args": {}}, "cannot be applied"),
                       ({"name": "RandomCrop", "args": {"sise": 4}}, "RandomCrop")]:  # fmt: skip
        recipe = _recipe(tmp_path, data={**data, "augment": {"transforms": [bad]}})
        with pytest.raises(TrainingError, match=match):
            train(recipe, tmp_path / "run", data=_clips(8), val_data=_clips(4), device="cpu")


def test_ids_files_select_rows(tmp_path: Path) -> None:
    rows = _clips(6)
    ids = tmp_path / "val.txt"
    ids.write_text("clip/4\n\nclip/1\n", encoding="utf-8")
    picked = select_ids(rows, "path", ids)
    assert picked["path"] == ["clip/1", "clip/4"]  # the order of the rows
    ids.write_text("clip/1\nclip/99\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="not in the data"):
        select_ids(rows, "path", ids)
    ids.write_text("clip/1\nclip/1\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="more than once"):
        select_ids(rows, "path", ids)
    with pytest.raises(TrainingError, match="no column"):
        select_ids(rows, "name", ids)


def test_recipes_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="steps or epochs"):
        _recipe(tmp_path, steps=10)
    data = _recipe(tmp_path).data.model_dump()
    with pytest.raises(ValueError, match="select needs"):
        _recipe(tmp_path, data={**data, "val": []})
    with pytest.raises(ValueError, match="ctc loss"):
        _recipe(tmp_path, loss={"type": "ctc", "logits": "cls:logits"})
    with pytest.raises(ValueError, match=r"data\.id"):
        split = {"dataset": "toy/Clips@v1", "split": "train", "ids": "val.txt"}
        _recipe(tmp_path, data={**data, "val": [split]})
    with pytest.raises(ValueError, match="low <= high"):
        _recipe(tmp_path, data={**data, "augment": {"brightness": [1.2, 0.8]}})
    with pytest.raises(ValueError, match="each seed once"):
        _recipe(tmp_path, seeds=[1, 1])


def test_seeds_run_into_one_folder_each(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, epochs=1, seeds=[1, 2])
    out = train(recipe, tmp_path / "sweep", data=_clips(8), val_data=_clips(4, 100), device="cpu")
    assert sorted(p.name for p in out.iterdir()) == ["seed-1", "seed-2"]
    saved = json.loads((out / "seed-2" / "recipe.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 2 and saved["seeds"] is None
    a, b = _weights(out / "seed-1" / "model"), _weights(out / "seed-2" / "model")
    assert any(not torch.equal(a[k], b[k]) for k in a)


@register_node("videotraintest.Level@1")
class Level(Node):
    """`classes` scores from the mean level of a clip: a value with one class, classes with
    more."""

    inputs: ClassVar[dict[str, Port]] = {"video": Tensor("B", "N", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "K"),
        "label": Tensor("B", dtype="int64", semantic="cls.label"),
    }
    sizes: ClassVar[dict[str, str]] = {"K": "classes"}

    def __init__(self, classes: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        level = inputs["video"].float().mean(dim=(1, 2, 3, 4)) / 255
        logits = self.linear(level[:, None])
        return {"logits": logits, "label": logits.argmax(-1)}


@pytest.mark.parametrize(
    ("classes", "loss", "metric", "keys"),
    [(3, "cross_entropy", "f1_macro", {"accuracy", "balanced_accuracy", "f1_macro"}),
     (1, "l1", "mae", {"mae"}),
     (1, "mse", "mae", {"mae"})],
)  # fmt: skip
def test_validation_of_more_classes_and_of_values(
    tmp_path: Path, classes: int, loss: str, metric: str, keys: set[str]
) -> None:
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"]["cls"] = {"type": "videotraintest.Level@1", "args": {"classes": classes},
                             "inputs": {"video": "sample:video"}}  # fmt: skip
    (tmp_path / "level.json").write_text(json.dumps(graph), encoding="utf-8")
    select = {"metric": metric}  # mae is minimized by default
    recipe = _recipe(tmp_path, model=str(tmp_path / "level.json"), epochs=2, select=select,
                     loss={"type": loss, "logits": "cls:logits"})  # fmt: skip
    out = tmp_path / "run"
    train(recipe, out, data=_clips(8), val_data=_clips(4, 100), device="cpu")
    scores = _lines(out / "val.jsonl")
    assert [set(r) - {"epoch", "step", "n"} for r in scores] == [keys, keys]
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert record["selected"]["epoch"] in (1, 2)


def test_multiclass_metrics_and_recipes_that_mix_losses_and_metrics(tmp_path: Path) -> None:
    from tysirai.eval.metrics.classification import multiclass_metrics

    scores = multiclass_metrics(np.array([0, 1, 2, 2]), np.array([0, 2, 2, 1]))
    assert scores == {"accuracy": 0.5, "f1_macro": pytest.approx((1 + 0 + 0.5) / 3)}
    with pytest.raises(ValueError, match="does not fit a cross_entropy loss"):
        _recipe(tmp_path, select={"metric": "mae", "mode": "min"})
    with pytest.raises(ValueError, match="does not fit a l1 loss"):
        _recipe(tmp_path, loss={"type": "l1", "logits": "cls:logits"})  # select is f1
    assert _recipe(tmp_path, loss={"type": "l1", "logits": "cls:logits"},
                   select={"metric": "mae"}).select.mode == "min"  # fmt: skip
    two = _recipe(tmp_path, select={"metric": "f1_macro"})  # the test head has two classes
    with pytest.raises(TrainingError, match="'f1_macro' is not a score of this model"):
        train(two, tmp_path / "run", data=_clips(8), val_data=_clips(4, 100), device="cpu")
    with pytest.raises(ValueError, match="not with a ctc loss"):
        _recipe(tmp_path, loss={"type": "ctc", "logits": "cls:logits"}, select=None)


def test_a_resume_refuses_changed_ids_files(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    clips = {"train": _clips(8), "val": _clips(4, 100)}

    def data(splits: Any, recipe: Any, lists: dict[str, bytes]) -> Any:
        return clips[splits[0].ids[:-4]]

    monkeypatch.setattr(trainer_module, "_data", data)
    for name in clips:
        Path(f"{name}.txt").write_text("clip/1\n", encoding="utf-8")
    data = _recipe(tmp_path).data.model_dump()
    split = {"dataset": "toy/Clips@v1", "split": "train"}
    data.update(train=[{**split, "ids": "train.txt"}], val=[{**split, "ids": "val.txt"}], id="path")
    recipe = _recipe(tmp_path, data=data, epochs=1)
    out = tmp_path / "run"
    train(recipe, out, device="cpu", stop_after=1)
    hashes = json.loads((out / "ids.json").read_text(encoding="utf-8"))
    assert sorted(hashes) == ["train.txt", "val.txt"]
    Path("val.txt").write_text("clip/2\n", encoding="utf-8")
    with pytest.raises(TrainingError, match=r"ids files changed.*val\.txt"):
        train(recipe, out, device="cpu", resume=True)
    Path("val.txt").write_text("clip/1\n", encoding="utf-8")
    train(recipe, out, device="cpu", resume=True)
    assert json.loads((out / "train.json").read_text(encoding="utf-8"))["ids"] == hashes
    record = json.loads((out / "model" / "training.json").read_text(encoding="utf-8"))
    assert record["data"] == [{**split, "ids": hashes["train.txt"]}]  # for the leak check
    assert record["init"] == "scratch"
    chosen = recipe.data.val[0]
    val = {"dataset": chosen.dataset, "split": chosen.split, "ids": hashes["val.txt"]}
    assert record["selected_on"] == ([val] if recipe.select else [])


def test_an_undefined_score_is_written_as_null(tmp_path: Path, monkeypatch: Any) -> None:
    values = iter([float("nan"), 0.5])
    monkeypatch.setattr(trainer_module, "_validate", lambda *args: {"n": 4, "mae": next(values)})
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"]["cls"] = {"type": "videotraintest.Level@1", "args": {"classes": 1},
                             "inputs": {"video": "sample:video"}}  # fmt: skip
    (tmp_path / "level.json").write_text(json.dumps(graph), encoding="utf-8")
    loss = {"type": "l1", "logits": "cls:logits"}
    recipe = _recipe(
        tmp_path, model=str(tmp_path / "level.json"), epochs=2, select={"metric": "mae"}, loss=loss
    )
    out = tmp_path / "run"
    train(recipe, out, data=_clips(8), val_data=_clips(4, 100), device="cpu")

    def strict(token: str) -> None:
        raise AssertionError(f"{token} is not JSON")

    lines = (out / "val.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line, parse_constant=strict) for line in lines]
    assert [r["mae"] for r in rows] == [None, 0.5]
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert record["selected"]["epoch"] == 2


def test_a_recipe_file_reads_its_graph_and_ids_files_next_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / "pack"
    (pack / "graphs").mkdir(parents=True)
    (pack / "splits").mkdir()
    (pack / "graphs" / "g.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    (pack / "splits" / "val.txt").write_bytes(b"clip/1\n")
    data = _recipe(tmp_path).model_dump(mode="json", exclude_none=True)
    data["model"] = "./graphs/g.json"
    data["data"]["id"] = "path"
    data["data"]["val"] = [{"dataset": "toy/Clips@v1", "split": "train", "ids": "splits/val.txt"}]
    (pack / "recipe.json").write_text(json.dumps(data), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    recipe = Recipe.load(Path("pack/recipe.json"))  # a relative path, then another folder
    monkeypatch.chdir(elsewhere)  # the files are found next to the recipe, not here
    pack = pack.resolve()
    assert recipe.file("./graphs/g.json") == pack / "graphs" / "g.json"
    assert recipe.file("graphs/g.json") == pack / "graphs" / "g.json"  # an ids-like name
    (pack / "owner").mkdir()
    (pack / "owner" / "m.json").write_text("{}", encoding="utf-8")
    hosted = recipe.model_copy(update={"model": "owner/m.json"})  # may be a hosted name
    assert hosted.file("owner/m.json") == Path("owner/m.json")
    assert recipe.file("missing.json") == Path("missing.json")  # else as given
    (pack / "x@v1.json").write_text("{}", encoding="utf-8")  # a hosted name is never a file
    assert recipe.file("x@v1.json") == Path("x@v1.json")
    (elsewhere / "splits").mkdir()  # a file of the current folder still comes first
    (elsewhere / "splits" / "val.txt").write_bytes(b"clip/2\n")
    assert recipe.file("splits/val.txt") == Path("splits/val.txt")
    (elsewhere / "splits" / "val.txt").unlink()
    one = recipe.model_copy(update={"seed": 43, "seeds": None})  # one run of `seeds`
    assert one.file("splits/val.txt") == pack / "splits" / "val.txt"
    _, blob = trainer_module._model(one, trust_code=False)
    assert blob is not None  # built from the graph file next to the recipe
    assert trainer_module._read_ids(one, data=object(), val_data=None) == {
        "splits/val.txt": b"clip/1\n"
    }


def test_init_from_a_checkpoint_loads_the_mapped_tensors_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import ValidationError
    from safetensors.torch import save_file

    from tysirai.hosts import pinned

    weight = torch.tensor([[3.0], [-3.0]])
    checkpoint = tmp_path / "pretrained.safetensors"
    save_file({"encoder.fc.weight": weight, "classifier.weight": torch.zeros(5, 1)}, checkpoint)
    asked: list[tuple[str, str]] = []

    def fetch(url: str, sha256: str) -> Path:
        asked.append((url, sha256))
        return checkpoint

    monkeypatch.setattr(pinned, "fetch_url", fetch)
    source = {"url": "https://example.org/pretrained.safetensors", "sha256": "a" * 64}
    rules = [
        {"drop": {"match": "classifier\\..*"}},
        {"rename": {"match": "encoder\\.fc\\.(.*)", "to": "nodes.cls.linear.\\1"}},
    ]
    recipe = _recipe(tmp_path, init={"from": source, "map": {"rules": rules}})
    model, _ = trainer_module._model(recipe, trust_code=False)
    scratch, _ = trainer_module._model(_recipe(tmp_path), trust_code=False)  # the same seed
    state, drawn = model.executor.state_dict(), scratch.executor.state_dict()
    assert asked == [(source["url"], source["sha256"])]
    assert state["nodes.cls.linear.weight"].equal(weight)  # from the checkpoint
    assert state["nodes.cls.linear.bias"].equal(drawn["nodes.cls.linear.bias"])  # from the seed
    assert recipe.model_dump(by_alias=True)["init"]["from"]["url"] == source["url"]

    unknown = [{"rename": {"match": "encoder\\.fc\\.(.*)", "to": "nodes.head.\\1"}}]
    with pytest.raises(TrainingError, match="does not have"):
        trainer_module._model(
            _recipe(tmp_path, init={"from": source, "map": {"rules": unknown}}), False
        )
    shape = [{"drop": {"match": "encoder\\..*"}},
             {"rename": {"match": "classifier\\.(.*)", "to": "nodes.cls.linear.\\1"}}]  # fmt: skip
    with pytest.raises(TrainingError, match="shape"):
        trainer_module._model(
            _recipe(tmp_path, init={"from": source, "map": {"rules": shape}}), False
        )
    cover = {"from": source, "map": {"rules": rules}}
    with pytest.raises(TrainingError, match="does not give 1 weights of 'cls'"):
        trainer_module._model(_recipe(tmp_path, init={**cover, "cover": ["cls"]}), False)
    with pytest.raises(TrainingError, match="no node 'nope'"):
        trainer_module._model(_recipe(tmp_path, init={**cover, "cover": ["nope"]}), False)
    assert model.init_drawn == {"cls": 1}  # the bias, drawn from the seed
    out = tmp_path / "run"  # stopped, then resumed from its checkpoint
    train(recipe, out, data=_clips(12), val_data=_clips(8, 100), device="cpu", stop_after=2)
    fetched = len(asked)
    train(recipe, out, data=_clips(12), val_data=_clips(8, 100), device="cpu", resume=True)
    assert len(asked) == fetched  # its checkpoint has the weights: no fetch
    assert '"from"' in (out / "recipe.json").read_text(encoding="utf-8")
    assert json.loads((out / "train.json").read_text(encoding="utf-8"))["init_drawn"] == {"cls": 1}
    at = "https://example.org/releases/model@v1/w.safetensors"  # an @ in the path is allowed
    assert _recipe(
        tmp_path, init={"from": {"url": at, "sha256": "a" * 64}, "map": {"rules": rules}}
    )
    saved = recipe.model_dump(mode="json", by_alias=True)  # as recipe.json
    assert "from" in saved["init"] and Recipe.model_validate(saved) == recipe
    old = {**saved, "init": {**saved["init"], "from_": saved["init"]["from"]}}
    del old["init"]["from"]
    assert Recipe.model_validate(old) == recipe  # written before the alias was kept

    renamed = json.loads(json.dumps(GRAPH).replace('"cls', '"training'))  # key training_node
    (tmp_path / "renamed.json").write_text(json.dumps(renamed), encoding="utf-8")
    to_key = [
        {"drop": {"match": "classifier\\..*"}},
        {"rename": {"match": "encoder\\.fc\\.(.*)", "to": "nodes.training_node.linear.\\1"}},
    ]
    for nodes in ([], ["training"]):
        start = {"from": source, "map": {"rules": to_key}, "cover": nodes}
        one = _recipe(tmp_path, init=start)
        one = one.model_copy(update={"model": str(tmp_path / "renamed.json")})
        one.loss.logits = "training:logits"
        if nodes:
            with pytest.raises(TrainingError, match="does not give 1 weights of 'training'"):
                trainer_module._model(one, False)
        else:
            assert trainer_module._model(one, False)[0].init_drawn == {"training": 1}
    with pytest.raises(ValidationError, match="hub or url"):
        _recipe(tmp_path, init={"from": {"sha256": "a" * 64}, "map": {"rules": rules}})
    with pytest.raises(ValidationError, match="rules"):
        _recipe(tmp_path, init={"from": source, "map": {"rules": [{"spin": {}}]}})


def test_fetch_url_takes_https_and_checks_the_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from tysirai.hosts import pinned

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="https"):
        pinned.fetch_url("http://example.org/w.pth", "a" * 64)

    class Response(io.BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

    with pytest.raises(ValueError, match="no query"):
        pinned.fetch_url("https://example.org/w.pth?token=secret", "a" * 64)
    with pytest.raises(urllib.error.HTTPError, match="non-https"):  # a redirect to http
        pinned._HttpsOnly().redirect_request(None, None, 302, "", {}, "http://example.org/w.pth")

    body = io.BytesIO(b"x" * 2**20)  # the stdlib reads a redirect body whole: close it first
    req = urllib.request.Request("https://example.org/a.pth")
    pinned._HttpsOnly().redirect_request(req, body, 302, "", {}, "https://example.org/b.pth")
    assert body.closed

    class Opener:
        def open(self, url: str, timeout: float) -> Response:
            return Response(b"w")

    monkeypatch.setattr(pinned.urllib.request, "build_opener", lambda *handlers: Opener())
    monkeypatch.setattr(pinned, "_MAX_URL_BYTES", 0)
    with pytest.raises(ValueError, match="larger than"):
        pinned.fetch_url("https://example.org/w.pth", "a" * 64)
    monkeypatch.setattr(pinned, "_MAX_URL_BYTES", 2**20)
    with pytest.raises(ValueError, match="does not match"):
        pinned.fetch_url("https://example.org/w.pth", "a" * 64)
    good = hashlib.sha256(b"w").hexdigest()
    path = pinned.fetch_url("https://example.org/w.pth", good)
    assert path.read_bytes() == b"w" and path.name == "w.pth"
    assert pinned.fetch_url("https://example.org/w.pth", good) == path  # from the cache


@pytest.fixture
def converted(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One item for each frame of a clip turned into pixels."""
    from tysirai.data import video

    seen: list[int] = []
    real = video._rgb

    def counted(frame: Any) -> Any:
        seen.append(1)
        return real(frame)

    monkeypatch.setattr(video, "_rgb", counted)
    return seen


def test_training_reads_the_frames_that_the_graph_keeps(
    tmp_path: Path, converted: list[int]
) -> None:
    from tysirai.core.graph import Graph

    rows, val = _clips(12), _clips(8, 100)  # 3 to 6 frames each; the graph keeps 4
    recipe = _recipe(tmp_path, epochs=2)
    few = train(recipe, tmp_path / "few", data=rows, val_data=val, device="cpu")
    kept = len(converted)
    converted.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Graph, "frames_kept", lambda self, name: None)  # every frame, as before
        whole = train(recipe, tmp_path / "whole", data=rows, val_data=val, device="cpu")
    assert 0 < kept < len(converted)
    for name in ("log.jsonl", "val.jsonl"):
        assert _lines(tmp_path / "few" / name) == _lines(tmp_path / "whole" / name)
    wa, wb = _weights(few), _weights(whole)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_a_transform_that_draws_for_each_frame_still_gets_every_frame(tmp_path: Path) -> None:
    pytest.importorskip("torchvision", "0.24")  # before it, GaussianNoise refuses uint8
    data = _recipe(tmp_path).data.model_dump()
    noise = {"transforms": [{"name": "GaussianNoise", "args": {}}]}
    recipe = _recipe(tmp_path, data={**data, "augment": noise})
    model = GraphModel(GRAPH)
    clips = _clips(4)[:]["video"]  # 3, 4, 5 and 6 frames
    plain = trainer_module._images(clips, recipe, model, "video")  # validation: no draw
    assert [len(c) for c in plain] == [3, 4, 4, 4]
    augmented = trainer_module._images(clips, recipe, model, "video", rows=[0, 1, 2, 3])
    assert [len(c) for c in augmented] == [3, 4, 5, 6]


def test_evaluation_reads_the_frames_that_the_graph_keeps(converted: list[int]) -> None:
    from tysirai.data.video import decode_video
    from tysirai.eval.evaluator import _media

    clips = _clips(4)[:]["video"]
    model = GraphModel(GRAPH)
    few = _media(model.graph, "video", clips)
    assert [len(c) for c in few] == [3, 4, 4, 4] and len(converted) == 15
    sample = model.executor.node("sample")
    whole = [decode_video(c) for c in clips]
    assert torch.equal(sample(video=few)["video"], sample(video=whole)["video"])
