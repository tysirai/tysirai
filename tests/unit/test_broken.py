"""The error for a sample whose file cannot be read names the sample (#1061)."""

from __future__ import annotations

import io
import json
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

datasets = pytest.importorskip("datasets")

from PIL import Image  # noqa: E402
from test_listed_cards import FILES, catalog, make_card, photos  # noqa: E402, F401  (fixtures)

import tysirai  # noqa: E402
from tysirai import service  # noqa: E402
from tysirai.catalog.derived import Derived  # noqa: E402
from tysirai.data.broken import BrokenSampleError, Place, raise_named  # noqa: E402
from tysirai.data.derive import derive  # noqa: E402
from tysirai.data.images import ImageDepthError  # noqa: E402
from tysirai.data.photos import DamagedImageWarning, joined  # noqa: E402
from tysirai.eval import evaluator  # noqa: E402

HERE = Place("lab/Toy@v1 test")


def png(cut: bool = False) -> bytes:
    buffer = io.BytesIO()
    Image.effect_noise((32, 32), 50).convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()[: 900 if cut else None]


def rows(kind: str, good: bytes, bad: bytes) -> Any:
    """Four samples with a media column; the third one is broken."""
    plain = {"bytes": datasets.Value("binary"), "path": datasets.Value("string")}
    # `datasets` needs torchcodec to write an audio column: the same value without its type
    kinds = {"image": datasets.Image(), "video": datasets.Video(decode=False), "audio": plain}
    values = [{"bytes": bad if i == 2 else good, "path": None} for i in range(4)]
    data = {"sample_id": [f"test/{i}" for i in range(4)], "x": values}
    features = datasets.Features({"sample_id": datasets.Value("string"), "x": kinds[kind]})
    return datasets.Dataset.from_dict(data, features=features)


def cut_file(folder: Path) -> str:
    """Damage the second image of the toy dataset, after its split was opened."""
    name = sorted(FILES)[1]
    file = folder / "data/toy" / name
    file.write_bytes(file.read_bytes()[:50])
    return name


@pytest.mark.parametrize("workers", [0, 2])
def test_a_split_names_the_sample(photos: Path, tmp_path: Path, workers: int) -> None:  # noqa: F811
    make_card(photos, names="readable")
    service.data_scan([tmp_path / "data"])
    split = tysirai.open_dataset("lab/Toy@v2").split("all", fields=["image"])
    name = cut_file(tmp_path)
    row = split.ids.index(name)
    loader = torch.utils.data.DataLoader(split, batch_size=None, num_workers=workers)
    with pytest.raises(BrokenSampleError) as err:
        list(loader)
    assert f"lab/Toy@v2 all, sample {name}: cannot be read" in str(err.value)
    if not workers:
        assert isinstance(err.value.__cause__, OSError)
        for read in (lambda: split[row], lambda: split[row - len(split)], lambda: split[0:6]):
            with pytest.raises(BrokenSampleError, match="cannot be read"):
                read()
        for outside in (len(split), -len(split) - 1):
            with pytest.raises(IndexError):
                split[outside]


def test_a_hidden_name_is_not_written(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    split = tysirai.open_dataset("lab/Toy@v2").split("all", fields=["image"])
    name = cut_file(tmp_path)
    with pytest.raises(BrokenSampleError) as err:
        list(split)
    assert f"lab/Toy@v2 all, row {split.ids.index(name)}: cannot be read (" in str(err.value)
    assert Path(name).stem not in "".join(traceback.format_exception(err.value))
    assert isinstance(err.value.__context__, Exception)  # still there for a debugger


def test_the_warning_for_a_cut_photo_has_no_hidden_name(
    photos: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    buffer = io.BytesIO()
    Image.effect_noise((64, 64), 50).convert("RGB").save(buffer, "JPEG")
    name = sorted(FILES)[1]
    file = tmp_path / "data/toy" / name

    def warned(data: Any) -> str:
        with pytest.warns(DamagedImageWarning, match="cut short") as found:
            list(data)
        return " ".join(str(w.message) for w in found if w.category is DamagedImageWarning)

    hidden = tysirai.open_dataset("lab/Toy@v2").split("all", fields=["image"])
    make_card(photos, names="readable")
    service.data_scan([tmp_path / "data"])
    readable = tysirai.open_dataset("lab/Toy@v2").split("all", fields=["image"])
    file.write_bytes(buffer.getvalue()[:1500])
    assert Path(name).stem in warned(readable)
    assert Path(name).stem not in warned(hidden)
    for parts in ([readable, hidden], [hidden, readable]):  # a hidden name wins, in any order
        both = joined([part.to_hf() for part in parts])
        assert Path(name).stem not in warned(both.shuffle(seed=1))
    gray = {"gray": Derived.model_validate({"from": "image", "apply": "image.gray@1"})}
    made = [derive(p.to_hf(), gray, p.card, "k").select_columns("gray") for p in (readable, hidden)]
    assert Path(name).stem in warned(made[0])
    for parts in (made, made[::-1]):  # the photo is the source of the field
        assert Path(name).stem not in warned(joined(parts))
    empty = datasets.Dataset.from_dict({"gray": [None]})
    for parts in ([made[1], empty], [empty, made[1]]):
        assert joined(parts).num_rows == len(made[1]) + 1


def test_the_error_of_a_16_bit_image_stays() -> None:
    depth = ImageDepthError("sample test/0 has 16 bits")
    with pytest.raises(ImageDepthError, match="test/0"):  # and not the broken sample after it
        raise_named(depth, rows("image", png(), png(cut=True)), range(4), HERE)


def test_the_training_gives_the_row_of_a_broken_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("av")
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import _filter_targets, _Parts, _validate

    recipe = Recipe.model_validate({
        "recipe": "recipe/1", "model": "graph.json",
        "data": {"train": [{"dataset": "toy/T@v1", "split": "train"}], "media": "x",
                 "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.1}, "steps": 2, "batch_size": 2,
    })  # fmt: skip
    # without the ids, as for a card with hidden names, the row is all that the error can say
    clips = rows("video", b"no clip", b"no clip").remove_columns("sample_id")
    clips = clips.add_column("label", ["a", "b", "c", "d"])
    graph = SimpleNamespace(accepts_ragged=lambda _: False, frames_kept=lambda _: None)
    model: Any = SimpleNamespace(graph=graph, eval=lambda: None, train=lambda: None)
    with pytest.raises(BrokenSampleError, match="row 2: cannot be read"):
        _Parts(clips, recipe, False, None, None).read(0, [6, 7])  # draws of 4 rows
    alone = SimpleNamespace(num_processes=2, process_index=1)
    model.buffers = lambda: []
    with pytest.raises(BrokenSampleError, match="row 2: cannot be read"):
        _validate(model, clips, recipe, "images", alone)

    def decode(value: Any, kept: Any) -> torch.Tensor:
        if value["bytes"] == b"bad":
            raise ValueError("no clip")
        return torch.zeros(1, 3, 4, 4, dtype=torch.uint8)

    monkeypatch.setattr("tysirai.data.video.decode_video", decode)
    monkeypatch.setattr("tysirai.train.trainer.target_filter", lambda *_: lambda text: True)
    scores = {"values": {"head:logits": torch.zeros(1, 3, 2)}}
    model.executor = SimpleNamespace(run=lambda _: scores)
    clips = rows("video", b"good", b"bad").remove_columns("sample_id")
    clips = clips.add_column("label", ["a", "b", "c", "d"])
    with pytest.raises(BrokenSampleError, match="row 2: cannot be read"):
        _filter_targets(clips, model, recipe, "images")


def test_the_evaluation_names_a_broken_image_or_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BrokenSampleError, match=r"^lab/Toy@v1 test, sample test/2: cannot be read"):
        evaluator._read_rows(rows("image", png(), png(cut=True)), 0, 4, 4, "x", None, HERE)
    pytest.importorskip("av")
    _, clips = evaluator._read_rows(rows("video", b"?", b"no clip"), 2, 4, 2, "x", None, HERE)
    with pytest.raises(BrokenSampleError, match=r"^lab/Toy@v1 test, sample test/2: cannot be read"):
        evaluator._to_tensor(clips[0])

    def absent(*_: Any) -> None:
        raise ImportError("pip install 'tysirai[video]'")

    monkeypatch.setattr("tysirai.data.video.decode_video", absent)
    with pytest.raises(ImportError, match="pip install"):
        evaluator._to_tensor(clips[0])


def test_the_evaluation_names_a_broken_audio_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    soundfile = pytest.importorskip("soundfile")
    buffer = io.BytesIO()
    soundfile.write(buffer, [0.1] * 1600, 16000, format="WAV")
    data = rows("audio", buffer.getvalue(), buffer.getvalue()[:20])

    class Model:
        graph = SimpleNamespace(accepts_ragged=lambda name: True)

        def __call__(self, clip: list[torch.Tensor]) -> dict[str, Any]:
            return {"embedding": [wave[:4] for wave in clip]}

    protocol: Any = SimpleNamespace(inputs={"clip": "x"}, prediction="embedding")
    model: Any = Model()

    def embed(wanted: list[int]) -> Any:
        clips = [(i, "x") for i in wanted]
        return evaluator._embed_clips(
            model, protocol, clips, data, torch.device("cpu"), 4, place=HERE
        )

    assert len(embed([0, 1, 3])[0]) == 3
    with pytest.raises(BrokenSampleError, match=r"^lab/Toy@v1 test, sample test/2: cannot be read"):
        embed([0, 1, 2, 3])

    def absent(*_: Any) -> None:
        raise ImportError("pip install 'tysirai[audio]'")

    monkeypatch.setattr("tysirai.data.audio.decode_audio", absent)
    with pytest.raises(ImportError, match="pip install"):
        embed([0])


def test_an_error_that_names_the_sample_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    deep = io.BytesIO()
    Image.new("I;16", (4, 4), 40000).save(deep, "PNG")
    with pytest.raises(ImageDepthError, match=r"^test/2 is not an 8-bit image"):
        evaluator._read_rows(rows("image", png(), deep.getvalue()), 0, 4, 4, "x", None, HERE)


@pytest.mark.parametrize("workers", [0, 1])
def test_the_training_names_the_sample(tmp_path: Path, workers: int) -> None:
    pytest.importorskip("accelerate")
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import train

    graph = {
        "schema": "graph/1", "inputs": {"images": "image"},
        "nodes": {
            "prepare": {"type": "cls.ImagePreprocess@1", "args": {"resize": 4, "crop": 4},
                        "inputs": {"images": "images"}},
            "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "prepare:pixels"}},
            "head": {"type": "cls.LinearHead@1", "args": {"in_features": 48, "num_classes": 2},
                     "inputs": {"features": "flat:out"}},
        },
        "outputs": {"logits": "head:logits"},
    }  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    recipe = Recipe.model_validate({
        "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/T@v1", "split": "train"}], "media": "x",
                 "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.1}, "steps": 2, "batch_size": 4,
    })  # fmt: skip
    data = rows("image", png(), png(cut=True)).add_column("label", [0, 1, 0, 1])
    with pytest.raises(BrokenSampleError, match=r"toy/T@v1 train, sample test/2: cannot be read"):
        train(recipe, tmp_path / "run", data=data, device="cpu", workers=workers)
