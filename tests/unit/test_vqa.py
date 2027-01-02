"""Visual question answering: the metrics, the `vqa` section of a protocol, the question prompt,
the answer parser and the SLAKE reader of the medvqa pack, and runs end to end with two model
inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.eval.evaluator import evaluate
from tysirai.eval.metrics.vqa import normalize_answer, score_answers, token_recall
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.packs.medvqa import AnswerParser, parse_answer
from tysirai.runs.store import RunStore
from tysirai.vlm.prompts import QuestionPrompt

METRICS = ["exact_match", "exact_match_closed", "exact_match_open", "token_recall_open"]


def protocol(
    metrics: list[str] = METRICS,
    vqa: dict[str, Any] | None = None,
    inputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "protocol": "protocol/2",
        "name": "toy/vqa",
        "version": "v1",
        "title": "Toy VQA",
        "task": "toy/vqa",
        "inputs": inputs or {"images": "image", "questions": "question"},
        "target": "answer",
        "prediction": "text:answers",
        "preprocessing": "none",
        "metrics": metrics,
        "primary": metrics[0],
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "test", "dataset": "lab/Vqa@v1", "split": "test", "group": "all"}],
    }
    if vqa is not None:
        data["vqa"] = vqa
    return data


def test_answers_are_normalized_and_scored() -> None:
    assert normalize_answer("  Yes.\n") == "yes"
    assert normalize_answer('"Left  Lung"') == "left lung"
    assert normalize_answer("\u201cYes.\u201d") == normalize_answer("**yes**") == "yes"
    assert token_recall("The left lung, upper lobe", "left lung") == 1.0
    assert token_recall("right lung", "left lung") == 0.5
    assert token_recall("", "") == 1.0 and token_recall("x", "") == 0.0
    found = score_answers(
        ["Yes.", "no", "left lung", "the brain"],
        ["yes", "yes", "Left lung", "brain"],
        metrics=[*METRICS, "token_recall"],
    )
    assert (found.n, found.closed) == (4, 2)
    assert found.get("exact_match") == 0.5
    assert found.get("exact_match_closed") == 0.5 and found.get("exact_match_open") == 0.5
    assert found.get("token_recall_open") == 1.0
    assert found.as_dict()["open"] == 2
    # kinds from the card instead of the yes/no rule
    kinds = score_answers(["left", "no"], ["left", "no"], metrics=METRICS, kinds=["closed", "open"])
    assert kinds.closed == 1 and kinds.get("exact_match_open") == 1.0
    empty = score_answers(["a"], ["a"], metrics=METRICS)
    assert empty.get("exact_match_closed") is None
    with pytest.raises(ValueError, match="kinds"):
        score_answers(["a"], ["a"], metrics=METRICS, kinds=["maybe"])


def test_the_protocol_section() -> None:
    parsed = Protocol.parse(protocol(vqa={}))
    assert parsed.is_vqa and not parsed.text and not parsed.is_multilabel
    with pytest.raises(ProtocolError, match="need the `vqa` section"):
        Protocol.parse(protocol())
    with pytest.raises(ProtocolError, match="not mixed"):
        Protocol.parse(protocol(["exact_match", "mae"], {}))
    with pytest.raises(ProtocolError, match="only for the VQA metrics"):
        Protocol.parse(protocol(["mae"], {}, inputs={"images": "image"}))
    with pytest.raises(ProtocolError, match="go together"):
        Protocol.parse(protocol(vqa={"kind": "answer_type"}))
    with pytest.raises(ProtocolError, match="two model inputs"):
        Protocol.parse(protocol(vqa={}, inputs={"images": "image"}))
    with pytest.raises(ProtocolError, match="more than one model input"):
        Protocol.parse(protocol(["mae"], inputs={"images": "image", "questions": "question"}))
    typed = Protocol.parse(protocol(vqa={"kind": "kind", "values": {"C": "closed", "O": "open"}}))
    assert typed.score_vqa(["a", "b"], ["a", "c"], ["C", "O"]).get("exact_match_closed") == 1.0
    with pytest.raises(ProtocolError, match="not in values"):
        typed.score_vqa(["a"], ["a"], ["X"])
    assert "vqa" not in Protocol.parse(protocol(["mae"], inputs={"images": "image"})).identity()


def test_the_question_prompt_asks_each_image_its_question() -> None:
    images = [torch.zeros(3, 4, 4, dtype=torch.uint8), torch.zeros(3, 6, 2, dtype=torch.uint8)]
    node = QuestionPrompt(text="Answer briefly.", system="You are a radiologist.")
    chat = node(images=images, questions=[" Is it normal? ", "Which organ?"])["chat"]
    assert [m["role"] for m in chat[0]] == ["system", "user"]
    image, text = chat[1][1]["content"]
    assert image["image"].size == (2, 6) and text["text"] == "Which organ?\nAnswer briefly."
    plain = QuestionPrompt()(images=images[:1], questions=["Is it normal?"])["chat"]
    assert plain[0][0]["content"][1]["text"] == "Is it normal?"
    with pytest.raises(ValueError, match="2 images for 1 questions"):
        node(images=images, questions=["a"])
    with pytest.raises(ValueError, match="empty"):
        node(images=images[:1], questions=["  "])
    with pytest.raises(ValueError, match="empty"):
        QuestionPrompt(text=" ")


def test_the_answer_parser_keeps_the_first_line() -> None:
    assert parse_answer("  Left lung \n") == ("Left lung", True)
    assert parse_answer("\nYes.\nThe image shows...") == ("Yes.", False)
    assert parse_answer("") == ("", False)
    out = AnswerParser()(text=["yes", "a\nb"])
    assert out["answers"] == ["yes", "a"] and out["clean"].tolist() == [True, False]


@register_node("vqatest.Reader@1")
class Reader(Node):
    """Answers `red` or `green` when asked for the colour, else yes when the image is red."""

    inputs: ClassVar[dict[str, Port]] = {
        "images": Tensor("B", 3, "H", "W", dtype="uint8"),
        "questions": Text("B", semantic="text"),
    }
    outputs: ClassVar[dict[str, Port]] = {"answers": Text("B", semantic="text")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        answers = []
        for image, question in zip(inputs["images"], inputs["questions"], strict=True):
            red = bool(image[0].float().mean() > 128)
            if "colour" in question:
                answers.append("Red." if red else "green")
            else:
                answers.append("Yes" if red else "no")
        return {"answers": answers}


# colour, size, question, answer: the model is wrong on the last question
ROWS = [
    ((200, 0, 0), (8, 8), "is it red?", "yes"),
    ((0, 200, 0), (6, 10), "is it red?", "no"),
    ((200, 0, 0), (8, 8), "which colour?", "red"),
    ((0, 200, 0), (4, 4), "which colour?", "dark green"),
]


def small_vqa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The catalog of `lab/Vqa@v1` with the questions of `ROWS`, and its scanned copy."""
    datasets = pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Vqa"
    (copy / "data").mkdir(parents=True)
    table = datasets.Dataset.from_dict(
        {
            "img": [image.new("RGB", size, color=c) for c, size, _, _ in ROWS],
            "q": [q for *_, q, _ in ROWS],
            "a": [a for *_, a in ROWS],
        }
    ).cast_column("img", datasets.Image())
    rel = "data/test.parquet"
    table.to_parquet(str(copy / rel))
    card = DatasetCard.parse(
        {
            "name": "lab/Vqa",
            "version": "v1",
            "title": "Vqa",
            "tasks": ["toy/vqa"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-15",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"image": "image", "question": "text"}},
            "layers": {"answer": {"type": "text.answer", "scheme": "a short answer"}},
            "splits": {"test": {"size": len(ROWS)}},
            "variants": {
                "parquet": {
                    "format": "parquet",
                    "columns": {"image": "img", "question": "q", "answer": "a"},
                    "splits": {"test": [rel]},
                    "files": {rel: sha256_file(copy / rel)},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Vqa")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    return catalog


def test_a_vqa_protocol_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = small_vqa(tmp_path, monkeypatch)
    card = DatasetCard.load(catalog / "Vqa")
    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/vqa",
            "inputs": {"images": "image", "questions": "text"},
            "nodes": {
                "m": {
                    "type": "vqatest.Reader@1",
                    "inputs": {"images": "images", "questions": "questions"},
                }
            },
            "outputs": {"text:answers": "m:answers"},
        }
    )
    spec = Protocol.parse(protocol([*METRICS, "token_recall"], {}))
    run = evaluate(
        model, spec, device="cpu", batch_size=3, store=RunStore(tmp_path / "runs"),
        catalogs=[catalog],
    )  # fmt: skip
    scores = run.metrics["datasets"]["test"]
    assert (scores["n"], scores["closed"], scores["open"]) == (4, 2, 2)
    assert scores["exact_match"] == 0.75 and scores["exact_match_closed"] == 1.0
    assert scores["exact_match_open"] == 0.5 and scores["token_recall_open"] == 0.75
    assert run.metrics["averages"]["all"]["exact_match"] == 0.75
    lines = (run.path / "predictions" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[2]) == {"sample_id": "test/2", "prediction": "Red.", "label": "red"}

    # the board: the value of each question; the open part leaves the closed questions out
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardSpec, PublishedModel, build_board

    files = {"config.json": "a" * 64}
    card_of_model = ModelCard.parse(
        {
            "name": "lab/reader",
            "version": "v1",
            "kind": "hosted",
            "task": "toy/vqa",
            "interface": {"inputs": {"images": "image", "questions": "text"}},
            "lineage": {"paper": "[CITATION NEEDED]", "original_code": "https://example.org"},
            "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        }
    )
    model.loaded_from = "lab/reader@v1"
    model.provenance = {"name": "lab/reader@v1", "host": "fs", "revision": "r1", "files": files}
    store = RunStore(tmp_path / "board-runs")
    evaluate(model, spec, device="cpu", store=store, catalogs=[catalog])
    for metric, want in (("exact_match", 0.75), ("exact_match_open", 0.5)):
        board = BoardSpec.parse(
            {
                "name": "toy-vqa",
                "title": "Toy VQA",
                "protocol": "toy/vqa@v1",
                "primary": {"metric": metric},
                "models": ["lab/reader@v1"],
                "statistics": {"resamples": 200},
            }
        )
        report = build_board(
            board,
            [store],
            tmp_path / f"board-{metric}",
            models=lambda name: PublishedModel(card_of_model, dict(files), "r1"),
            protocol=spec,
            cards=lambda ref: card,
        )
        (row,) = report.rows
        assert row["primary"] == want and row["rank_group"] == 1
        low, high = row["ci"]
        assert 0.0 <= low <= want <= high <= 1.0
    # rows are paired by id, label and kind: another label under the same id is another question
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build

    def keys(label: str) -> list[str]:
        records = [{"sample_id": "test/0", "prediction": "yes", "label": label}]
        runs: Any = {"p": SimpleNamespace(predictions=lambda name: records, id="r")}
        where: Any = {"test": SimpleNamespace(ref="p", protocol=spec)}
        ids, _ = build._per_sample(
            "m", runs, where, ["test"], {"test": 1.0}, "exact_match", float(label == "yes")
        )
        return ids[0]

    assert keys("yes") != keys("no")

    # and every run must have read the same data: another variant or file is refused
    def run(rid: str, variant: str) -> Any:
        record = {"identity": {"data": [{"name": "test", "variant": variant, "files": []}]}}
        return SimpleNamespace(id=rid, record=record)

    parts: Any = [SimpleNamespace(ref="p", protocol=spec)]
    same: Any = [("a", None, {"p": run("r1", "v")}), ("b", None, {"p": run("r2", "v")})]
    assert build._different_data(same, parts) == []
    other: Any = [same[0], ("b", None, {"p": run("r2", "w")})]
    (problem,) = build._different_data(other, parts)
    assert problem.startswith("b: run r2 read other data than run r1 of a")
    scored = score_answers(["yes", "red"], ["yes", "red"], metrics=["exact_match_open"])
    closed, opened = scored.samples["exact_match_open"]
    assert closed != closed and opened == 1.0  # NaN for the closed question


@register_node("vqatest.OneString@1")
class OneString(Node):
    """Gives one string for the whole batch: not one answer per question."""

    inputs: ClassVar[dict[str, Port]] = Reader.inputs
    outputs: ClassVar[dict[str, Port]] = Reader.outputs
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"answers": "no"}


def test_one_string_for_a_batch_is_refused() -> None:
    from tysirai.eval.evaluator import EvaluationError, _predict_answers

    image = pytest.importorskip("PIL.Image")
    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/vqa",
            "inputs": {"images": "image", "questions": "text"},
            "nodes": {
                "m": {
                    "type": "vqatest.OneString@1",
                    "inputs": {"images": "images", "questions": "questions"},
                }
            },
            "outputs": {"text:answers": "m:answers"},
        }
    )
    card: Any = type("Card", (), {"media": {"image": "image", "question": "text"}})
    rows = {
        "sample_id": ["a", "b"],
        "image": [image.new("RGB", (4, 4))] * 2,
        "question": ["x", "y"],
    }
    spec = Protocol.parse(protocol(vqa={}))
    with pytest.raises(EvaluationError, match="not one string per question"):
        _predict_answers(model, spec, card, rows, torch.device("cpu"))


SLAKE = [  # image, question, answer, answer type, language
    ("a", "is it red?", "yes", "CLOSED", "en"),
    ("a", "它是红色的吗?", "是", "CLOSED", "zh"),
    ("b", "which colour?", "green", "OPEN", "en"),
    ("b", "is it red?", "No", "CLOSED", "en"),
]


def slake_card(copy: Path, size: int = 3) -> DatasetCard:
    rels = ["test.json", "imgs/a/source.jpg", "imgs/b/source.jpg"]
    columns = ["image", "question", "answer", "answer_type", "content_type", "qid"]
    return DatasetCard.parse(
        {
            "name": "lab/Slake",
            "version": "v1",
            "title": "Slake",
            "tasks": ["toy/vqa"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-15",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"image": "image", "question": "text"}},
            "layers": {name: {"type": "text.labels", "scheme": name} for name in columns[2:]},
            "splits": {"test": {"size": size}},
            "variants": {
                "release": {
                    "format": "records",
                    "labels": "medvqa.slake",
                    "columns": {name: name for name in columns},
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )


def test_a_records_copy_of_slake_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    from tysirai.data.loaders import DataNotFoundError, load_dataset

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Slake"
    for name, colour, size in (("a", (200, 0, 0), (8, 6)), ("b", (0, 200, 0), (5, 5))):
        (copy / "imgs" / name).mkdir(parents=True)
        image.new("RGB", size, color=colour).save(copy / "imgs" / name / "source.jpg")
    records = [
        {"img_name": f"{i}/source.jpg", "question": q, "answer": a, "answer_type": t,
         "q_lang": lang, "content_type": "Color", "qid": n}
        for n, (i, q, a, t, lang) in enumerate(SLAKE)
    ]  # fmt: skip
    (copy / "test.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    catalog = tmp_path / "catalog"
    card = slake_card(copy)
    card.save(catalog / "Slake")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())

    data = load_dataset("lab/Slake@v1", "test", catalogs=[catalog])
    assert data["sample_id"] == ["test/0", "test/1", "test/2"]  # the English questions only
    assert data["question"] == ["is it red?", "which colour?", "is it red?"]
    assert data["qid"] == [0, 2, 3] and data[1]["image"].size == (5, 5)

    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/vqa",
            "inputs": {"images": "image", "questions": "text"},
            "nodes": {
                "m": {
                    "type": "vqatest.Reader@1",
                    "inputs": {"images": "images", "questions": "questions"},
                }
            },
            "outputs": {"text:answers": "m:answers"},
        }
    )
    spec = protocol(vqa={"kind": "answer_type", "values": {"CLOSED": "closed", "OPEN": "open"}})
    spec["datasets"][0]["dataset"] = "lab/Slake@v1"
    run = evaluate(
        model, Protocol.parse(spec), device="cpu", store=RunStore(tmp_path / "runs"),
        catalogs=[catalog],
    )  # fmt: skip
    scores = run.metrics["datasets"]["test"]
    assert (scores["closed"], scores["open"]) == (2, 1)
    assert scores["exact_match_closed"] == 1.0 and scores["exact_match_open"] == 1.0

    wrong = slake_card(copy, size=4)  # the card counts a question the reader does not give
    wrong.save(catalog / "Slake")
    with pytest.raises(DataNotFoundError, match="gives 3 rows"):
        load_dataset("lab/Slake@v1", "test", catalogs=[catalog])


def test_a_fidelity_set_keeps_the_questions(tmp_path: Path) -> None:
    from tysirai.models.fidelity import FidelityError, check_fidelity, make_fidelity_set

    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/vqa",
            "inputs": {"images": "image", "questions": "text"},
            "nodes": {
                "m": {
                    "type": "vqatest.Reader@1",
                    "inputs": {"images": "images", "questions": "questions"},
                }
            },
            "outputs": {"text:answers": "m:answers"},
        }
    )
    images = torch.zeros(4, 3, 4, 4, dtype=torch.uint8)
    images[:2, 0] = 255  # two red images
    questions = ["is it red?", "which colour?", "is it red?", "which colour?"]
    folder = make_fidelity_set(model, {"images": images, "questions": questions}, tmp_path / "f")
    assert json.loads((folder / "inputs.json").read_text(encoding="utf-8")) == {
        "questions": questions
    }
    assert json.loads((folder / "expected.json").read_text(encoding="utf-8")) == {
        "text:answers": ["Yes", "Red.", "no", "green"]
    }
    assert check_fidelity(model, folder).ok
    from tysirai.models.export import _values
    from tysirai.models.fidelity import load_set

    inputs, _ = load_set(folder)  # the exporter runs the graph on the set, questions included
    assert _values(model, inputs)["m:answers"] == ["Yes", "Red.", "no", "green"]
    (folder / "inputs.json").write_text('{"questions": [1, 2, 3, 4]}', encoding="utf-8")
    with pytest.raises(FidelityError, match="lists of strings"):
        check_fidelity(model, folder)
    with pytest.raises(FidelityError, match="at least one input is a tensor"):
        make_fidelity_set(model, {"images": ["a"] * 4, "questions": questions}, tmp_path / "g")
    with pytest.raises(FidelityError, match="the same for every input"):
        make_fidelity_set(model, {"images": images, "questions": questions[:3]}, tmp_path / "h")
