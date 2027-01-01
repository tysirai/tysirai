"""Composition: published graphs attached into a stack."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

import tysirai
from tysirai.core.compose import check_stack, compose, open_local
from tysirai.core.graph import GraphError, validate
from tysirai.core.model import META_NAME, GraphModel, IntegrityError, UntrustedCodeError
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema import load_document
from tysirai.core.shapes import preview
from tysirai.core.types import ELLIPSIS, Port, Tensor, Text
from tysirai.packs.face.nodes import DETECTIONS


@register_node("composetest.Features@1")
class Features(Node):
    """Features of an image: its mean per channel times a weight (the 'detector' part)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", semantic="image")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", 3, semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": inputs["images"].float().mean(dim=(2, 3)) * self.weight}


@register_node("composetest.Score@1")
class Score(Node):
    """A score from features (the 'head' part)."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", 3, semantic="features")}
    outputs: ClassVar[dict[str, Port]] = {"score": Tensor("B", semantic="age.real")}

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"score": inputs["features"] @ self.weight}


@register_node("composetest.Words@1")
class Words(Node):
    """A head that reads text: it cannot follow an image component."""

    inputs: ClassVar[dict[str, Port]] = {"features": Text("B", semantic="text")}
    outputs: ClassVar[dict[str, Port]] = {"score": Tensor("B", semantic="age.real")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"score": torch.tensor([float(len(t)) for t in inputs["features"]])}


@register_node("composetest.AnyScore@1")
class AnyScore(Node):
    """A score from any tensor: no shape or tag is asked of its input."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"score": Tensor("B", semantic="age.real")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"score": inputs["x"].float().flatten(1).sum(1)}


def _component(folder: Path, node: str, kind: str, out: str, weight: float) -> str:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": kind},
        "nodes": {"n": {"type": f"composetest.{node}@1", "inputs": {node_input(node): "x"}}},
        "outputs": {out: f"n:{out.split(':')[-1]}"},
    }
    model = GraphModel(doc)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(weight)
    model.save_pretrained(folder)
    return "file://" + folder.as_posix()


def node_input(node: str) -> str:
    return "images" if node == "Features" else "features"


STACK = {
    "schema": "graph/1",
    "task": "toy/stack",
    "inputs": {"images": "image"},
    "slots": {"detector": "", "head": ""},
    "nodes": {
        "det": {"type": "graph", "source": "${detector}", "inputs": {"x": "images"}},
        "head": {"type": "graph", "source": "${head}", "inputs": {"x": "det:feat:features"}},
    },
    "outputs": {"score": "head:age:score", "features": "det:feat:features"},
}


@pytest.fixture
def parts(tmp_path: Path) -> dict[str, str]:
    return {
        "det2": _component(tmp_path / "det2", "Features", "image", "feat:features", 2.0),
        "det3": _component(tmp_path / "det3", "Features", "image", "feat:features", 3.0),
        "head": _component(tmp_path / "head", "Score", "features", "age:score", 0.5),
        "words": _component(tmp_path / "words", "Words", "text", "age:score", 0.0),
    }


def _images() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(2, 3, 4, 5)


def test_a_stack_equals_its_components_run_one_after_the_other(parts: dict[str, str]) -> None:
    stack = compose(STACK, slots={"detector": parts["det2"], "head": parts["head"]})
    assert not any(m.training for m in stack.modules())
    det = GraphModel.from_pretrained(parts["det2"].removeprefix("file://"))
    head = GraphModel.from_pretrained(parts["head"].removeprefix("file://"))
    images = _images()
    with torch.no_grad():
        features = det(x=images)["feat:features"]
        expected = head(x=features)["age:score"]
        got = stack(images=images)
    assert torch.equal(got["features"], features)
    assert torch.equal(got["score"], expected)
    assert sorted(stack.graph.nodes) == ["det__n", "head__n"]
    assert stack.components == {"det": parts["det2"], "head": parts["head"]}
    assert stack.component_provenance == {}  # local folders: nothing published to record


def test_a_stack_keeps_the_provenance_of_its_published_components(
    parts: dict[str, str],
) -> None:
    def open_model(name: str) -> GraphModel:
        model = GraphModel.from_pretrained(name.removeprefix("file://"))
        if name == parts["head"]:
            model.provenance = {"name": "org/head@v1", "files": {"model.safetensors": "ab"}}
        return model

    slots = {"detector": parts["det2"], "head": parts["head"]}
    stack = compose(STACK, open_model, slots=slots)
    assert stack.component_provenance == {
        "head": {"name": "org/head@v1", "files": {"model.safetensors": "ab"}}
    }


def _meta(folder: Path) -> dict[str, Any]:
    return json.loads((folder / META_NAME).read_text(encoding="utf-8"))


def test_a_saved_stack_keeps_the_record_of_its_components(
    parts: dict[str, str], tmp_path: Path
) -> None:
    def open_model(name: str) -> GraphModel:  # the head as a host serves it
        hosted = name == "org/head@v1"
        model = open_local(parts["head"] if hosted else name)
        if hosted:
            model.provenance = {"name": name, "files": {"model.safetensors": "ab"}}
        return model

    slots = {"detector": parts["det2"], "head": "org/head@v1"}
    folder = compose(STACK, open_model, slots=slots).save_pretrained(tmp_path / "stack")
    text = (folder / META_NAME).read_text(encoding="utf-8")
    assert "det2" not in text and "file://" not in text  # no path of this computer
    det, head = _meta(folder)["components"]["det"], _meta(folder)["components"]["head"]
    assert det == {"model": "local", "slot": "detector", "files": _meta(tmp_path / "det2")["files"]}
    assert head["slot"] == "head" and head["provenance"]["name"] == "org/head@v1"

    loaded = GraphModel.from_pretrained(folder)
    assert loaded.components == {"det": "local", "head": "org/head@v1"}
    assert loaded.component_provenance == {"head": head["provenance"]}
    again = loaded.save_pretrained(tmp_path / "again")
    assert (again / META_NAME).read_bytes() == (folder / META_NAME).read_bytes()

    with torch.no_grad():
        loaded.executor.node("det__n").weight.add_(1)  # type: ignore[operator, union-attr]
    changed = _meta(loaded.save_pretrained(tmp_path / "changed"))["components"]
    assert changed["det"]["changed"] is True and "changed" not in changed["head"]
    kept = GraphModel.from_pretrained(tmp_path / "changed").save_pretrained(tmp_path / "kept")
    assert _meta(kept)["components"] == changed


def test_a_saved_model_without_components_has_no_record(parts: dict[str, str]) -> None:
    assert "components" not in _meta(Path(parts["det2"].removeprefix("file://")))


@pytest.mark.parametrize("record", [[], {"other": {"model": "a/b@v1"}}, {"det": {"slot": "x"}}])
def test_a_wrong_record_of_components_is_refused(
    parts: dict[str, str], tmp_path: Path, record: Any
) -> None:
    slots = {"detector": parts["det2"], "head": parts["head"]}
    folder = compose(STACK, slots=slots).save_pretrained(tmp_path / "stack")
    meta = {**_meta(folder), "components": record}
    (folder / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IntegrityError, match="component"):
        GraphModel.from_pretrained(folder)


def test_a_component_is_swapped_by_its_slot(parts: dict[str, str]) -> None:
    images = _images()
    two = compose(STACK, slots={"detector": parts["det2"], "head": parts["head"]})
    three = compose(STACK, slots={"detector": parts["det3"], "head": parts["head"]})
    with torch.no_grad():
        assert torch.allclose(three(images=images)["score"], two(images=images)["score"] * 1.5)


def test_a_swap_with_ports_that_do_not_fit_is_refused(parts: dict[str, str]) -> None:
    with pytest.raises(GraphError, match=r"head__n\.features"):
        compose(STACK, slots={"detector": parts["det2"], "head": parts["words"]})


def test_bindings_that_do_not_fit_are_listed(parts: dict[str, str]) -> None:
    with pytest.raises(GraphError, match="slot 'head' is not filled"):
        compose(STACK, slots={"detector": parts["det2"]})
    with pytest.raises(GraphError, match="not slots of the graph"):
        compose(STACK, slots={"recognizer": parts["det2"]})
    wrong = json.loads(json.dumps(STACK))
    wrong["outputs"]["score"] = "head:age:nothing"
    wrong["nodes"]["det"]["inputs"] = {"y": "images"}
    with pytest.raises(GraphError) as info:
        compose(wrong, slots={"detector": parts["det2"], "head": parts["head"]})
    text = str(info.value)
    assert "no output 'age:nothing'" in text
    assert "no inputs ['y']" in text and "nodes.det.inputs.x: input of the component" in text


def test_a_stack_is_saved_and_loaded_like_any_model(parts: dict[str, str], tmp_path: Path) -> None:
    stack = compose(STACK, slots={"detector": parts["det3"], "head": parts["head"]})
    stack.save_pretrained(tmp_path / "stack")
    again = GraphModel.from_pretrained(tmp_path / "stack")
    images = _images()
    with torch.no_grad():
        assert torch.equal(again(images=images)["score"], stack(images=images)["score"])
    saved = json.loads((tmp_path / "stack" / "config.json").read_text(encoding="utf-8"))
    assert all(spec["type"] != "graph" for spec in saved["nodes"].values())


def test_a_graph_without_components_is_unchanged(classifier_doc: dict[str, Any]) -> None:
    assert (
        compose(classifier_doc).document.to_dict() == GraphModel(classifier_doc).document.to_dict()
    )
    assert "slots" not in GraphModel(classifier_doc).document.to_dict()  # same hash as before


def test_build_loads_components_by_name(parts: dict[str, str]) -> None:
    doc = {**STACK, "slots": {"detector": parts["det2"], "head": parts["head"]}}
    stack = tysirai.build(doc)
    with torch.no_grad():
        assert stack(images=_images())["score"].shape == (2,)
    foreign = json.loads(json.dumps(doc))
    foreign["nodes"]["extra"] = {"type": "os.system", "inputs": {"input": "images"}}
    with pytest.raises(UntrustedCodeError, match=r"os\.system"):
        tysirai.build(foreign)


def test_a_binding_must_fit_the_public_input_of_the_component(tmp_path: Path) -> None:
    # the component takes features, but its node takes any tensor: the image must be refused
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"any": {"type": "composetest.AnyScore@1", "inputs": {"x": "x"}}},
        "outputs": {"age:score": "any:score"},
    }
    GraphModel(doc).save_pretrained(tmp_path / "same")
    stack = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"c": {"type": "graph", "source": "file://" + (tmp_path / "same").as_posix(),
                        "inputs": {"x": "images"}}},
        "outputs": {"score": "c:age:score"},
    }  # fmt: skip
    with pytest.raises(GraphError, match=r"nodes\.c\.inputs\.x"):
        compose(stack)


def test_inlined_names_must_not_clash(parts: dict[str, str]) -> None:
    clash = json.loads(json.dumps(STACK))
    clash["nodes"]["det__n"] = {"type": "torch.nn.Identity", "inputs": {"x": "images"}}
    with pytest.raises(GraphError, match="det__n: the name is used twice"):
        compose(clash, slots={"detector": parts["det2"], "head": parts["head"]})


def test_params_of_the_stack_are_kept(parts: dict[str, str]) -> None:
    doc = json.loads(json.dumps(STACK))
    doc["nodes"]["drop"] = {"type": "torch.nn.Dropout", "args": {"p": 0.0},
                            "inputs": {"x": "head:age:score"}}  # fmt: skip
    doc["params"] = {"det.p": "drop.p"}  # a public name that starts like a component
    stack = compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})
    assert stack.document.params == {"det.p": "drop.p"}


def _doc(nodes: dict[str, Any], params: dict[str, str]) -> Any:
    from tysirai.core.schema import GraphDocument

    return GraphDocument.model_validate(
        {"schema": "graph/1", "inputs": {"x": "image"}, "nodes": nodes,
         "outputs": {"y": f"{next(iter(nodes))}:y"}, "params": params}
    )  # fmt: skip


def test_a_stack_param_must_not_hide_a_component_param() -> None:
    from tysirai.core.compose import flatten

    part = _doc({"n": {"type": "torch.nn.Dropout", "args": {"p": 0.0}, "inputs": {"x": "x"}}},
                {"p": "n.p"})  # fmt: skip
    stack = _doc({"det": {"type": "graph", "source": "file://unused", "inputs": {"x": "x"}},
                  "drop": {"type": "torch.nn.Dropout", "args": {"p": 0.0},
                           "inputs": {"x": "det:y"}}},
                 {"det.p": "drop.p"})  # fmt: skip
    with pytest.raises(GraphError, match=r"params\.det\.p: the stack and the component"):
        flatten(stack, {"det": part})


def test_the_runtime_section_of_a_stack_names_the_inlined_nodes(
    parts: dict[str, str], tmp_path: Path
) -> None:
    doc = json.loads(json.dumps(STACK))
    doc["runtime"] = {
        "placement": {"det": "cpu", "head": "cpu"},
        "edges": {"det:feat:features": {"policy": "BATCH", "max": 4}, "images": {"policy": "FIFO"}},
        "taps": ["det:feat:features"],
        "deterministic": True,
    }
    stack = compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})
    runtime = stack.document.runtime
    assert runtime is not None and runtime.deterministic
    assert runtime.placement == {"det": "cpu", "head": "cpu"}  # a component names its nodes
    assert runtime.edges["det__n:features"].policy == "BATCH" and "images" in runtime.edges
    assert runtime.taps == ["det__n:features"]
    stack.executor.place(runtime.placement, default="cpu")  # the keys are known to place
    doc["nodes"]["drop"] = {"type": "torch.nn.Dropout", "args": {"p": 0.0},
                            "inputs": {"x": "head:age:score"}}  # fmt: skip
    doc["runtime"] = {"edges": {"drop:missing": {}}}  # an ordinary node, an unknown port
    with pytest.raises(GraphError, match=r"runtime\.edges\.drop:missing: node 'drop' has no"):
        compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})
    doc["runtime"] = {"edges": {"det:nope": {}}, "nodes": {"head": {"p": 1}}}
    with pytest.raises(GraphError) as error:
        compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})
    assert "runtime.edges.det:nope" in str(error.value)
    assert "runtime.nodes.head: a component has no arguments" in str(error.value)
    twice = GraphModel.from_pretrained(parts["det2"].removeprefix("file://")).document.to_dict()
    twice["outputs"]["raw"] = twice["outputs"]["feat:features"]  # two names of one port
    two = "file://" + GraphModel(twice).save_pretrained(tmp_path / "twice").as_posix()
    alias = {"policy": "FIFO", "max": 2}
    doc["runtime"] = {"edges": {"det:feat:features": {"policy": "LIFO"}, "det:raw": alias}}
    with pytest.raises(GraphError, match="already has another edge spec"):
        compose(doc, slots={"detector": two, "head": parts["head"]})
    doc["runtime"] = {"edges": {"det:feat:features": alias, "det:raw": alias}}
    compose(doc, slots={"detector": two, "head": parts["head"]})  # the same spec: fine
    doc["nodes"]["det__x"] = doc["nodes"].pop("drop")  # placement of det would move it
    doc["runtime"] = None  # no placement: the name is fine, as before
    compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})
    doc["runtime"] = {"placement": {"head": "cpu"}}
    with pytest.raises(GraphError, match="the prefix det__ names the nodes of component 'det'"):
        compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})


def test_a_document_without_components_is_kept_whole() -> None:
    from tysirai.core.compose import flatten

    doc = _doc({"n": {"type": "torch.nn.Identity", "inputs": {"x": "x"}}}, {})
    assert flatten(doc, {}) is doc


def test_a_component_output_name_may_hold_any_character() -> None:
    from tysirai.core.schema import GraphDocument

    doc = GraphDocument.model_validate(
        {"schema": "graph/1", "inputs": {"x": "image"},
         "nodes": {"c": {"type": "graph", "source": "file://unused", "inputs": {"x": "x"}}},
         "outputs": {"y": "c:top-1"}}
    )  # fmt: skip
    assert doc.outputs["y"] == "c:top-1"
    with pytest.raises(ValueError, match="node:port"):
        GraphDocument.model_validate({**doc.to_dict(), "outputs": {"y": "c:"}})


def test_an_unused_component_input_bound_to_nothing_is_a_graph_error(tmp_path: Path) -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "image", "unused": "image"},
        "nodes": {"n": {"type": "composetest.AnyScore@1", "inputs": {"x": "x"}}},
        "outputs": {"age:score": "n:score"},
    }
    GraphModel(doc).save_pretrained(tmp_path / "c")
    stack = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"c": {"type": "graph", "source": "file://" + (tmp_path / "c").as_posix(),
                        "inputs": {"x": "images", "unused": "missing"}}},
        "outputs": {"age:score": "c:age:score"},
    }  # fmt: skip
    with pytest.raises(GraphError, match=r"nodes\.c\.inputs\.unused: 'missing' names no input"):
        compose(stack)


def test_a_stack_cannot_read_an_inlined_node(parts: dict[str, str]) -> None:
    doc = json.loads(json.dumps(STACK))
    doc["outputs"]["age:inner"] = "det__n:features"
    with pytest.raises(GraphError, match="'det__n:features' names no input or node"):
        compose(doc, slots={"detector": parts["det2"], "head": parts["head"]})


def test_a_face_output_of_a_component_cannot_feed_a_sample_component(tmp_path: Path) -> None:
    from tysirai.core.graph import register_input_type

    register_input_type("composetest.faces", Tensor("B", ELLIPSIS), unit="face")
    register_input_type("composetest.samples", Tensor("B", ELLIPSIS), unit="sample")
    for name, kind in (("f", "composetest.faces"), ("s", "composetest.samples")):
        GraphModel({
            "schema": "graph/1", "inputs": {"x": kind},
            "nodes": {"n": {"type": "composetest.AnyScore@1", "inputs": {"x": "x"}}},
            "outputs": {"age:score": "n:score"},
        }).save_pretrained(tmp_path / name)  # fmt: skip
    stack = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {
            "a": {"type": "graph", "source": "file://" + (tmp_path / "f").as_posix(),
                  "inputs": {"x": "images"}},
            "b": {"type": "graph", "source": "file://" + (tmp_path / "s").as_posix(),
                  "inputs": {"x": "a:age:score"}},
        },
        "outputs": {"age:score": "b:age:score"},
    }  # fmt: skip
    with pytest.raises(GraphError, match=r"nodes\.b\.inputs\.x: .*unit 'face' cannot feed"):
        compose(stack)
    stack["slots"] = {"faces": stack["nodes"]["a"]["source"]}
    stack["nodes"]["a"]["source"] = "${faces}"
    with pytest.raises(GraphError, match="whose unit is 'face'"):  # an oracle has no unit
        compose(stack, slots={"faces": "oracle:age:score=age"})


def test_a_unit_is_carried_through_a_component_without_one(tmp_path: Path) -> None:
    from tysirai.core.graph import register_input_type

    register_input_type("composetest.faces", Tensor("B", ELLIPSIS), unit="face")
    register_input_type("composetest.samples", Tensor("B", ELLIPSIS), unit="sample")
    register_input_type("composetest.any", Tensor("B", ELLIPSIS))
    for name, kind in (("f", "composetest.faces"), ("m", "composetest.any"),
                       ("s", "composetest.samples")):  # fmt: skip
        GraphModel({
            "schema": "graph/1", "inputs": {"x": kind},
            "nodes": {"n": {"type": "composetest.AnyScore@1", "inputs": {"x": "x"}}},
            "outputs": {"age:score": "n:score"},
        }).save_pretrained(tmp_path / name)  # fmt: skip

    def chain(last: str) -> dict[str, Any]:
        src = {k: "file://" + (tmp_path / k).as_posix() for k in ("f", "m", last)}
        return {
            "schema": "graph/1",
            "inputs": {"images": "image"},
            "nodes": {
                "c": {"type": "graph", "source": src[last], "inputs": {"x": "b:age:score"}},
                "a": {"type": "graph", "source": src["f"], "inputs": {"x": "images"}},
                "b": {"type": "graph", "source": src["m"], "inputs": {"x": "a:age:score"}},
            },
            "outputs": {"age:score": "c:age:score"},
        }  # c is listed first: the check follows the execution order

    with pytest.raises(GraphError, match=r"nodes\.c\.inputs\.x: .*unit 'face' cannot feed"):
        compose(chain("s"))
    compose(chain("f"))  # face to face through the unit-less component


@register_node("composetest.OneFace@1")
class OneFace(Node):
    """A detector stand-in: one face in the middle of each image, in `DETECTIONS` form."""

    inputs: ClassVar[dict[str, Port]] = {
        "images": Tensor("B", 3, "H", "W", dtype="uint8", semantic="image")
    }
    outputs: ClassVar[dict[str, Port]] = DETECTIONS

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        b, _, h, w = images.shape
        box = torch.tensor([w / 4, h / 4, w / 2, h / 2])
        eyes_nose_mouth = torch.tensor(
            [[0.4, 0.4], [0.6, 0.4], [0.5, 0.5], [0.42, 0.6], [0.58, 0.6]]
        )
        return {
            "boxes": box.expand(b, 1, 4).clone(),
            "landmarks": (eyes_nose_mouth * torch.tensor([w, h])).expand(b, 1, 5, 2).clone(),
            "scores": torch.ones(b, 1),
            "valid": torch.ones(b, 1, dtype=torch.bool),
        }


@register_node("composetest.FaceMean@1")
class FaceMean(Node):
    """An age stand-in: the mean of each face crop."""

    inputs: ClassVar[dict[str, Port]] = {
        "images": Tensor("B", 3, "S", "S", dtype="uint8", semantic="face")
    }
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"years": inputs["images"].float().mean(dim=(1, 2, 3))}


def test_the_face_stack_example_composes_with_local_components(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    detector, age = tmp_path / "det", tmp_path / "age"
    outputs = {k: f"d:{k}" for k in DETECTIONS}
    GraphModel({"schema": "graph/1", "inputs": {"images": "image"},
                "nodes": {"d": {"type": "composetest.OneFace@1", "inputs": {"images": "images"}}},
                "outputs": outputs}).save_pretrained(detector)  # fmt: skip
    GraphModel({"schema": "graph/1", "inputs": {"images": "face"},
                "nodes": {"m": {"type": "composetest.FaceMean@1", "inputs": {"images": "images"}}},
                "outputs": {"age:group": "m:years"}}).save_pretrained(age)  # fmt: skip
    example = Path(__file__).resolve().parents[2] / "examples" / "stacks" / "face_age.json"
    stack = compose(example, slots={"detector": "file://" + detector.as_posix(),
                                    "age": "file://" + age.as_posix()})  # fmt: skip
    images = torch.full((2, 3, 64, 48), 200, dtype=torch.uint8)
    out = stack(images=images)
    assert out["found"].tolist() == [True, True]
    assert out["age:group"].shape == (2,) and float(out["age:group"].min()) > 0  # a real crop


def test_the_all_faces_stack_example_gives_one_age_per_face(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    detector, age = tmp_path / "det", tmp_path / "age"
    outputs = {k: f"d:{k}" for k in DETECTIONS}
    GraphModel({"schema": "graph/1", "inputs": {"images": "image"},
                "nodes": {"d": {"type": "composetest.OneFace@1", "inputs": {"images": "images"}}},
                "outputs": outputs}).save_pretrained(detector)  # fmt: skip
    GraphModel({"schema": "graph/1", "inputs": {"images": "face"},
                "nodes": {"m": {"type": "composetest.FaceMean@1", "inputs": {"images": "images"}}},
                "outputs": {"age:years": "m:years"}}).save_pretrained(age)  # fmt: skip
    example = Path(__file__).resolve().parents[2] / "examples" / "stacks" / "face_age_all.json"
    stack = compose(example, slots={"detector": "file://" + detector.as_posix(),
                                    "age": "file://" + age.as_posix()})  # fmt: skip
    out = stack(images=torch.full((3, 3, 64, 48), 200, dtype=torch.uint8))
    assert out["image"].tolist() == [0, 1, 2]
    assert out["age:years"].shape == (3,) and out["boxes"].shape == (3, 4)


def test_the_video_stack_example_keeps_the_track_of_a_face(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("supervision")
    detector, age = tmp_path / "det", tmp_path / "age"
    outputs = {k: f"d:{k}" for k in DETECTIONS}
    GraphModel({"schema": "graph/1", "inputs": {"images": "image"},
                "nodes": {"d": {"type": "composetest.OneFace@1", "inputs": {"images": "images"}}},
                "outputs": outputs}).save_pretrained(detector)  # fmt: skip
    GraphModel({"schema": "graph/1", "inputs": {"images": "face"},
                "nodes": {"m": {"type": "composetest.FaceMean@1", "inputs": {"images": "images"}}},
                "outputs": {"age:years": "m:years"}}).save_pretrained(age)  # fmt: skip
    example = Path(__file__).resolve().parents[2] / "examples" / "stacks" / "face_age_video.json"
    stack = compose(example, slots={"detector": "file://" + detector.as_posix(),
                                    "age": "file://" + age.as_posix()})  # fmt: skip
    frame = torch.full((1, 3, 64, 48), 200, dtype=torch.uint8)
    tracks = [stack(images=frame)["track"].tolist() for _ in range(3)]
    assert tracks[0] == tracks[1] == tracks[2] and tracks[0][0] >= 0


@register_node("composetest.NoFace@1")
class NoFace(OneFace):
    """A detector stand-in that finds no face."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        b = len(inputs["images"])
        return {
            "boxes": torch.zeros(b, 0, 4),
            "landmarks": torch.zeros(b, 0, 5, 2),
            "scores": torch.zeros(b, 0),
            "valid": torch.zeros(b, 0, dtype=torch.bool),
        }


def test_the_all_faces_stack_runs_on_frames_without_a_face(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    detector = tmp_path / "det"
    outputs = {k: f"d:{k}" for k in DETECTIONS}
    GraphModel({"schema": "graph/1", "inputs": {"images": "image"},
                "nodes": {"d": {"type": "composetest.NoFace@1", "inputs": {"images": "images"}}},
                "outputs": outputs}).save_pretrained(detector)  # fmt: skip
    age = {"schema": "graph/1", "inputs": {"images": "face"},
           "nodes": {"m": {"type": "age.MiVOLO@1", "inputs": {"faces": "images"}}},
           "outputs": {"age:years": "m:years"}}  # fmt: skip
    GraphModel(age).save_pretrained(tmp_path / "age")
    example = Path(__file__).resolve().parents[2] / "examples" / "stacks" / "face_age_all.json"
    stack = compose(example, slots={"detector": "file://" + detector.as_posix(),
                                    "age": "file://" + (tmp_path / "age").as_posix()})  # fmt: skip
    out = stack(images=torch.full((2, 3, 64, 48), 200, dtype=torch.uint8))
    assert out["age:years"].shape == (0,) and out["image"].tolist() == []


def test_local_folders_refuse_unregistered_code_unless_trusted(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.core.registry as registry

    path = "torch.nn.modules.activation.ReLU"  # not a plain torch.nn class: untrusted
    classifier_doc["nodes"]["act"]["type"] = path
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    stack = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"c": {"type": "graph", "source": "file://" + folder.as_posix(),
                        "inputs": {"x": "x"}}},
        "outputs": {"probs": "c:cls:probs"},
    }  # fmt: skip
    imported: list[str] = []
    real = registry.import_string
    monkeypatch.setattr(registry, "import_string", lambda p: imported.append(p) or real(p))
    for open_folder in (lambda: GraphModel.from_pretrained(folder), lambda: compose(stack)):
        with pytest.raises(UntrustedCodeError, match=re.escape(path)):
            open_folder()
    assert imported == []  # refused before anything is imported
    GraphModel.from_pretrained(folder, trust_code=True)
    compose(stack, trust_code=True)
    assert path in imported
    with pytest.raises(UntrustedCodeError, match=re.escape(path)):  # in the stack itself
        compose(classifier_doc)


def _filled(detector: str, head: str) -> dict[str, Any]:
    return {**json.loads(json.dumps(STACK)), "slots": {"detector": detector, "head": head}}


def test_a_stack_is_checked_without_weights(parts: dict[str, str]) -> None:
    from tysirai import service

    for name in parts:
        (Path(parts[name].removeprefix("file://")) / "model.safetensors").unlink()
    good = _filled(parts["det2"], parts["head"])
    report = service.validate(good)
    assert report["valid"] and report["document"]["nodes"]["det"]["type"] == "graph"  # as given
    # the errors name the nodes of the stack, not the inlined ones
    [error] = service.validate(_filled(parts["det2"], parts["words"]))["errors"]
    assert error.startswith("nodes.head.inputs.x: ") and "cannot feed" in error
    [error] = service.validate(_filled(parts["det2"], ""))["errors"]
    assert "the slot 'head' is not filled" in error
    [error] = service.validate(_filled(parts["det2"], "no name"))["errors"]
    assert "invalid name 'no name'" in error
    with pytest.raises(service.NotFoundError, match="absent cannot be read"):
        service.validate(_filled(parts["det2"], parts["head"] + "-absent"))


def test_a_component_with_unregistered_code_is_refused_before_its_import(
    parts: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.core.registry as registry
    from tysirai import service

    file = Path(parts["head"].removeprefix("file://")) / "config.json"
    text = file.read_text(encoding="utf-8")
    file.write_text(text.replace("composetest.Score@1", "some_package.Score"), encoding="utf-8")
    monkeypatch.setattr(registry, "import_string", lambda path: pytest.fail(f"imported {path}"))
    [error] = service.validate(_filled(parts["det2"], parts["head"]))["errors"]
    assert "nodes.head.source" in error and "some_package.Score" in error


def test_the_graph_of_a_hosted_component_is_read_alone(
    parts: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.api import read_graph
    from tysirai.hosts.filesystem import FilesystemHost

    host = FilesystemHost("lab", str(tmp_path / "host"))
    host.publish(Path(parts["head"].removeprefix("file://")), "lab/Head", "v1")
    monkeypatch.setattr(host, "fetch", lambda resolved: pytest.fail("the whole version is read"))
    assert list(read_graph("lab/Head@v1", hosts=[host]).nodes) == ["n"]


def test_the_args_of_a_component_set_its_public_parameters(tmp_path: Path) -> None:
    def component(channels: int) -> dict[str, Any]:
        return {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {
                "drop": {"type": "torch.nn.Dropout", "args": {"p": 0.5}, "inputs": {"x": "x"}},
                "fc": {"type": "torch.nn.Linear", "inputs": {"x": "drop:out"},
                       "args": {"in_features": 3, "out_features": channels}},
                "head": {"type": "cls.LinearHead@1", "inputs": {"features": "fc:out"},
                         "args": {"in_features": 4, "num_classes": 2}},
            },
            "outputs": {"cls:probs": "head:probs"},
            "params": {"drop": "drop.p", "width": "fc.out_features"},
        }  # fmt: skip

    folder = GraphModel(component(4)).save_pretrained(tmp_path / "m")

    def stack(**args: Any) -> dict[str, Any]:
        node = {"type": "graph", "source": "file://" + folder.as_posix(), "args": args,
                "inputs": {"x": "x"}}  # fmt: skip
        return {"schema": "graph/1", "inputs": {"x": "features"}, "nodes": {"m": node},
                "outputs": {"probs": "m:cls:probs"}}  # fmt: skip

    model = compose(stack(drop=0.0))
    assert model.document.nodes["m__drop"].args == {"p": 0.0}
    assert compose(stack()).document.nodes["m__drop"].args == {"p": 0.5}  # the saved value
    with pytest.raises(GraphError, match=r"nodes\.m\.args: .*\['size'\]; .*\['drop', 'width'\]"):
        compose(stack(size=1))
    with pytest.raises(GraphError, match=r"nodes\.m\.args: the weights of the component do not"):
        compose(stack(width=8))


def test_describe_and_render_take_a_stack_that_validate_accepts(
    parts: dict[str, str], tmp_path: Path
) -> None:
    from tysirai import service

    file = tmp_path / "stack.json"
    file.write_text(
        json.dumps({**STACK, "slots": {"detector": parts["det2"], "head": parts["head"]}})
    )
    assert service.validate(file)["valid"]
    slots = {(s["kind"], s["name"]) for s in service.describe(file)["slots"]}
    assert {("In", "images"), ("Out", "score"), ("Out", "features")} <= slots  # #683
    assert "det__n" in service.render(file, "mermaid")["text"]


def test_the_checks_of_a_graph_import_no_unregistered_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "somecode1083.py").write_text(
        "import torch\n\n\nclass Net(torch.nn.Identity):\n    pass\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(tmp_path)
    doc = load_document({
        "schema": "graph/1", "inputs": {"x": "features"},
        "nodes": {
            "n": {"type": "somecode1083.Net", "inputs": {"x": "x"}},
            "head": {"type": "cls.LinearHead@1", "args": {"in_features": 4, "num_classes": 2},
                     "inputs": {"features": "n:out"}},
        },
        "outputs": {"cls:logits": "head:logits"},
    })  # fmt: skip
    plain = doc.model_copy(deep=True)
    plain.nodes["n"].type = "torch.nn.Identity"
    sizes = {"x": {"shape": [4]}}
    refused = r"nodes\.n\.type: 'somecode1083\.Net' .* trust_code=True"
    (problem,) = validate(doc)
    assert re.search(refused, problem)
    for check in (
        lambda: check_stack(doc, load_document),
        lambda: preview(doc, sizes),
        lambda: preview(plain, sizes, {"n": doc}),  # a module
    ):
        with pytest.raises(GraphError, match=refused):
            check()
    assert "somecode1083" not in sys.modules

    assert validate(doc, trust_code=True) == []
    assert check_stack(doc, load_document, trust_code=True).order == ["n", "head"]
    assert preview(doc, sizes, trust_code=True)["n"]["shapes"] == {"out": [4]}
    assert "somecode1083" in sys.modules
    doc.nodes["n"].type = "cls.LinearHead@99"  # no code: the message of the registry stays
    assert "known versions" in validate(doc)[0]
    doc.nodes["n"].type = "Linear"
    assert "invalid type name" in validate(doc)[0] and "trust_code" not in validate(doc)[0]


def test_each_graph_of_a_stack_is_named_with_its_settings_without_an_effect(tmp_path: Path) -> None:
    head = {
        "schema": "graph/1",
        "task": "toy/head",
        "inputs": {"x": "features"},
        "nodes": {"n": {"type": "composetest.Score@1", "inputs": {"features": "x"}}},
        "outputs": {"age:score": "n:score"},
        "runtime": {"taps": ["n:score"]},
    }
    stack = {
        "schema": "graph/1",
        "task": "toy/stack",
        "inputs": {"x": "features"},
        "nodes": {"head": {"type": "graph", "source": "${head}", "inputs": {"x": "x"}}},
        "slots": {"head": ""},
        "outputs": {"score": "head:age:score"},
        "runtime": {"deterministic": True},
    }
    with pytest.warns(UserWarning, match="taps of the graph 'toy/head' have no effect"):
        GraphModel(head).save_pretrained(tmp_path / "head")
    with pytest.warns(UserWarning) as caught:
        compose(stack, slots={"head": f"file://{(tmp_path / 'head').as_posix()}"})
    said = [str(w.message) for w in caught if "no effect" in str(w.message)]
    assert len(said) == 2
    assert "taps of the graph 'toy/head'" in said[0]
    assert "deterministic of the graph 'toy/stack'" in said[1]
