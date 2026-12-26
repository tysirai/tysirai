// node --test: the edits of a graph/1 document.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as g from "./graph.js";

const stack = () => JSON.parse(readFileSync(new URL("../examples/stacks/face_age.json", import.meta.url)));

test("a link is removed and made again", () => {
  const doc = stack();
  assert.equal(g.links(doc).length, 10);
  g.disconnect(doc, "keep", "valid");
  assert.equal(doc.nodes.keep.inputs.valid, undefined);
  g.connect(doc, "det", "valid", "keep", "valid");
  assert.deepEqual(doc, stack());
  g.connect(doc, g.IN, "images", "age", "images");
  assert.equal(doc.nodes.age.inputs.images, "images");  // an input of the graph has no colon
});

test("a new output takes a free name", () => {
  const doc = stack();
  g.connect(doc, "det", "scores", g.OUT, g.NEW);
  g.connect(doc, "age", "age:group", g.OUT, g.NEW);
  assert.deepEqual([doc.outputs.scores, doc.outputs.age_age_group], ["det:scores", "age:age:group"]);
  assert.equal(doc.outputs["age:group"], "age:age:group");
});

test("a renamed node keeps its links, its slot and its public parameters", () => {
  const doc = { ...stack(), params: { size: "align.crop_size" } };
  g.renameNode(doc, "align", "crop"); g.renameNode(doc, "age", "years");
  assert.deepEqual(Object.keys(doc.nodes), ["det", "keep", "crop", "years"]);
  assert.equal(doc.nodes.years.inputs.images, "crop:faces");
  assert.equal(doc.outputs["age:group"], "years:age:group");
  assert.deepEqual([doc.params.size, g.modelOf(doc, doc.nodes.years)], ["crop.crop_size", stack().slots.age]);
});

test("a removed node or input takes its links and its slot with it", () => {
  const doc = stack();
  g.removeNode(doc, "det"); g.removeInput(doc, "images");
  assert.deepEqual(Object.keys(doc.slots), ["age"]);
  assert.deepEqual([doc.nodes.keep.inputs, doc.nodes.align.inputs.images], [{}, undefined]);
});

test("two nodes of one model have their own names and slots", () => {
  const doc = { schema: "graph/1", inputs: {}, nodes: {}, outputs: {} };
  assert.deepEqual([g.addModel(doc, "org/A-b@v1"), g.addModel(doc, "org/A-b@v1"), g.addNode(doc, "face.KeepOne@1")], ["a_b", "a_b_2", "keepone"]);
  g.setModel(doc, "a_b_2", "org/C@v2");
  assert.deepEqual(doc.slots, { a_b: "org/A-b@v1", a_b_2: "org/C@v2" });
});

test("an error goes to its box", () => {
  const errors = ["nodes.keep.inputs.valid: x", "nodes.gone: x", "outputs.a: x", "inputs: x", "other"];
  assert.deepEqual(g.byBox(errors, stack()), { keep: [errors[0]], "": [errors[1], errors[4]], [g.OUT]: [errors[2]], [g.IN]: [errors[3]] });
});

test("a file that is not a graph is refused", () => {
  assert.equal(g.problem(stack()), null);
  for (const doc of [null, [], {}, { schema: "graph/1" }, { ...stack(), nodes: { a: 3 } }, { ...stack(), outputs: { a: 1 } }, { ...stack(), inputs: undefined }, { ...stack(), nodes: { a: { type: "x", inputs: { b: 1 } } } }])
    assert.equal(typeof g.problem(doc), "string");
});

test("the palette puts layers, backbones and heads first", () => {
  const nodes = [["a.X@1", ""], ["cls.LinearHead@1", ""], ["b.V@1", "backbone"], ["d.C@1", "decoder"], ["torch.nn.Linear", "layer"]].map(([type, group]) => ({ type, group }));
  assert.deepEqual(g.groups(nodes).map(([k]) => k), ["layers", "backbone", "head", "decoder", "other nodes"]);
});

test("each input has the size of its type, or the one chosen for it", () => {
  const kinds = { image: { dims: ["C", "H", "W"], dtype: "uint8" }, tensor: { dims: null, dtype: null }, features: { dims: ["D"], dtype: null }, text: null, odd: { dims: ["N", 4], dtype: "int64" } };
  const doc = { inputs: { a: "image", b: "tensor", c: "text", d: "features", e: "odd" } };
  assert.deepEqual(g.given(doc, {}, kinds), { a: { shape: [3, 224, 224], dtype: "uint8" }, b: { shape: [3, 224, 224], dtype: "float32" }, d: { shape: [512], dtype: "float32" }, e: { shape: [16, 4], dtype: "int64" } });
  const sizes = { a: { type: "tensor", shape: [7] }, b: { type: "tensor", shape: [64, 28, 28], dtype: "float16" }, d: { type: "features", dtype: "bool" } };
  const now = g.given(doc, sizes, kinds);  // the size chosen for another type of `a` is not used
  assert.deepEqual([now.a.shape, now.b, now.d], [[3, 224, 224], { shape: [64, 28, 28], dtype: "float16" }, { shape: [512], dtype: "bool" }]);
  assert.deepEqual([g.shape("64, 28,28"), g.shape("3x32x32"), g.shape("8"), g.shape(""), g.shape("[]"), g.shape("[4, 2]"), g.shape("0"), g.shape("a, 2"), g.shape("2.5")], [[64, 28, 28], [3, 32, 32], [8], [], [], [4, 2], null, null, null]);
  assert.deepEqual([g.dimension("video", "T")[0], g.dimension("tokens", "T")[0], g.dimension("odd", "N")], ["frames", "length", ["N", []]]);
});

test("a module on the canvas has the sizes that reach its node", () => {
  const doc = { inputs: { a: "image" }, nodes: { one: { inputs: { x: "a", y: "pre:out", z: "pre:none" } }, pre: { inputs: { x: "a" } } }, outputs: {} };
  const boxes = { [g.IN]: { shapes: { a: [3, 8, 9] }, dtypes: { a: "uint8" } }, pre: { shapes: { out: [] }, dtypes: { out: "int64" } }, one: {} };
  const sizes = g.sizesAt(doc, "one", boxes, { x: "tensor", y: "features", z: "tensor" });
  assert.deepEqual(sizes, { x: { type: "tensor", shape: [3, 8, 9], dtype: "uint8" }, y: { type: "features", shape: [], dtype: "int64" } });
  const now = g.given({ inputs: { x: "tensor", y: "features" } }, sizes, { tensor: { dims: null, dtype: null }, features: { dims: ["D"], dtype: null } });
  assert.deepEqual([now.x.shape, now.y.shape], [[3, 8, 9], [512]]);  // a size that the type does not take is left out
});

test("the training form gives a recipe", () => {
  const form = { dataset: "a/B@v1", split: "train", val: "", target: "label", loss: "cross_entropy", logits: "head:logits", resize: "32, 48", epochs: "2", batch_size: "8", lr: "1e-3", optimizer: "adam", precision: "bf16" };
  const made = g.recipe(form);
  assert.deepEqual(made.data, { train: [{ dataset: "a/B@v1", split: "train" }], media: "image", target: "label", resize: [32, 48] });
  assert.deepEqual([made.epochs, made.batch_size, made.optimizer, made.precision], [2, 8, { name: "adam", lr: 0.001 }, "bf16"]);
  assert.equal(g.recipe({ ...form, resize: "", epochs: "many", val: "test" }).epochs, "many");
});

const chain = () => ({
  schema: "graph/1", inputs: { images: "image" },
  nodes: { pre: { type: "cls.ImagePreprocess@1", inputs: { images: "images" } }, conv: { type: "torch.nn.Conv2d", inputs: { x: "pre:pixels" } }, act: { type: "torch.nn.ReLU", inputs: { x: "conv:out" } }, head: { type: "cls.LinearHead@1", inputs: { features: "act:out" } } },
  outputs: { y: "head:logits" },
});
const drawnBy = { pre: { inputs: { images: { type: "Tensor(B, 3, H, W) uint8 [image]" } }, outputs: { pixels: {} } }, conv: { inputs: { x: { type: "Tensor(B, ...)" } }, outputs: { out: {} } }, act: { inputs: { x: {} }, outputs: { out: {} } }, head: { inputs: { features: {} }, outputs: { logits: {}, probs: { optional: true } } } };

test("nodes become a module and its node takes their place", () => {
  const doc = chain(), made = g.extract(doc, ["conv", "act"], drawnBy, ["image"]);
  assert.deepEqual([made.graph.inputs, made.graph.outputs, made.bind], [{ x: "tensor" }, { out: "act:out" }, { x: "pre:pixels" }]);
  assert.equal(made.graph.nodes.conv.inputs.x, "x");
  const name = g.replace(doc, ["conv", "act"], made, "module://block@v2");
  assert.deepEqual(doc.nodes[name], { type: "graph", source: "module://block@v2", inputs: { x: "pre:pixels" } });
  assert.deepEqual([Object.keys(doc.nodes), doc.nodes.head.inputs.features], [["pre", "head", name], `${name}:out`]);
  assert.deepEqual(g.moduleOf(doc.nodes[name]), { name: "block", version: 2 });
});

test("a module of the ends of a graph has their inputs and outputs", () => {
  const doc = chain();
  assert.deepEqual(g.extract(doc, ["pre"], drawnBy, ["image"]).graph.inputs, { images: "image" });
  delete doc.outputs.y;
  assert.deepEqual(g.extract(doc, ["head"], drawnBy, []).graph.outputs, { logits: "head:logits" });
});

test("settings are grouped by name, and an error inside a module goes to its node", () => {
  assert.deepEqual(g.bySetting({ "a.x": "width", "b.y": " width ", "b.z": "" }), { width: ["a.x", "b.y"] });
  assert.deepEqual(Object.keys(g.byBox(["nodes.conv__inner.args: wrong"], chain())), ["conv"]);
});
