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

test("the training form gives a recipe", () => {
  const form = { dataset: "a/B@v1", split: "train", val: "", target: "label", loss: "cross_entropy", logits: "head:logits", resize: "32, 48", epochs: "2", batch_size: "8", lr: "1e-3", optimizer: "adam" };
  const made = g.recipe(form);
  assert.deepEqual(made.data, { train: [{ dataset: "a/B@v1", split: "train" }], media: "image", target: "label", resize: [32, 48] });
  assert.deepEqual([made.epochs, made.batch_size, made.optimizer], [2, 8, { name: "adam", lr: 0.001 }]);
  assert.equal(g.recipe({ ...form, resize: "", epochs: "many", val: "test" }).epochs, "many");
});
