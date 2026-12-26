// Edits of a graph/1 document. Every function changes the document it is given (a copy).
export const IN = "$in", OUT = "$out";  // the two boxes that are not nodes; no node can have these names
export const NEW = "$new";  // the port of OUT that makes a new output

export function cut(ref) {  // "node:port", or the name of a graph input
  const i = ref.indexOf(":");
  return i < 0 ? [IN, ref] : [ref.slice(0, i), ref.slice(i + 1)];
}
export const join = (node, port) => (node === IN ? port : `${node}:${port}`);
export const slotOf = (spec) => /^\$\{(\w+)\}$/.exec(spec.source || "")?.[1];
export const modelOf = (doc, spec) => (slotOf(spec) ? doc.slots?.[slotOf(spec)] ?? "" : spec.source);

export function free(base, taken) {
  const name = base.replace(/\W+/g, "_").replace(/^(?=\d)/, "_") || "node";
  let i = 2, found = name;
  while (found in taken) found = `${name}_${i++}`;
  return found;
}

export function links(doc) {
  const found = [];
  const add = (ref, to, toPort) => { const [from, fromPort] = cut(ref); found.push({ id: JSON.stringify([to, toPort]), from, fromPort, to, toPort }); };
  for (const [name, spec] of Object.entries(doc.nodes)) for (const [port, ref] of Object.entries(spec.inputs || {})) add(ref, name, port);
  for (const [name, ref] of Object.entries(doc.outputs)) add(ref, OUT, name);
  return found;
}
export function connect(doc, from, fromPort, to, toPort) {
  const ref = join(from, fromPort);
  if (to !== OUT) (doc.nodes[to].inputs ??= {})[toPort] = ref;
  else doc.outputs[toPort !== NEW ? toPort : fromPort in doc.outputs ? free(`${from}_${fromPort}`, doc.outputs) : fromPort] = ref;
}
export function disconnect(doc, to, port) {
  if (to === OUT) delete doc.outputs[port]; else delete doc.nodes[to]?.inputs?.[port];
}
// a link that starts at a removed node or input goes with it
function drop(doc, gone) { for (const l of links(doc)) if (gone(l)) disconnect(doc, l.to, l.toPort); }

export function addNode(doc, type) {
  const name = free(type.split("@")[0].split(".").pop().toLowerCase(), doc.nodes);
  doc.nodes[name] = { type, inputs: {} };
  return name;
}
export function addModel(doc, model) {  // in a slot, so it can be replaced from outside
  const base = model.split("@")[0].split("/").pop().toLowerCase();
  const name = free(base, { ...doc.nodes, ...doc.slots });
  (doc.slots ??= {})[name] = model;
  doc.nodes[name] = { type: "graph", source: `\${${name}}`, inputs: {} };
  return name;
}
const MODULE = /^module:\/\/([a-z][a-z0-9_-]*)@v(\d+)$/;
export function moduleOf(spec) {  // { name, version } of a node that uses a module, or null
  const m = spec?.type === "graph" && MODULE.exec(spec.source || "");
  return m ? { name: m[1], version: +m[2] } : null;
}
export function addModule(doc, source) {  // not in a slot: a module is a structure, not a trained model
  const name = free(MODULE.exec(source)[1], { ...doc.nodes, ...doc.inputs });
  doc.nodes[name] = { type: "graph", source, inputs: {} };
  return name;
}

// The nodes `names` as a graph of their own: `graph`, what feeds its inputs (`bind`), and the name
// of each output by "node:port" (`out`). `boxes` are the drawn nodes, with their ports.
export function extract(doc, names, boxes, inputTypes) {
  const inside = new Set(names), nodes = {}, inputs = {}, bind = {}, given = {}, out = {}, outputs = {};
  for (const n of names) {
    nodes[n] = structuredClone(doc.nodes[n]);
    if (nodes[n].type === "graph") nodes[n].source = modelOf(doc, nodes[n]);
  }
  for (const l of links(doc)) if (inside.has(l.to) && !inside.has(l.from)) {
    const ref = join(l.from, l.fromPort);
    if (!(ref in given)) {  // one input for each value that comes from outside
      const name = given[ref] = free(l.toPort, { ...inputs, ...nodes }), tag = /\[([\w.]+)\]/.exec(boxes[l.to]?.inputs[l.toPort]?.type || "")?.[1];
      inputs[name] = inputTypes.includes(tag) ? tag : "tensor"; bind[name] = ref;
    }
    nodes[l.to].inputs[l.toPort] = given[ref];
  }
  const add = (ref, port) => { if (!(ref in out)) { out[ref] = port in outputs ? free(ref, outputs) : port; outputs[out[ref]] = ref; } };
  for (const l of links(doc)) if (inside.has(l.from) && !inside.has(l.to)) add(join(l.from, l.fromPort), l.fromPort);
  if (!Object.keys(outputs).length) {  // nothing reads them yet: the outputs that no node inside reads
    const read = new Set(links(doc).map((l) => join(l.from, l.fromPort)));
    for (const n of names) for (const [port, p] of Object.entries(boxes[n]?.outputs || {})) if (!p.optional && !p.missing && !read.has(join(n, port))) add(join(n, port), port);
  }
  return { graph: { schema: "graph/1", inputs, nodes, outputs }, bind, out };
}
export function replace(doc, names, made, source) {  // the nodes `names` become one node of the module
  const outside = links(doc).filter((l) => names.includes(l.from) && !names.includes(l.to));
  for (const n of names) removeNode(doc, n);
  const name = addModule(doc, source);
  doc.nodes[name].inputs = { ...made.bind };
  for (const l of outside) connect(doc, name, made.out[join(l.from, l.fromPort)], l.to, l.toPort);
  return name;
}
export function bySetting(names) {  // { "node.arg": setting } to { setting: ["node.arg"] }
  const found = {};
  for (const [ref, name] of Object.entries(names)) if (name.trim()) (found[name.trim()] ??= []).push(ref);
  return found;
}

export function setModel(doc, name, model) {
  const slot = slotOf(doc.nodes[name]);
  if (slot) (doc.slots ??= {})[slot] = model; else doc.nodes[name].source = model;
}
export function removeNode(doc, name) {
  const slot = slotOf(doc.nodes[name]);
  delete doc.nodes[name];
  if (slot && !Object.values(doc.nodes).some((n) => slotOf(n) === slot)) delete doc.slots?.[slot];
  drop(doc, (l) => l.from === name);
  for (const [k, ref] of Object.entries(doc.params || {})) if (ref.startsWith(name + ".")) delete doc.params[k];
}
export function removeInput(doc, name) { delete doc.inputs[name]; drop(doc, (l) => l.from === IN && l.fromPort === name); }

const renamed = (o, from, to) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k === from ? to : k, v]));
export function renameNode(doc, from, to) {
  for (const l of links(doc)) if (l.from === from) connect(doc, to, l.fromPort, l.to, l.toPort);
  doc.nodes = renamed(doc.nodes, from, to);
  for (const [k, ref] of Object.entries(doc.params || {})) if (ref.startsWith(from + ".")) doc.params[k] = to + ref.slice(from.length);
}
export function renameOutput(doc, from, to) { doc.outputs = renamed(doc.outputs, from, to); }

// the text of what is wrong, by the box it belongs to; "" for the graph as a whole
export function byBox(errors, doc) {
  const found = {};
  for (const text of errors) {
    const name = /^nodes\.(\w+)/.exec(text)?.[1];
    const inner = name && Object.keys(doc.nodes).find((n) => name === n || name.startsWith(n + "__"));  // a node inside a module
    const box = inner ? (name in doc.nodes ? name : inner) : /^outputs\b/.test(text) ? OUT : /^inputs\b/.test(text) ? IN : "";
    (found[box] ??= []).push(text);
  }
  return found;
}

export function problem(doc) {  // why a file cannot be drawn, or null
  const map = (v) => v && typeof v === "object" && !Array.isArray(v);
  if (!map(doc) || doc.schema !== "graph/1") return 'not a graph/1 document ("schema": "graph/1")';
  if (!map(doc.nodes) || !map(doc.outputs) || !Object.values(doc.outputs).every((r) => typeof r === "string")) return "nodes and outputs must be objects";
  if (!map(doc.inputs)) return "no inputs: a pipeline with a source node is run by tysirai run, not drawn here";
  for (const [name, n] of Object.entries(doc.nodes))
    if (!map(n) || typeof n.type !== "string" || (n.inputs && !(map(n.inputs) && Object.values(n.inputs).every((r) => typeof r === "string")))) return `node ${name} is not a node of graph/1`;
  return null;
}

// the node types for the palette, by group: the parts of a model first, then the others by name
export function groups(nodes) {
  const first = ["layers", "backbone", "head"], found = {};
  for (const n of nodes) (found[n.group === "layer" ? "layers" : n.group || (/Head@/.test(n.type) ? "head" : "other nodes")] ??= []).push(n);
  const rank = (k) => (first.includes(k) ? first.indexOf(k) : k === "other nodes" ? 99 : 9);
  return Object.entries(found).sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b));
}

// --- the sizes of the inputs, for the shape preview ---------------------------------------
const START = { video: [16, 3, 224, 224], volume: [1, 64, 128, 128], features: [512], tokens: [128], audio: [16000] };
const DIMS = { C: ["channels", [1, 3, 4]], H: ["height", [32, 64, 112, 224, 256, 384, 512]], W: ["width", [32, 64, 112, 224, 256, 384, 512]], T: ["length", [16, 32, 64, 128, 256, 512]], D: ["dimension", [128, 256, 512, 768, 1024, 2048]] };
const SPECIAL = { "video.T": ["frames", [8, 16, 32, 64]], "volume.D": ["depth", [32, 64, 128]], "audio.T": ["samples", [16000, 32000, 48000]] };

// the name of a dimension of an input type, and its common values
export const dimension = (type, dim) => SPECIAL[`${type}.${dim}`] || DIMS[dim] || [dim, []];

// the shape and dtype of each input of the graph: what was chosen for it while it has this type,
// or a usual size. `kinds` describes the input types; a type that is not a tensor has none.
export function given(doc, sizes, kinds) {
  const all = {};
  for (const [name, type] of Object.entries(doc.inputs)) {
    const kind = kinds[type], own = sizes[name]?.type === type ? sizes[name] : {};
    const shape = !kind?.dims || own.shape?.length === kind.dims.length ? own.shape : null;
    if (kind) all[name] = { shape: shape || START[type] || (kind.dims ? kind.dims.map((d) => (typeof d === "number" ? d : { C: 3, H: 224, W: 224 }[d] ?? 16)) : [3, 224, 224]), dtype: kind.dtype || own.dtype || "float32" };
  }
  return all;
}

// the sizes that reach the node `id` in the design, for the inputs of the module it uses
export function sizesAt(doc, id, boxes, inputs) {
  const sizes = {};
  for (const l of links(doc)) {
    const from = boxes[l.from], shape = l.to === id && from?.shapes?.[l.fromPort];
    if (shape && l.toPort in inputs) sizes[l.toPort] = { type: inputs[l.toPort], shape, dtype: from.dtypes[l.fromPort] };
  }
  return sizes;
}

export function shape(text) {  // "3, 224, 224", "3x224x224" or "[3, 224]"; empty: one value for each item; null: not a shape
  text = text.replace(/[[\]]/g, " ").trim(); if (!text) return [];
  const all = text.split(/\s*[,x\s]\s*/).map(Number);
  return all.length <= 8 && all.every((v) => Number.isInteger(v) && v >= 1 && v <= 2 ** 20) ? all : null;
}

export function recipe(f) {  // the fields of the training form, as a recipe/1 without its model
  const number = (text) => (text.trim() && !Number.isNaN(+text) ? +text : text);  // the server names a wrong value
  const part = (split) => [{ dataset: f.dataset, split }];
  return {
    data: { train: part(f.split), ...(f.val ? { val: part(f.val) } : {}), media: "image", target: f.target, ...(f.resize.trim() ? { resize: f.resize.split(",").map(number) } : {}) },
    loss: { type: f.loss, logits: f.logits }, optimizer: { name: f.optimizer, lr: number(f.lr) }, epochs: number(f.epochs), batch_size: number(f.batch_size), precision: f.precision,
  };
}
