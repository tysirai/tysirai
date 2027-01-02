# The graph format (`graph/1`)

A model is a graph declared in one document. JSON is the stored format (`config.json`); YAML
is accepted for writing graphs by hand. A key given twice in one mapping is
refused, here and in every other YAML file of TysirAI (cards, protocols, boards, recipes). The full JSON Schema is
[`schema/graph-1.json`](../schema/graph-1.json).

## 1. Top-level fields

| Field | Required | Content |
|---|---|---|
| `schema` | yes | The schema version, `graph/1`. Older versions are migrated on load. |
| `task` | no | The task the graph solves, for example `face/age/real`. |
| `inputs` | yes | Graph input name to input type. |
| `nodes` | yes | Node name to node entry. |
| `outputs` | yes | Public output name to `node:port`. |
| `params` | no | Public parameter name to `node.argument`. |
| `slots` | no | Component name to the model that fills it, for the sub-graph nodes of a stack (Section 9). |
| `runtime` | no | Serving profile, read by execution engines only. |

Unknown fields are errors. Names of inputs and nodes use letters, digits and `_`.

## 2. Input types

| Type | Port |
|---|---|
| `tensor` | `Tensor(B, ...)` |
| `features` | `Tensor(B, D)`, tag `features` |
| `image`, `face` | `Tensor(B, C, H, W)`, tag `image` or `face` |
| `volume` | `Tensor(B, C, D, H, W)`, tag `volume` |
| `video` | `Tensor(B, T, C, H, W)`, tag `video` |
| `tokens` | `Tensor(B, T)`, `int64` |
| `text` | `Text(B)`, tag `text` |
| `time` | `Tensor(B)`: one time per row, of a generative model |
| `class` | `Tensor(B)`, `int64`: one class number per row, a condition of a generative model |

Packages can add types with `tysirai.core.graph.register_input_type(name, port, unit=None)`. A name that is taken by another type is refused.

## 3. Node entries

```json
"head": {
  "type": "cls.LinearHead@1",
  "args": {"in_features": 8, "num_classes": 3},
  "inputs": {"features": "act:out"},
  "build": "class"
}
```

1. `type` is one of:
    - a registered node type with its version, `namespace.Name@version`;
    - a dotted path to a `torch.nn.Module` class or a factory function, for example
     `torch.nn.Linear` or `timm.create_model` (with `"build": "factory"`). Plain modules get
     the default signature: one input `x`, one output `out`;
    - `graph`, with a `source`, for a published component (Section 9) or a
     module of this machine (Section 9.2).
2. `args` are the constructor arguments. Their names must be parameters of the constructor, and a value must have the type of its parameter when the type is a plain one (`int`, `float`, `bool`, `str`, or one of them or `null`): `"16"`, `3.5` and `true` are refused for an `int`, and an integer is taken for a `float`. A value that the constructor still refuses stops the build with the name of the node (`nodes.drop (torch.nn.Dropout): cannot be built: ...`).
3. `inputs` binds each input port of the node to a graph input name or to `node:port`.
4. The execution order is derived from the bindings; there is no `order` field.

## 4. Ports, tags and units

Node classes declare their ports; the document only binds them.

- A port has a kind (`Tensor`, `Text`, `Chat`), a symbolic shape whose first dimension is
  always `B`, an optional dtype, and an optional semantic tag (`cls.probs`, `age.real`).
- Two ports can be bound when the kinds match, the ranks match (`...` matches any rank),
  dimensions known on both sides are equal, dtypes agree, and the tag required by the consumer
  is the tag of the producer.
- An output whose items have different sizes (the points of each scan) is marked on its port,
  `Tensor("B", "N", "F", ragged=True)`. Its value is a list with one tensor per item, each with
  the shape of the port without `B`. It can be bound only to an input that the node class names
  in `ragged`, or be an output of the graph; every other binding is refused when the graph is
  checked, also inside a stack. `ragged="maybe"` is for a node that gives one tensor when the
  items have one size, and a list otherwise (`array.Prepare@1`): the binding is accepted. The
  mark is part of the node class, so `graph/1` and the hash of a graph do not change. An
  evaluation checks each item, and warns about a list on a port without the mark; this is an
  error from v0.3.0. A network with such a value inside is not exported.
- An input port with `optional=True` need not be bound. In eager mode, an input of the graph may
  also be left out of a call when everything that reads it ends at such ports: the nodes before
  the port are skipped, and an optional output that the node then does not give is left out. Any
  other missing input is an error.
- `B` counts units of work: `sample`, `face`, `patch`, `tile`, `frame`, `step`, `token`, and the
  units that a package adds with `tysirai.core.types.register_unit(name)`, before the node
  classes and input types that use them. Units must match on every binding; only `split` and `merge` nodes change them. A node that declares
  no unit takes the unit of its inputs, and the inputs of every node must have the same unit:
  a per-face value cannot feed a per-image input. A node that reads child rows beside inputs
  of their parent items names those in `item_inputs` (`face.ByteTrack@1` reads the faces and
  the per-image `valid`). A `split` node declares the unit of its
  outputs (`face.EveryFace@2` gives one row per face, unit `face`). A `merge` node gives its
  outputs the unit of its input `parent`: `glue.Merge@1` takes per-face `values` and the
  per-image `valid` mask (`B, N`) the split started from, and puts the rows back in the padded
  layout (`B, N, ...`), with NaN (or 0 for integers and booleans) in the empty slots; its
  argument `semantic` is the tag of its output.
- Every graph output must have a semantic tag, so evaluators and output sinks know what it is.
- Optional outputs are computed only when something consumes them.

## 5. Node kinds

| Kind | Purpose | Reference executor |
|---|---|---|
| `module` | a step of the forward pass | runs |
| `split` | one item to many (faces in an image, patches) | runs |
| `merge` | many items back to one | runs |
| `loop` | iterative computation | validated only |
| `graph` | a published component of a stack | inlined before the graph is built (Section 9) |
| `external` | a call to an external engine (VLM generation) | runs, in-process (since v0.0.4; see [VLMs](../guides/vlm.md)) |

## 6. Versions

- A registered node type carries a version: `cls.LinearHead@1`. A released version is frozen;
  a change of behavior is a new version, and the old one keeps loading.
- A type written without a version resolves to the latest one with a warning. Saved models
  always record the versions they use (`tysirai.json`).
- The document itself is versioned by `schema`. Loading migrates older versions in memory and
  never rewrites the file; `tysirai validate --migrate` prints the migrated document.

## 7. The `runtime` section

```json
"runtime": {
  "edges": {"act:out": {"policy": "BATCH", "max": 64, "timeout_ms": 5}},
  "placement": {"head": "cpu"}
}
```

It describes how a graph is served (devices, placement, link policies `FIFO`, `LIFO`,
`CONSTANT`, `BATCH`, `BROADCAST`, taps). It never changes what the graph computes.

| Setting | Today |
|---|---|
| `placement` | Works: `tysirai run` and the server put the nodes on these devices (Section 7.2). |
| `edges` | Works in the stream mode and in the server (Sections 7.1 and 7.3). |
| `taps`, `nodes`, `devices`, `deterministic` | No effect yet. They are checked and kept in the file, and a run that has one of them gives a warning with its name. |

The names in `edges`, `taps`, `nodes` and `placement` are checked when the graph is built: an
unknown node, component or port is an error.

### 7.1 The `stream` mode

`tysirai.runtime.stream.StreamExecutor` runs a graph on a stream of inputs, for example the
frames of a video or a camera.

```python
from tysirai.core.graph import Graph
from tysirai.runtime.stream import StreamExecutor

stream = StreamExecutor(Graph.build(document), executors={"front": ["det", "align"]})
for outputs in stream.run({"images": frame} for frame in frames):
    ...
stream.set_param("det", "max_size", 480)  # applied before the next step of "det"
```

1. **Executors.** Each executor is one thread. `executors` groups nodes; a node not listed gets
   an executor of its own. Inside an executor, nodes run in order with direct values. An
   executor reads only from earlier executors.
2. **Links.** Between executors, each value goes through a link with the policy of its
   producer key (`node:port`, or the name of a graph input; in a pipeline file also the output of
   a source, as `video:images`) in `runtime.edges`. `FIFO` (the
   default, size `max` or 8) waits when full and loses nothing. `LIFO` (size `max` or 1) keeps
   the newest items, drops the older ones and counts them (`stream.dropped()`); a `LIFO` key
   must be read by one executor only, since two readers would drop different items and a node
   that joins their paths would wait for an item that one of them dropped. When the graph runs a
   merge, a `LIFO` key must not carry the rows of a split (a key whose producer has a unit),
   since the merge would miss the dropped rows of its item; drop whole items before the split
   instead. For the same reason a `CONSTANT` key cannot carry those rows or feed the merge. `CONSTANT`
   holds the last value. `BROADCAST` gives each consumer every item. `BATCH` is lossless; its
   executor takes up to `max` items (8 by default) when `max` are ready or `timeout_ms` (10 by
   default) has passed since the first one came (item 6).
3. **Same outputs.** The nodes are built by the reference executor. On lossless links, `run`
   yields the outputs of the reference executor, input by input and in order. Every item
   carries the number of its input, so a node that reads two paths gets values of the same
   input even when one path dropped items. An executor that reads no streaming key (its
   nodes have no inputs, or read `CONSTANT` keys only) runs on the first values of its
   constants, then each time one of them is put again; without inputs, it runs once. Its
   outputs have no input numbers, so the keys that others read from it must be `CONSTANT`.
   The graph outputs must read at least one streaming key.
4. **Control.** `set_param(node, name, value)` sets an attribute of a built node; its executor
   applies it between two steps. It has an effect only on attributes that the node reads at
   each step. `swap_constant(key, value)` replaces the value of the `CONSTANT` link
   `key` in the running stream: each executor that reads it gets `value` from its next step,
   and later values of the producer are ignored until the run ends.
5. **Errors.** A failing node stops every executor, and `run` raises `ExecutionError`.
6. **Batches.** An executor that reads a `BATCH` key concatenates the values of the items of a
   batch along their first dimension (tensors, or lists), runs its nodes once, and splits each
   output back per item by the sizes of the inputs; each item goes on with its own number.
   When the items of a batch have several shapes after the first dimension (images of two sizes,
   for example), the nodes run once per shape, and the items still go on in their order.
   This is right only for nodes whose row i depends on row i of the inputs alone, with as
   many rows (`Node.rowwise`), so every node of a batching executor must be rowwise: a node
   that pads to the largest item (such as a detector that pads its boxes) or that turns images
   into faces is refused. With rowwise nodes on lossless links, the outputs are those of the
   reference executor, up to the numerics of a larger batch. A batching executor batches one
   key. Its other streaming keys are joined to the items of the batch by their number and
   merged in the same way; each must have the rows of the batch key, item by item, and an item
   that one of them dropped (a `LIFO` path) is left out of the batch. A joined key without a `max`
   of its own holds two batches, as the `BATCH` key does; with a `max` smaller than the batch it
   can fill first and stop their common producer, so each batch waits for its timeout, and a
   warning says so when the executor is built. A `CONSTANT` key it reads
   gives one value per batch, as is, which its rowwise nodes apply to every row. The graph
   outputs cannot read a `BATCH` key; items of
   several dtypes or devices, or an output whose first dimension is not the batch's, stop
   the run. With gradients on, the items of a batch share one forward graph. `stream.batched()` gives, per key, the number of
   batches, their items, the largest batch, the time they waited and the groups of one shape
   that ran: many more groups than batches means that mixed shapes keep the runs small.

### 7.2 Placement

`runtime.placement` puts nodes on devices, for example the age model on one GPU and the
recognition model on another:

```json
"runtime": {"placement": {"age": "cuda:0", "embed": "cuda:1"}}
```

1. A key is a node, or a component of a stack: a component names all its inlined nodes
   (`<component>__<node>`, Section 9). The longest matching key wins.
2. `Executor.place(placement, default)` moves each node to its device, and the nodes not named
   to `default`. From then on the inputs of a placed node, and of every node with weights or
   buffers, are moved to its device before it runs (the transfer at the link, also inside lists
   and dicts), in eager and stream mode alike. So the outputs are
   those of one device, up to the numerics of each device.
3. `tysirai run` applies the placement of the pipeline file and `--place NAME=DEVICE`, which
   overrides it; the other nodes run on `--device` ([pipelines](../guides/pipelines.md)).
4. An unknown node or component, or a device that is not available, is refused before the
   run starts.
5. Placement moves the PyTorch weights of a node and its inputs. A node whose engine is not
   PyTorch runs where its engine runs: the YuNet detector and the eDifFIQA quality net of the
   face pack run on the CPU through OpenCV, wherever they are placed.
6. A model built with `tysirai.build` does not apply `runtime.placement` by itself: call
   `model.executor.place(...)`, as `tysirai run` does.

### 7.3 The `serve` mode

`serve` runs one graph for many clients at once. Each request is one item of the stream
executor (Section 7.1), so a `BATCH` link gathers the items of several requests before a node,
runs it once and gives each request its own rows back:

```python
from tysirai import build
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.runtime.serve import Server

model = build("examples/stacks/face_age_all.json")
batch = {"every:faces": EdgeSpec(policy="BATCH", max=32, timeout_ms=5)}  # faces of all clients
with Server(model, device="cuda", edges=batch) as server:
    outputs = server.infer({"images": image}, timeout=10)  # from any number of threads
```

1. `submit(inputs)` returns a future with the outputs of that request; `infer` waits for them.
   On lossless links, each request gets the outputs of the reference executor on its inputs,
   up to the numerics of a larger batch. Requests of different sizes can share a batch; the
   nodes then run once per size.
2. Placement: `runtime.placement` of the graph, with `place` on top, as `tysirai run` does
   (Section 7.2); without a placement, `device` moves the whole model. The inputs of each
   request go to the device of the model.
   The server puts the model in evaluation mode (`eval`), as `tysirai run` does: dropout is
   off and batch normalization uses its running statistics, so a request does not change
   the answer to the others in its batch.
3. Limits: at most `max_pending` requests are in the server, queued or running (a cancelled
   request holds its place until it leaves the queue); `submit` waits for a place up to
   `wait` seconds, then raises `Busy`. `timeout` bounds the whole request, the wait for a
   place included: a request whose `timeout` expires before it starts is not run, and a
   result that comes after it is dropped; the request fails with `TimeoutError`.
4. Every request gets its own answer: `LIFO` links (they drop items) and `CONSTANT` links
   (they give one request's value to the next ones) are refused, and result tensors are
   copied per request. These checks run before the placement moves the model.
5. `submit` checks each input against its input port and the input ports of the nodes that
   read it (a tensor, or a list of tensors where the graph accepts ragged items; its number
   of dimensions, its fixed sizes and its dtype; text as a list of strings; a chat as a list
   of conversations, each a list of messages with a `role`) and refuses a malformed request
   with `ValueError`, so it never enters the stream. So are inputs with different batch sizes
   that one node reads row by row. A node error fails its request only, with an
   `ExecutionError` that gives the reason (also in the log of `tysirai.runtime.serve.server`);
   the other requests go on. When a batch fails, its requests run again one by one, and only
   those that fail alone get the error; this is safe, since the nodes of a batch are rowwise.
   A result that cannot be copied fails its request only. `close` answers the queued requests, then stops; a `submit` that races with `close`
   is either queued before it or refused.
6. `server.batched()` gives the batches of the `BATCH` links, as in `stream`.
   `scripts/serve_benchmark.py` measures a stack with N clients against one client in eager.
7. The callbacks of a future run on the server thread, after the place of the request is
   freed (a callback may submit again, without waiting: at capacity it gets `Busy`): keep
   them short, and never wait in one for another request of the same server. `close` also
   wakes the clients waiting for a place. A node that keeps state across items (a tracker)
   sees the requests of every client as one stream: serve such a graph to one client. After an
   `ExecutionError`, its state may or may not include the failed request: to retry a request
   on a clean state, build the model again and serve the new model (a new server on the same
   model keeps the state of its nodes).
8. Input lists are copied at `submit` (shallow); input tensors are not: the graph may read
   them until the future of the request is done, even after a `TimeoutError`, and a tensor
   changed before then is not the one `submit` checked. Do not change or refill an input
   buffer before then; `infer` does
   not give that future, so use `submit` when a buffer is reused. On a GPU, a done future
   means the work was queued on the stream of the server: before a read of an output or a
   write of an input on another CUDA stream, synchronize (`tysirai.devices.synchronize`).
   An input made on another CUDA stream must be ready (synchronized) before `submit`. A
   request that ends in `TimeoutError` may have run: a stateful node may include it.
9. Python only for now: no network server.

## 8. Saved models

`GraphModel.save_pretrained(folder)` writes:

| File | Content |
|---|---|
| `config.json` | the graph document, current schema version |
| `model.safetensors` | the weights |
| files of nodes | what a node writes with `save_files`, for example a network in the format of another framework |
| `tysirai.json` | framework version, schema version, node types used, SHA-256 of the other files, and for a stack its `components` (Section 9) |

`GraphModel.from_pretrained(folder)` checks every checksum before reading, and never loads
pickle files. Like `tysirai.load`, it allows only registered node types and plain `torch.nn`
classes unless `trust_code=True`. So do `tysirai.core.graph.validate`,
`tysirai.core.compose.check_stack` and `tysirai.core.shapes.preview`. `Graph.build(document)` and
`GraphModel(document)` do not check it: they import what the graph names, so use them only for a
graph that you trust.

A node class can keep files of its own in the folder with two methods: `save_files(folder)`
writes them and returns their names, and `load_files(folder)` reads them after the weights. A
node that `fetches` writes the files that it needs beside its weights with `save_all_files(folder)`,
which `save_pretrained(full=True)` calls. A name is a path inside the folder (`params/weights.npz`): an absolute path, `..`, a backslash, a
link that leads outside and the names of our own files (the table above, `tysirai_card.yaml`,
`training.json`, `generation.json`, `layers.json`, `manifest.json`, `README.md`, `LICENSE`) are
refused, and so is a file that two nodes write. A stack and a probe copy these files with the weights. A recipe cannot train a model
with such a node yet, because a checkpoint holds tensors only.

## 9. Stacks

A stack attaches published components into one model. A node of type `graph` names a model in `source`: a pinned name (`tysirai/CRNN-STR@v1`), a `file://` folder, or a slot (`${detector}`). Its `inputs` bind the inputs of that model, and the public outputs of the model are read as `<node>:<public output>`: the node name ends at the first colon.

```json
{
  "schema": "graph/1",
  "inputs": {"images": "image"},
  "slots": {"detector": "tysirai/<face-detector>@v1", "age": "tysirai/<age-model>@v1"},
  "nodes": {
    "det": {"type": "graph", "source": "${detector}", "inputs": {"images": "images"}},
    "age": {"type": "graph", "source": "${age}", "inputs": {"faces": "det:faces"}}
  },
  "outputs": {"age:years": "age:age:years"}
}
```

1. `tysirai.build(document, slots={"detector": "..."})` loads each component with `tysirai.load` (same `trust_code` rule) and fills or replaces the slots of the document.
2. The components are inlined: the nodes of `det` become `det__<node>`, so the executor and the checks see one flat graph. A component whose ports do not fit the stack (types or semantic tags) is refused when the flat graph is built.
3. Each component keeps its weights, copied into its inlined nodes; `model.components` lists the model of each component. A node that fetches its own weights on first use (`age.MiVOLO@1`) does not hold them in the state dict, so a saved stack with it still needs that repository or the cache.
4. `save_pretrained` writes the flat graph and all the weights, so a saved stack loads, runs and hashes like any model. `components` in `tysirai.json` keeps, for each component, its `model`, its `slot` and its `provenance` (host, revision, SHA-256 of the files), and a loaded stack has them again in `model.components` and `model.component_provenance`. A component from a local folder is written as `local` with the SHA-256 of its files, never with its path. `changed: true` says that its weights in the stack are not those of the component any more, for example after a training. A stack inside a stack has one entry, and its own components are in the files of its version.
5. The public params of a component are exposed as `<node>.<param>`; a stack param with the same name is refused. The `args` of a component node set them (`"args": {"crop_size": 112}`): an unknown name is an error, and so is a value that the weights of the component do not fit.
6. The `runtime` section of a stack is kept when it is flattened. A producer key in `edges` or `taps` that reads a component output (`det:face:boxes`) becomes the inlined node that produces it (`det__yunet:boxes`); a `placement` key that names a component places all its inlined nodes (Section 7.2); `runtime.nodes` cannot name a component. The `runtime` sections of the components are not read.
7. `tysirai validate` checks a stack with the same rules, except the fit of the weights: it reads the graph of each component and no weight. A component that cannot be read (offline, or not found) is an error of the command, not an invalid graph.

`examples/stacks/face_age.json` is the face stack: a detector slot (`tysirai/YuNet-FaceDet@v1`), the glue node `face.KeepOne@1` that keeps the largest face of each image, `face.Align5@1`, and an age slot (`tysirai/FairFace-ViT-Groups-Age@v1`). `tysirai.build("examples/stacks/face_age.json", slots={"detector": "tysirai/RetinaFace-MobileNet0.25-FaceDet@v1"})` swaps the detector.

`examples/stacks/face_age_all.json` runs the age model on every face: `face.Align5@2` crops all the faces of each image, and the split node `face.EveryFace@2` turns the padded crops into one batch of faces, with the box, the score and the index of the image of each face (output `image`). The age slot is `tysirai/MiVOLO-v2-Age@v1`, so the stack gives an age in years per face (`age:years`).

### 9.1 Oracle components

An oracle replaces a component by the ground truth, so that the error a component causes can be measured: the score of the stack with the component, minus the score with its oracle. A slot filled with `oracle:<public output>=<field>` (several pairs separated by commas) becomes an `eval.Oracle@1` node:

```python
model = tysirai.build("stack.json", slots={"detector": "oracle:face:boxes=box"})
run = tysirai.evaluate(model, protocol)  # the true boxes of the samples in place of the detector
```

1. Only a slot value asks for an oracle: a graph node whose own `source` starts with `oracle:` is opened as any other source.
2. The outputs of the oracle have the port types of the same outputs of the default component of the slot. Only the graph of that component is read, not its weights. The rest of the stack is checked as before. Every output of the component that the stack reads must be given a field.
3. The values are the fields of the evaluation samples (`box` above), which the dataset card declares as layers. The evaluator gives each model call the fields of its samples; a protocol with a dataset without a field the oracles read is refused before any dataset is scored. The values go to the thread that selected them: a call of the same model instance from another thread during the evaluation fails instead of taking them.
4. Out of an evaluation an oracle has no values, and the run fails. Verification protocols do not support oracles yet.
5. Only the caller chooses an oracle: `compose` records the nodes its slots replaced (`GraphModel.oracle_nodes`), and the evaluator refuses a graph with any other oracle node (a published graph cannot ask for the ground truth). An oracle reads no input, so it cannot replace an output that has a unit (per face, for example). The run records the fields it gave (`oracles`), and leaderboards never rank such a run.
6. The complexity of an oracle stack is not measured, and its identity names the oracle, so its runs are never mixed with the runs of the stack. The values are cleared after the run, also when it fails.
7. The values must stack into one tensor per call: a field with one value per sample of fixed size (one box per image), not a list of a varying length.

### 9.2 Modules

A module is a part of a graph without weights, saved on this machine by the Design tab ([page](../guides/ui.md)) and used as one node. The node has the type `graph`, the source `module://NAME@vN`, and its `args` are the settings of the module:

```json
{"type": "graph", "source": "module://block@v1", "args": {"width": 16}, "inputs": {"x": "one:out"}}
```

1. The file is `<home>/modules/<name>/v<N>.json` (`TYSIRAI_HOME`, default `~/.tysirai`), schema `module/1`: `name`, `version`, `doc`, `settings` and `graph`, a `graph/1` document. A setting names one or more arguments (`"width": ["conv.out_channels", "norm.num_features"]`), and its default is their value in the graph.
2. `tysirai validate`, `tysirai.build`, `tysirai train` and the Design tab inline the modules first: the nodes of `one` become `one__<node>`. Each use gets its own new weights. A saved model is the flat graph, so it does not need the module files.
3. The outputs of a module may have no semantic tag; those of the whole graph need one.
4. A module may use other modules and published components, but not itself.
5. A version is never changed. A graph names the exact version; there is no `latest`.
6. A recipe names the nodes of a module by their new names: `loss.logits: one__conv:out`. `train.json` records the modules of the graph (`modules`), and the saved model is the flat graph.
7. The MCP server and the linear probes do not read modules.
