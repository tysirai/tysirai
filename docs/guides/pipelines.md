# Pipelines

A pipeline is one graph file that also reads the video and writes the results: a source node, the model nodes, and sink nodes. It runs with one command, with no Python to write:

```bash
tysirai run examples/pipelines/face_age_video.json --set video.path=clip.mp4
tysirai run examples/pipelines/face_age_video.json --set video.path=null --set video.camera=0 --stream
tysirai run examples/pipelines/face_demo_full.json --set video.path=clip.mp4 --do "gallery people/"
```

## 1. The file

A pipeline file is a graph file (`schema: graph/1`, [graph format](../reference/graph-format.md)) without `inputs` and `outputs`:

1. **One or more source nodes.** Their outputs are read as `<source>:<port>`, for example `video:images`.
2. **Model nodes**, as in any graph, including `"type": "graph"` nodes with slots.
3. **One or more sink nodes.** They read model outputs (`age:age:years`) and source values (`video:time`).

`tysirai run` takes the source and the sinks out before it builds the graph. The source outputs that model nodes read become the graph inputs (`video:images` becomes the input `images`), and the values that sinks read become graph outputs. The graph itself, its executors and its evaluation are unchanged. `tysirai validate` checks graph files only, so a pipeline file is checked when `tysirai run` reads it.

## 2. Sources

| Type | Arguments | Outputs |
|---|---|---|
| `io.Video@3` | as `io.Video@2` | as `io.Video@2`; `time` is the real time of the frame |
| `io.Video@2` | `path` (a file) or `camera` (a number or a stream URL); `every` (keep one frame in N, 1); `limit` (at most N frames); `realtime` (true) | `images` (`1, 3, H, W` uint8 RGB, input type `image`), `frames` (the frame index, input type `frame_index`); for sinks only: `time` (seconds) and `index` |
| `io.Video@1` | as `io.Video@2` | as `io.Video@2`; a camera is not opened for its rate, which is given as 30 |

`io.Video@2` reads the frame rate of a camera from the capture that then gives the frames, so a sink that takes the rate of the source (`io.VideoWriter@1` without `fps`) records at the rate of the camera. `io.Video@1`, as released in 0.1.1, gives 30 for every camera; it still works unchanged. To move a pipeline file to the camera rate, change its source type to `io.Video@2`; for a file source the two give the same items and rate.

**The time of a frame.** `io.Video@1` and `io.Video@2` give `time` as the index over the frame rate that the source declares. It is right only for a file with a constant frame rate: phones and screen recorders often write a variable one, and a camera can deliver another rate than it declares. Use `io.Video@3` when the log is joined with other data:

1. For a file, `time` is the timestamp of the frame in the file. A frame without a later timestamp than the one before gets that time plus one frame.
2. For a camera, it is the seconds since its first frame, on the clock of the machine, when the frame is read. Without `--stream`, the camera is read between two calls of the model, so a frame that waited in its buffer gets a late time; use `--stream` for a camera.
3. The header of the log says where the times come from, as `"time": "timestamps"` or `"time": "clock"` (one per source with several sources). A header without it means the frame rate.

With `realtime`, a file is read at its own frame rate in `--stream` mode, as a camera would give it.

Several sources (two cameras, for example) are read in lockstep: each item has one frame of every source, and the run ends with the shortest one. Their graph inputs are named `<source>_<port>` (`left:images` becomes the input `left_images`); with one source the name is the port, as before. A file source paces the items at the latest time of the item, and the frame rate given to the sinks is the lowest of the sources.

## 3. Sinks

| Type | Arguments | Inputs |
|---|---|---|
| `io.JSONL@1` | `path`; `rows` (one line per row of this input); `header` (true) | any; tensors are written as lists, NaN as null |
| `io.JSONL@2` | `path`; `rows` (the list of the inputs with one value per row); `header` (true) | as `io.JSONL@1`; one number of a tensor is written as a number |
| `io.VideoWriter@1` | `path`; `fps` (the frame rate of the source; 30 for a camera of `io.Video@1`, and for one of `io.Video@2` that gives none or whose first open fails, so give it for a camera that may start late); `label`; `resize` (`fit` or `error`) | `images`, and to draw, `boxes` (`N, 4` as x, y, w, h) and label fields |
| `io.VideoWriter@2` | as `io.VideoWriter@1` | as `io.VideoWriter@1`; each frame at its `time` |
| `io.Window@1` | `title`; `label` | as `io.VideoWriter@1`; `q` in the window ends the run |
| `face.DemoLog@1` | `path`; `min_quality`; `gallery` (the gallery node, `gallery`) | `frame`, `time`, `track`, `box`, `score`, `age`, `quality`, and `identity`, `similarity`, `gallery`: one line per face, as the [face demo](../packs/face/demo.md) log |
| `face.DemoVideo@1` | `path`; `fps`; `min_quality`; `gallery` | `images` and the inputs of `face.DemoLog@1` but `frame` and `time`: the face demo video |
| `face.DemoVideo@2` | as `face.DemoVideo@1` | as `face.DemoVideo@1`; each frame at its `time`, as `io.VideoWriter@2` |

1. The header line of `io.JSONL@1` gives the pipeline file, the tysirai version, the mode, the `--set` values (a URL without its user, password, query and fragment), the frame rate and, per component, its model with the host, revision and SHA-256 of its files.
2. With `rows`, an input with as many rows as the `rows` input is split, one value per line, and the other inputs are repeated on every line. This goes wrong when the length of another input happens to be the number of rows, such as a size (height, width) in an image with two faces; `io.JSONL@1` warns when it splits an input in some images only. In a new pipeline use `io.JSONL@2`: `rows: [track, box, age]` are split, all others are repeated, and rows of different lengths stop the run. An image without rows has no line in both.
3. `label` is a Python format string over the other inputs of the sink, one value per box, for example `"#{track} {age:.0f}y"`. A missing value is NaN.
4. `face.DemoLog@1` and `face.DemoVideo@1` come with the face pack. Their rows are those of `scripts/face_demo.py`: `time` to 0.001 s, `box` and `age` to 0.1, `score`, `quality` and `similarity` to 0.001. `age` is null below `min_quality`. `identity`, `similarity` and `gallery` are written once a gallery is set, with the names of the `gallery` node. The header adds `gallery_people` (the people of the gallery in use at start) and `min_quality`. A face sink whose `identity`, `similarity` or `gallery` input does not read the node named by its `gallery` argument is refused before any sink opens, since it writes the names of that node.
5. `io.VideoWriter@1` writes one frame per item, one after the other, so a video made with `--stream` plays too fast when frames were skipped. `io.VideoWriter@2` keeps the output rate `fps` constant and places each frame at the `time` of its item: a frame is repeated until the next one, also over a long pause, and of two frames nearer than one output frame the later one is kept. The video then lasts as long as the source and agrees with the `time` of the log. The MCP server takes `io.VideoWriter@1` only.
6. A video has the size of its first image. With `resize: fit` (the default), an image of another size is scaled to fit and the rest is black, with one warning; boxes and labels are drawn before. With `resize: error` the run stops and names the image and both sizes. The face sinks use `fit`.

## 4. Running

1. `--set NODE.ARG=VALUE` changes a node argument; the value is read as JSON when it parses (`video.camera=1`, `video.limit=100`), as text otherwise (`video.path=clip.mp4`). It is repeatable.
2. `--slot NAME=MODEL` replaces a component, as in `tysirai.build`.
3. A sink path that is the source file, the pipeline file or the path of another sink is refused before anything is opened. Other paths are written as given: a pipeline file chooses what it reads and writes, so run only pipeline files you trust, as you would a script.
4. `--device` chooses the device (by default the first accelerator, [installation](../start/installation.md)).
5. Without `--stream`, every frame goes through the graph, one after the other. With `--stream`, each node runs in its own thread and the image input keeps only the newest frame, so the frames the graph cannot follow are skipped. The nodes that read the image, and the nodes between them, share one thread so that they work on the same frame. The other source values (the frame index) are queued, so a node that joins them with the image path gets the values of the same frame.
6. In `--stream` mode, type a command and Enter while it runs: `pause`, `resume`, `cancel` (no new frame is read; the frames in flight finish and the sinks close as at the end of the video), `set NODE.ARG VALUE` (for example `set det__detect.score_threshold 0.8`), `swap KEY VALUE` (the `CONSTANT` link `KEY` holds the JSON value as a tensor for the rest of the run, whatever its producer sends; a swap before the first value of the link waits for it, in order with the other swaps, at most 16 at a time, while the other commands are still read; the swaps still waiting at the end of the run or at a cancel are dropped), or a command of a pack (a pack cannot register one of the names above). `set` refuses a value of another kind than the one it replaces (text for a number), and in `--stream` mode it is applied before the next step of the node, so it says `queued`. A wrong command is ignored with a message.
7. `--place NAME=DEVICE` puts a node or a component on a device, for example `--place age=cuda:1` to run the age model on a second GPU; it adds to and overrides `runtime.placement` of the file ([graph format](../reference/graph-format.md), Section 7.2). It is repeatable; the other nodes run on `--device`.
8. `--do "COMMAND"` runs a command once, after the graph is built and before any sink opens; a refused one stops the run, so no log is truncated. It is repeatable and works in both modes.
9. The face pack adds `gallery DIR` (a new gallery from `DIR/<name>/` photos, as `--gallery` of the [face demo](../packs/face/demo.md), with the same checks; use it only with people who agreed in writing) and `threshold X` (the score threshold of the detector, in (0, 1); `queued` in `--stream` mode, as `set`). A `--do` command is applied at once, before the stream starts. A pipeline that takes a gallery declares the outputs `identity`, `similarity` and `gallery` of its `gallery` node, as `examples/pipelines/face_demo_full.json` does.
10. At the end, the command prints the number of frames read, processed, skipped and read while paused, and why the run ended: `end of file`, `limit`, `cancelled` (a command, a signal, `q` in the window), `file incomplete`, or `end of source` for a source of a pack that gives no reason. With several sources, it is the end of the source that stopped first. Two ends are not a normal success:
    1. **A lost camera.** A camera (or a stream URL) that stops giving frames before `limit` ends the run with an error and exit code 1. The sinks close first, so the video and the log written so far can be read. It is not opened again.
    2. **A cut file.** `file incomplete` means that a file gave fewer frames than its header announces (by more than 2 frames and 2 %) and stopped before the duration of the header, since some containers give the number as an estimate. The run ends with exit code 0 and a warning with both numbers. A container that announces no number of frames cannot be checked.
11. Ctrl+C, SIGTERM (`kill`, a scheduler) and SIGHUP (a closed terminal) end a run with its sinks closed, so the video and the log written so far can be read. SIGKILL cannot be handled.

## 5. Before a run: `tysirai doctor`

```bash
tysirai doctor examples/stacks/face_demo.json --device cuda:0 --input clip.mp4 --fps 30
```

The doctor checks the machine and a stack, and prints one line per check (`ok`, `warn` or `fail`), with a fix for each one that is not `ok`. It changes nothing on the machine, except that building the stack may download its components and weights into their caches, and exits with 1 when a check fails (`--json` for a machine-readable list). `--place NAME=DEVICE` takes the placement the run will use, so the weights are checked on the device of each node.

1. **Machine:** Python, PyTorch, the device (it must hold a tensor), the free memory of each GPU, the CPU threads, the free disk in the model cache.
2. **Graph:** code that runs when the stack is built needs `--trust-code`, checked before any node type is resolved; then the stack validates without weights.
3. **Packages:** the stack is built (its components are downloaded into the cache); a missing module is reported with the extra that gives it, for example `pip install "tysirai[tracking]"`.
4. **Resources:** the size of the weights against the free memory of the device. A node that loads its own weights (the age model, for example) downloads them here into its own cache, which the disk check does not measure. The `runtime.placement` of the stack is applied, as in a run.
5. **Input:** `--input` (a video file or a camera number) gives a frame; without it, a black frame of 640 x 480 is used, so the nodes after the detector see no face.
6. **Dry run:** the frame goes through the stack, node by node, on the device; the time per frame and the slowest nodes are printed. With `--fps`, a stack slower than that rate gets a warning with the share of frames `--stream` would skip and a fix (`--every N`, another slot, or `--place`).
7. **Output:** an MP4 video can be written with OpenCV.

When the device is not available or not known to PyTorch, the doctor still checks the graph and the packages, on the CPU, then stops. A stream URL given to `--input` is shown without its user, password and query. An unknown placement key, or an input that cannot be read, stops the doctor before any weights are loaded onto a device. A model with a device map (for example a VLM with `device_map: auto`) is loaded through that map to measure it, so it may use any GPU the process can see; on a shared machine, limit the visible GPUs (`CUDA_VISIBLE_DEVICES`) first. Without an input to run, such a model is not loaded and the resources check warns.

## 6. Not yet

1. One source per pipeline.
2. Sources and sinks run in the thread of the command, not in executors of their own; placement ([graph format](../reference/graph-format.md), Section 7.2) places graph nodes only.
3. Results over HTTP come with the serve mode ([#241](https://github.com/tysirai/tysirai/issues/241)).
