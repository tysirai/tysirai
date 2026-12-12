# Pipelines

A pipeline is one graph file that also reads the video and writes the results: a source node, the model nodes, and sink nodes. It runs with one command, with no Python to write:

```bash
tysirai run examples/pipelines/face_age_video.json --set video.path=clip.mp4
tysirai run examples/pipelines/face_age_video.json --set video.path=null --set video.camera=0 --stream
```

## 1. The file

A pipeline file is a graph file (`schema: graph/1`, [graph format](graph-format.md)) without `inputs` and `outputs`:

1. **One source node.** Its outputs are read as `<source>:<port>`, for example `video:images`.
2. **Model nodes**, as in any graph, including `"type": "graph"` nodes with slots.
3. **One or more sink nodes.** They read model outputs (`age:age:years`) and source values (`video:time`).

`tysirai run` takes the source and the sinks out before it builds the graph. The source outputs that model nodes read become the graph inputs (`video:images` becomes the input `images`), and the values that sinks read become graph outputs. The graph itself, its executors and its evaluation are unchanged. `tysirai validate` checks graph files only, so a pipeline file is checked when `tysirai run` reads it.

## 2. Sources

| Type | Arguments | Outputs |
|---|---|---|
| `io.Video@1` | `path` (a file) or `camera` (a number or a stream URL); `every` (keep one frame in N, 1); `limit` (at most N frames); `realtime` (true) | `images` (`1, 3, H, W` uint8 RGB, input type `image`), `frames` (the frame index, input type `frame_index`); for sinks only: `time` (seconds) and `index` |

With `realtime`, a file is read at its own frame rate in `--stream` mode, as a camera would give it.

## 3. Sinks

| Type | Arguments | Inputs |
|---|---|---|
| `io.JSONL@1` | `path`; `rows` (one line per row of this input); `header` (true) | any; tensors are written as lists, NaN as null |
| `io.VideoWriter@1` | `path`; `fps` (the frame rate of the source); `label` | `images`, and to draw, `boxes` (`N, 4` as x, y, w, h) and label fields |
| `io.Window@1` | `title`; `label` | as `io.VideoWriter@1`; `q` in the window ends the run |

1. The header line of `io.JSONL@1` gives the pipeline file, the tysirai version, the mode, the `--set` values (a URL without its user, password, query and fragment), the frame rate and, per component, its model with the host, revision and SHA-256 of its files.
2. With `rows`, an input with as many rows as the `rows` input is split, one value per line, and the other inputs are repeated on every line.
3. `label` is a Python format string over the other inputs of the sink, one value per box, for example `"#{track} {age:.0f}y"`. A missing value is NaN.

## 4. Running

1. `--set NODE.ARG=VALUE` changes a node argument; the value is read as JSON when it parses (`video.camera=1`, `video.limit=100`), as text otherwise (`video.path=clip.mp4`). It is repeatable.
2. `--slot NAME=MODEL` replaces a component, as in `tysirai.build`.
3. A sink path that is the source file, the pipeline file or the path of another sink is refused before anything is opened. Other paths are written as given: a pipeline file chooses what it reads and writes, so run only pipeline files you trust, as you would a script.
4. `--device` chooses the device (by default the first accelerator, [installation](installation.md)).
5. Without `--stream`, every frame goes through the graph, one after the other. With `--stream`, each node runs in its own thread and the image input keeps only the newest frame, so the frames the graph cannot follow are skipped. The nodes that read the image, and the nodes between them, share one thread so that they work on the same frame. The other source values (the frame index) are queued, so a node that joins them with the image path gets the values of the same frame.
6. In `--stream` mode, type a command and Enter while it runs: `pause`, `resume`, or `set NODE.ARG VALUE` (for example `set det__detect.score_threshold 0.8`). A wrong command is ignored with a message.
7. At the end, the command prints the number of frames read, processed, skipped and read while paused.

## 5. Not yet

1. One source per pipeline.
2. Sources and sinks run in the thread of the command, not in executors of their own; placing them is part of [#239](https://github.com/tysirai/tysirai/issues/239).
3. The face demo as one file, with its gallery command, is [#244](https://github.com/tysirai/tysirai/issues/244).
4. Results over HTTP come with the serve mode ([#241](https://github.com/tysirai/tysirai/issues/241)).
