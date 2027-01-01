# Page and HTTP API

`tysirai ui` opens a page in the browser with the catalogs, the boards with your local runs,
the runs of the run store, the datasets and their local copies, and the literature tables. The
page reads everything from the HTTP API of TysirAI (`tysirai api`), which serves the same
functions as the command line (TYSIR decision 62).

```bash
pip install "tysirai[api]"      # or tysirai[ui], which also has the FiftyOne explorer
tysirai ui                      # starts the API on port 8000 if it does not run, opens the page
tysirai ui --port 8010          # another port
```

## 1. What the page shows

1. **Catalog**: models, datasets, protocols and boards, found by words and kind; the record of a
   dataset or a protocol.
2. **Boards**: each board, its models, and the local runs of each model on the protocols of the
   board. The published boards, with ranks and intervals, are on the Hub.
3. **Runs**: the runs of the run store, and the metrics of one run per group of datasets.
4. **Datasets**: the datasets of the catalogs, their terms, and the splits found locally by
   `tysirai data scan`.
5. **Literature**: the results that papers report on a topic, filtered by dataset, metric,
   status or words, with the version of the tables ([literature tables](https://tysirai.com/literature/)).
6. **Design**: a canvas for stacks of models and for new models and for reusable
   modules (Sections 2 to 4).
7. **Jobs**: start an evaluation (a board links each model without a local run to it) or any
   other long command, follow its log, see its result, cancel it.

The page shows no dataset image; the Design tab shows the image that you choose. The samples of a run are shown by the
[prediction explorer](explorer.md) (`tysirai runs show RUN`).

## 2. The Design tab

The tab draws a [`graph/1` document](../reference/graph-format.md): published models and the nodes
between them, the inputs of the graph on the left and its outputs on the right. **Face and age
example** opens `examples/stacks/face_age.json`.

1. **Add**: search the models of the catalogs and the registered nodes, and click one. A model
   that is not in the list is added by its name (`org/name@v1`, or `file://` and a folder of the
   server). A model is placed in a slot, so it can be replaced later.
2. **Link**: drag from an output to an input, or choose the source of each input in the panel of
   the node. An output dragged to `+ new output` becomes an output of the graph. Select a link or
   a node and press Backspace or Delete to remove it. With the keyboard, Tab reaches a node and
   Enter shows its settings.
3. **Change**: select a node to rename it, replace its model, or set its arguments (JSON values;
   an empty field is the default). A replaced model that lacks a port keeps the link, on a port
   in the warning color.
4. **Check**: the graph is checked after each change with the rules of `tysirai validate`, without
   weights, and an error is shown on its node.
5. **Download** the document (JSON), for `tysirai validate` and `tysirai.build`. **Open a file**
   reads one. The design is also kept in the browser until the next one.
6. **Run on an image**: a graph with one input, of type `image`, runs as a job on an image of at
   most about 7 MB. The first run downloads the models. The server deletes the image when the job
   ends; the outputs stay in the record of the job. A large output is given by its shape.

The positions on the canvas are not part of the document. The arguments of a published model are
not listed: set them in the file (`args`, graph format Section 9).

## 3. A new model

The same tab draws a model from blocks and layers, and trains it. **New model example** opens
`examples/image_classifier.json`: the preprocessing, a ResNet-18 of `timm` and a linear head.

1. **Blocks**: the palette groups the registered nodes by their role (backbone, head and others).
   `cls.TimmBackbone@1` takes the name of an architecture of `timm` (`resnet18`,
   `convnext_tiny`) and gives its features for a head; `cls.TimmClassifier@1` has the
   classifier inside. `cls.HubTimmClassifier@1` is that classifier with the weights of one file
   of a Hugging Face repository, given by its commit and its SHA-256: the file is downloaded at
   the first run and is not copied into the saved model. All three need the `vision` extra.
2. **Layers**: a short list of `torch.nn` layers with one input and one output. Another
   `torch.nn` layer is written in the file by its path. A layer has no semantic tag, so an output
   of the graph comes from a registered node, such as `cls.LinearHead@1`.
3. **Shapes**: each output shows its shape and its dtype for inputs of a chosen size. Select the
   box of the inputs to choose it: the channels, height and width of an image, the length of
   tokens, or any shape for an input of type `tensor`. The dtype is chosen where the type does
   not fix it (`tensor`, `features`, `volume`, `audio`); images, faces and videos are `uint8`.
   The sizes stay in the browser and are not written in the graph. The nodes run without weights
   and without memory (the `meta` device of PyTorch). A width or a dtype that does not fit is
   shown on its node; it holds for these inputs, so the graph can still be valid. A published
   model inside the graph, and a node that fetches files, have no shape.
4. **Train**: choose a dataset with a local copy (`tysirai data scan`), its splits, the target,
   the loss and the settings, and press **Start training**. **Precision** is that of the recipe:
   `fp16` and `bf16` train in mixed precision. The server writes `graph.json` and `recipe.json`
   to `<home>/designs/<id>/` (`TYSIRAI_HOME`, default `~/.tysirai`) and starts a job; it needs
   the `train` extra. The weights start from random values. For pretrained weights, augmentation
   or several seeds, add them to the recipe file ([training](training.md)) and run
   `tysirai train`.
5. **Use**: the trained model has a `file://` name, which `tysirai evaluate` and the palette take.

## 4. My modules

A module is a part of a graph that is saved once and used as one node in later designs, for
example a convolution, a normalization and an activation.

1. **Save**: press Shift and drag on the canvas to select nodes, or choose them under **Save as a
   module**. Give the module a name, and name the arguments that each use can change: its
   settings. One name on several arguments sets them together (`width` for `conv.out_channels`
   and `norm.num_features`). The selected nodes are replaced by one node of the module.
2. **Use**: the palette lists the modules under **my modules**. Each use has its own settings and
   its own new weights. A module can be used inside another module.
3. **Versions**: **Open the module** puts it on the canvas, and **Save as the next version** makes
   `v2`. A saved version is not changed, and a design keeps the version it uses until you choose
   another one in the panel of the node.
4. **Share**: a module is a file of this machine (`~/.tysirai/modules/<name>/v1.json`). **Download
   without modules** gives the graph with the nodes of the modules in place, for another machine.
   A model that is trained or saved has no link to the module files.

A module that is opened starts with the sizes that reach its node in the design, so its shapes are
those of this use.

A design names a module as `module://block@v1` ([graph format](../reference/graph-format.md),
Section 9.2). The page does not delete modules: a design that uses a deleted one is not valid any
more.

## 5. The HTTP API

`tysirai api` serves the API alone, for scripts and other programs.

```bash
tysirai api --port 8000
curl -H "Authorization: Bearer $(cat ~/.tysirai/api-8000.token)" http://localhost:8000/api/runs
```

1. Every call needs the token of the server, except `GET /api/health`. The token is made at
   start and written to `<home>/api-PORT.token` (`TYSIRAI_HOME`, default `~/.tysirai`), one
   file per port; it is removed when the server stops. The token is checked before a request
   body is read, and a body is at most 10 MB; a body without `Content-Length` (chunked) is
   refused with 411. The page gets it from the link that `tysirai ui` opens. A body has to be
   JSON (`Content-Type: application/json`, else 415).
2. The endpoints and their arguments are described by `/api/openapi.json` (OpenAPI), which
   needs the token like every endpoint. The server has no `/docs` page: it would load its
   scripts from a CDN on the page that holds the token.
3. A wrong request gives 400, an unknown run, board or item 404, and a failure 500; the
   answer has `error`, the message of the command line, and `problems`.
4. Paths in a request (`validate`, `describe`, `render`) are paths on the machine of the server.
5. The long commands (evaluate, benchmark-latency, export, train, sample, run, doctor, the `models`
   commands, data scan, data overlap, data audit, data make, data download, data extract, data prepare, data init, data folds, protocol check, protocol export, protocol import, runs merge, runs score, runs combine, runs folds, catalog refresh, leaderboard build, report,
   compare, score, sweep, evaluate-checkpoints, evaluate-suite) are jobs. `data publish` is only on
   the command line. A job:

   ```bash
   T=$(cat ~/.tysirai/api-8000.token)
   curl -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" \
     -d '{"name": "tysirai/CRNN-STR@v1", "protocol": "str/benchmark@v1", "limit": 100}' \
     http://localhost:8000/api/jobs/evaluate        # gives the job, with its id
   curl -H "Authorization: Bearer $T" http://localhost:8000/api/jobs/ID   # state, log, result
   curl -X DELETE -H "Authorization: Bearer $T" http://localhost:8000/api/jobs/ID
   ```

   The body has the arguments of the command, by their names in the API reference, except
   `trust_code`: a graph that names other code runs from the command line only. A job runs
   in its own process, one at a time (`tysirai api --max-jobs N` runs N at
   once), and its folder `<home>/jobs/ID/` keeps its state and its
   log, so a job outlives a restart of the API. A cancelled evaluation keeps its saved batches
   and resumes from them when it is started again.
6. A `run` with `"stream": true` is a stream session: it does not wait for the other jobs, and
   it takes the live commands of `tysirai run --stream` (`pause`, `resume`, `cancel`,
   `set NODE.ARG VALUE`, `swap KEY VALUE`, the commands of the packs) by
   `POST /api/jobs/ID/commands` with `{"line": "pause"}`; their answers come in its log. The
   page shows these controls on the page of the session.

7. The Design tab uses `GET /api/nodes` (the node types, with ports and arguments),
   `POST /api/design` (the errors of a graph and the ports of its nodes, also of an unfinished
   graph; with `inputs`, `{"images": {"shape": [3, 224, 224]}}`, also the shapes and dtypes of
   their outputs) and `POST /api/design/run` (`document`, and `image` as base64 text).

## 6. Another machine

The server listens on 127.0.0.1. When the runs and the data are on a GPU server, run the page
there and open it through an SSH tunnel:

```bash
# on the server
tysirai ui --remote             # prints the tunnel and the link with the token
# on your machine
ssh -N -L 8000:localhost:8000 USER@HOST
```

`tysirai api --host 0.0.0.0` opens the API to other machines of the network, with a warning:
the API speaks plain HTTP, so the token can be read on the network: prefer the SSH tunnel.
