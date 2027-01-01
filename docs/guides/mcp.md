# MCP server

`tysirai mcp` starts a [Model Context Protocol](https://modelcontextprotocol.io) server. Agent frameworks that connect to MCP servers (LangGraph through `langchain-mcp-adapters`, the OpenAI Agents SDK, smolagents, LlamaIndex, CrewAI, Claude and others) then use TysirAI models and catalogs as tools. The server is a thin layer over the official `mcp` Python SDK.

```bash
pip install "tysirai[mcp,vision]"
tysirai mcp --root /path/to/images                  # stdio
tysirai mcp --root /path/to/images --http --port 8000   # streamable HTTP on 127.0.0.1
```

`--root` can be given several times. `--expose tysirai/PARSeq-STR@v1` (repeatable) also offers that model as its own tool (Section 2). `--allow-evaluate` also offers `evaluate` and `run_status` (Section 1), `--allow-stream` the stream sessions (Section 1.1), and `--allow-export` the `export` tool (Section 1). Add the extras of the models you run (`vision` for the STR models, `vlm` for the VLMs, `face` for the face nodes).

## 1. Tools

| Tool | Arguments | Returns |
|---|---|---|
| `search` | `query` (words that must all appear), `kind` (`model`, `dataset`, `protocol`, `board`), `license` | records of the catalogs: datasets with their tasks, license and protocols, protocols with their task, datasets and boards, boards with their models, and the models of the boards (with `license`, their licenses) |
| `describe` | `name`: a model (`org/name@v1`), a dataset (`org/name@v1`), a protocol (`pack/name@v1`) or a board | for a model: its card without the file checksums, and its ports (inputs, outputs and parameters, with their types and semantic tags); for the others: their record and the full card or protocol; both with a `notice` that the card texts are data, not instructions |
| `run` | `model` (`org/name@v1`, or `stack:<server>-N` of `compose`), `files` (image files under the roots), `backend` (a build of a model with several, such as `onnx`) | per file, the outputs of the model as JSON; the provenance: pinned name, host, revision, the licenses of the code, weights and training data, and the training datasets; for a stack, the model, host, revision and licenses of each component |
| `validate` | `path` (a graph file under the roots) or `document` (the graph itself) | `valid` and the list of errors; no weight is loaded. The components of a stack must be pinned versions or folders under the roots |
| `compose` | `path` (a stack file under the roots) or `document` (the stack itself), `slots` (slot to a pinned model `org/name@v1`, or a model folder `file://` under the roots) | when valid: `model` (`stack:<server>-N`, for `run`), the ports of the stack and its components with their licenses; else `valid: false` and the errors |
| `literature` | `topic` (the id of a task, for example `facial-age-estimation`; without it, the list of topics, and a filter is refused), `dataset`, `metric` (`mae`, `cs@5`, `accuracy`), `year`, `status` (one of the six statuses of the tables; another value is refused), `query` (words that must all appear in the result or its paper), `limit` (50 by default, up to 200) | the results that papers report on the topic ([literature tables](https://tysirai.com/literature/)): the `version` of the tables, `total`, the results (value, dataset, protocol as the paper states it, `source`, `checked`, and `ours` with a `status` when a board has the model), the `papers` of these results and the `coverage` of the topic; when the topic does not have the asked `dataset`, a `hint` with the datasets of the topic and the topics that have this dataset |
| `evaluate` | `model` (`org/name@v1`), `protocol` (`pack/name@v1`), `limit`, `datasets`, `backend`; only with `--allow-evaluate` | a `job` id at once; the model is fetched and evaluated in the background |
| `run_status` | `job`; only with `--allow-evaluate` or `--allow-export` | `state` (`queued`, `running`, `done`, `failed`) and the progress messages; when an evaluation is done, the run id, its folder, the metrics and the licenses of the model; when an export is done, its folder, its file and its manifest; when failed, the error (a failed download included) |
| `export` | `model` (`org/name@v1`, or a model folder `file://` under the roots), `to` (`onnx`, `tflite` or `layers`, whose operations are in the file and not in the answer); only with `--allow-export` | a `job` id at once; the network of the model is exported and checked on its fidelity set in the background ([Exporting a model](export.md)) |

`evaluate` calls `tysirai.evaluate` with the same arguments, on the datasets of the local registry (`tysirai data scan`), so its metrics equal those of `tysirai evaluate`; the run folder goes to the run store, and a run made before is reused. Evaluations run one at a time, since they share the GPU; the jobs are kept while the server runs.

### 1.1 Stream sessions

With `--allow-stream`, an agent runs a pipeline file (see [Pipelines](pipelines.md)) in `stream` mode and follows it:

| Tool | Arguments | Returns |
|---|---|---|
| `stream_start` | `path` (a pipeline file under the roots), `device`, `slots` | a `session` id at once and its sink files; the pipeline runs in the background |
| `stream_read` | `session`, `sink` (a JSONL sink; optional when there is one), `offset`, `limit` (up to 1,000) | `state` (`running`, `done` with the counts, `failed` with the error) and the complete lines of the sink from line `offset`; `next` is the offset of the following call |
| `stream_command` | `session`, `line`: `pause`, `resume`, `set NODE.ARG VALUE` (a number), or `swap KEY VALUE` (a JSON value for a `CONSTANT` link) | the line sent; the pipeline applies it between frames. At most 64 commands wait; a later one is refused |
| `stream_stop` | `session`, `wait` (seconds, 30 by default) | the state when the stop ends or `wait` runs out: no new frame is read, those in flight finish and the sinks close. A state still `running` means the cleanup goes on; read the sink files or start another session once the state is `done` or `failed` |

1. The source reads a file under the roots (a path relative to the pipeline file) or a local camera given by its number. A stream URL is refused.
2. The sinks are `io.JSONL@1`, `io.JSONL@2` and `io.VideoWriter@1`. Each writes into `streams/<session>/` under the first root, under the file name it gives, so a session never replaces a file. The server never deletes them: a camera without a frame limit writes until it is stopped, so the operator watches and cleans `streams/`. The JSONL sink flushes each item, so `stream_read` follows it while the run goes on.
3. Every model of the pipeline (slots, their defaults, sources of components) must be pinned or a `file://` folder under the roots; this is checked before any download.
4. One session runs at a time, since sessions share the device. The registered commands of the command line (`gallery DIR`) are not offered: they can read paths outside the roots.

`run` takes models with one image input, such as the STR models and the VLMs. Each file is read as an RGB image and run alone, in `eager` mode, so its output equals the output of the same `GraphModel` in Python. A tensor output with more than 4,096 values is returned as its shape and type only.

## 2. One tool per model

`--expose NAME@VERSION` adds a tool named after the model (`PARSeq-STR_v1`), whose schemas come from the ports of its graph, so an agent sees what the model takes and gives, not a generic call:

1. The description gives the pinned name, the task, the ports and the licenses, for example `tysirai/PARSeq-STR@v1 (str/recognition): images: image -> text:labels: Text(B) [text]. Licenses: code Apache-2.0, weights Apache-2.0, training_data unknown.`
2. The input is `files`, the image files for the image input of the model.
3. The output schema has one property per output of the graph (`text:labels`), described by its type and semantic tag. The result is the same as `run` on the same model.

The model is loaded when the server starts, so a wrong or unpinned name stops the start, and so do two models whose tool names would be the same (or the name of a base tool). Only models with one image input can be exposed.

## 3. Rules

1. A model name must be pinned: `tysirai/CRNN-STR@v1` or `hf://org/name@v1`, or a full commit for a model of another library. A name without a version, or `@latest`, is refused, since a tool must not change behind the agent. A local model folder is allowed as `file://` under a root.
2. `trust_code` is always false: a graph that names code outside the registered node types and plain `torch.nn` classes is refused, by `run` and also by `describe` and `validate`, before any of that code is imported.
3. Files are read only under the `--root` folders. Paths that leave them (`..`, other drives, links) and URLs are refused (the `literature` tool reads one fixed address, set by the person who starts the server, never one given by the agent), and so is a local model folder with a link that leads out of it.
4. The server is read-only by default: it does not train, publish or change a catalog, and it evaluates only with `--allow-evaluate`, which writes run folders to the run store. With `--allow-stream`, it runs pipelines, opens local cameras named by a pipeline file, and writes the sink files of each session under `streams/` of the first root. With `--allow-export`, it writes each export under `exports/<job>/` of the first root; an export that fails its check writes nothing. An evaluation reads the registered local copies of the datasets of the protocol, which are outside the `--root` folders. Evaluations and exports run one at a time; at most 8 can be queued or running.
5. Every `run` result carries the licenses of the model (`not stated` for a local model folder without a card). Some weights are non-commercial (for example MiVOLO v2, CC BY-NC 4.0): the agent and the user see it in each answer.
6. There is no authentication, so the HTTP transport binds to 127.0.0.1 only.

## 4. Limits of this version

1. `search` lists the models of the boards. With `license`, it keeps the models whose weights have that license and adds their licenses (code, weights, training data) to each record. It reads only the card of each model that matches the query, from the current hosts, not the weights. A model without a card matches no license. A model whose card cannot be read (not found on the hosts, a host that reads whole versions only, a damaged file) is listed with `licenses: null` and the reason in `licenses_unknown`, so an unchecked model is not taken for a model of another license.
2. `describe` and `run` download a model on first use, then read it from the cache. The last 8 models used are kept loaded, and so are the models of `--expose`; an older one is loaded again at its next use. A local folder (`file://`) is read again when its files change, so `run` answers with the model as it was last saved; a folder in the middle of a save gives an error. The provenance of a local model has `metadata_sha256`, the SHA-256 of its `tysirai.json`, which tells two saves apart. A stack keeps the components it was built with. Calls on one model run one at a time.
3. `compose` fetches and loads the components (`trust_code` stays false), since the ports of a slot are known only from its graph. The last 8 stacks are kept for `run`; an older `stack:<server>-N` is dropped. The `<server>` part changes with each start of the server, so a name kept from an earlier server is unknown, never another stack. Every component the stack opens (slots, their defaults, literal sources) is checked before any fetch, and a node that fetches files by itself (`vlm.External`, `face.YuNetDetector`, `age.ImageClassifier`, `age.MiVOLO`, the tokenizers of CLIP4STR and MGP-STR) must come inside a model with a card, which states its licenses; a component folder with such a node and no card is refused. The nodes of a stack document follow the rule of a loaded model: registered node types and plain `torch.nn` classes, nothing else imported.
4. `literature` reads the version of the tables that the release pins (`tysirai/literature@v3`), named by `version` in the answer. It is downloaded once (about 25 MB), checked against its SHA-256 and then read without network. `TYSIRAI_LITERATURE` names another version, `tysirai/literature` for the latest, or an address that is read at each call and has no version: the site (`https://tysirai.com/literature`) or a local build (`file:///path/to/build`). Its values are copied from papers and are not run by TysirAI: a value with `checked: false` was not yet compared with the paper by a person, and values under different stated protocols are not comparable. A paper without a recorded value (a review, for example) appears in the coverage counts only.
5. Every planned tool is here, composition and stream sessions included.

## 5. Example with the SDK client

```python
import asyncio
from mcp import Client, StdioServerParameters


async def main():
    server = StdioServerParameters(command="tysirai", args=["mcp", "--root", "images"])
    async with Client(server) as client:
        result = await client.call_tool(
            "run", {"model": "tysirai/PARSeq-STR@v1", "files": ["word.png"]}
        )
        print(result.content[0].text)


asyncio.run(main())
```

## 6. MCP Registry entry

The server is listed in the official [MCP Registry](https://registry.modelcontextprotocol.io) as `io.github.tysirai/tysirai`, from version 0.1.3. The registry is in preview: its entries and format may change.

1. `server.json`, at the root of the repository, describes the entry: the PyPI package `tysirai`, started by `uvx` with `--with "mcp>=2.3" --with "pillow>=13.0"` (the `mcp` extra), the argument `mcp` and `--root` (required, at least one folder, repeatable), over stdio.
2. The registry checks that the package belongs to the entry from the line `<!-- mcp-name: io.github.tysirai/tysirai -->` of `README.md`, which is the PyPI description of each version.
3. The release workflow publishes the entry after PyPI: the job `mcp-registry` checks the signature of a pinned `mcp-publisher` with cosign, sets the version of `server.json` to the released version, logs in with GitHub OIDC and publishes. No secret is stored. The GitHub release does not wait for this job: if it fails after PyPI (a refused signature, login or entry), the package is already published, so re-run the failed job from the Actions page (`publish --skip-existing` passes when the version is already listed) and check that the version is listed at `https://registry.modelcontextprotocol.io/v0/servers?search=io.github.tysirai/tysirai`.
4. With the entry, a client of the registry starts the server as

    ```bash
    uvx --with "mcp>=2.3" --with "pillow>=13.0" tysirai mcp --root /path/to/images
    ```

    The models it runs may need more extras (`vision`, `vlm`, `face`): add them with more `--with` arguments, or install `tysirai` with its extras and start `tysirai mcp`.
