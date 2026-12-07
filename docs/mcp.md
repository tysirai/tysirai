# MCP server

`tysirai mcp` starts a [Model Context Protocol](https://modelcontextprotocol.io) server. Agent frameworks that connect to MCP servers (LangGraph through `langchain-mcp-adapters`, the OpenAI Agents SDK, smolagents, LlamaIndex, CrewAI, Claude and others) then use TysirAI models and catalogs as tools. The server is a thin layer over the official `mcp` Python SDK.

```bash
pip install "tysirai[mcp,vision]"
tysirai mcp --root /path/to/images                  # stdio
tysirai mcp --root /path/to/images --http --port 8000   # streamable HTTP on 127.0.0.1
```

`--root` can be given several times. Add the extras of the models you run (`vision` for the STR models, `vlm` for the VLMs, `face` for the face nodes).

## 1. Tools

| Tool | Arguments | Returns |
|---|---|---|
| `search` | `query` (words that must all appear), `kind` (`model`, `dataset`, `protocol`, `board`), `license` | records of the catalogs: datasets with their tasks and license, protocols with their task, boards with their models, and the models of the boards |
| `describe` | `name`: a model (`org/name@v1`), a dataset (`org/name@v1`), a protocol (`pack/name@v1`) or a board | for a model: its card without the file checksums, and its ports (inputs, outputs and parameters, with their types and semantic tags); for the others: their record and the full card or protocol |
| `run` | `model` (`org/name@v1`), `files` (image files under the roots) | per file, the outputs of the model as JSON; the provenance: pinned name, host, revision, the licenses of the code, weights and training data, and the training datasets |
| `validate` | `path` (a graph file under the roots) or `document` (the graph itself) | `valid` and the list of errors; no weight is loaded |

`run` takes models with one image input, such as the STR models and the VLMs. Each file is read as an RGB image and run alone, in `eager` mode, so its output equals the output of the same `GraphModel` in Python. A tensor output with more than 4,096 values is returned as its shape and type only.

## 2. Rules

1. A model name must be pinned: `tysirai/CRNN-STR@v1` or `hf://org/name@v1`. A name without a version, or `@latest`, is refused, since a tool must not change behind the agent. A local model folder is allowed as `file://` under a root.
2. `trust_code` is always false: a graph that names code outside the registered node types and plain `torch.nn` classes is refused, by `run` and also by `describe` and `validate`, before any of that code is imported.
3. Files are read only under the `--root` folders. Paths that leave them (`..`, other drives, links) and URLs are refused, and so is a local model folder with a link that leads out of it.
4. The server is read-only: it does not evaluate, train, publish or change a catalog.
5. Every `run` result carries the licenses of the model (`not stated` for a local model folder without a card). Some weights are non-commercial (for example MiVOLO v2, CC BY-NC 4.0): the agent and the user see it in each answer.
6. There is no authentication, so the HTTP transport binds to 127.0.0.1 only.

## 3. Limits of this version

1. `search` lists the models of the boards. Their licenses are in the card, so `describe` gives them (it downloads the model); `search` by license covers datasets only; asked for models, it says so.
2. `describe` and `run` download a model on first use, then read it from the cache. A loaded model is kept for the next calls of the session; calls on one model run one at a time.
3. The design (`TYSIR.md`, Section 7.7) lists the later tools: `evaluate` and `run_status` behind `--allow-evaluate`, one tool per model with schemas from its ports, stream sessions, and composition.

## 4. Example with the SDK client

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
