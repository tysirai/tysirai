# VLMs

A vision-language model (VLM) is a graph of three nodes, like any other model: a prompt, the generation, and a parser. The prompt and the parser are in the graph, so they are saved with every run and visible in the configuration.

```bash
pip install "tysirai[vlm]"
```

## 1. A VLM as a graph

```json
{
  "schema": "graph/1",
  "task": "str/recognition",
  "inputs": {"images": "image"},
  "nodes": {
    "prompt": {"type": "vlm.ChatPrompt@1",
               "args": {"text": "Read the word in the image. Answer with the word only.",
                        "name": "str_word_v1"},
               "inputs": {"images": "images"}},
    "generate": {"type": "vlm.External@1",
                 "args": {"model": "<repository>", "revision": "<full commit SHA>",
                          "max_new_tokens": 32, "dtype": "bfloat16"},
                 "inputs": {"chat": "prompt:chat"}},
    "parse": {"type": "str.WordParser@1", "args": {"mode": "extract"},
              "inputs": {"text": "generate:text"}}
  },
  "outputs": {"text:labels": "parse:labels", "text:clean": "parse:clean"}
}
```

## 2. Nodes

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `vlm.ChatPrompt@1` | `images (B, C, H, W)` | `chat` [chat] | `text` (the instruction), `system` (optional system message), `name` (label of the prompt in reports) |
| `vlm.External@1` (kind `external`) | `chat` [chat] | `text` [text] | `model` (repository id), `revision` (full commit SHA), `engine` (`transformers`), `max_new_tokens` (32), `dtype` (`float32`, `bfloat16`, `float16`; default `float32`), `padding_side` (`left`) |
| `str.WordParser@1` | `text` [text] | `labels` [text], `clean (B)` bool [text.clean] | `mode` (`extract` or `strip`; default `extract`) |

1. `vlm.ChatPrompt` builds one conversation per image: the optional system message, then a user message with the image and the instruction. The chat template of the model is applied by its processor in `vlm.External`.
2. `vlm.External` loads the model with `AutoModelForImageTextToText` and `AutoProcessor` from its own repository, at the given commit. Only `safetensors` weights are loaded and no code of the repository is run. Decoding is greedy (`do_sample=False`, one beam); the generation configuration of the repository, at that commit, applies otherwise.
3. The weights are loaded on the first call, on the device the graph was moved to. They are not part of the graph's state dict: the repository and the commit identify them. Complexity reports still count their parameters and bytes.
4. `str.WordParser` turns an answer into one word:
   - `strip`: the answer without the surrounding white space; the protocol's normalization does the rest.
   - `extract`: the first non-empty line; in it, the first quoted span (`"..."`, curly double quotes, `` `...` ``, `**...**`, `'...'`) if there is one, else the text after the last colon; then without the punctuation at both ends.
5. `clean` is true when the answer, without the surrounding white space, is one non-empty token without quotes or punctuation at its ends. The rate of false values over a dataset is the rate of answers that did not follow the prompt.

## 3. Run identity

The run identity holds the hash of the graph (see [Evaluation and runs](evaluation.md)). For a VLM, the graph holds the prompt text, the repository and commit of the model, the generation settings and the parser mode: changing any of them gives another run.

## 4. Not yet supported

1. Serving engines (vLLM, SGLang) through the `runtime` section.
2. Models that need code from their repository (`trust_remote_code`).
3. Sampling and beam search.
