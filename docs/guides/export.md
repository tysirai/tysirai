# Exporting a model

`tysirai export` writes the network of a published model to an ONNX file or a TensorFlow Lite file, with existing converters, and checks the file on the fidelity set of the model. Nothing is retrained.

```bash
pip install "tysirai[onnx,vision,text]"
tysirai export tysirai/CRNN-STR@v1                 # into CRNN-STR-v1-onnx/
tysirai export tysirai/CRNN-STR@v1 --out crnn --json

pip install "tysirai[tflite,vision,text]"
tysirai export tysirai/CRNN-STR@v1 --to tflite     # into CRNN-STR-v1-tflite/
```

The folder gets `model.onnx` (and `model.tflite`) and `tysirai-export.json`.

## 1. What is exported

A graph is more than a network: it resizes and normalizes the images before the network, and decodes its outputs after it (CTC or attention decoding to text, for example). The export takes the part in between, the one that runs as tensors from end to end:

1. It starts at the input of the first node with weights. The nodes before it stay in Python, since they read images of any size.
2. It ends at the tensors that the outputs are made from: from each output of the graph, it steps back over the nodes whose output is not a tensor. Tensors of the network that a later node reads are outputs too.
3. The nodes after it stay in Python.

`--start node:port` and `--end node:port` (repeatable) replace the values found. The first dimension of the input and of the outputs is the batch, of any size.

## 2. The check

The export runs the graph on the inputs of the fidelity set with the network replaced by the ONNX file (ONNX Runtime, on CPU), and compares every expected output, as `tysirai models check` does ([Fidelity sets](../reference/fidelity.md)):

1. labels and text must be equal;
2. floating-point outputs must agree within the tolerance of the card, or within `--atol` and `--rtol` (1e-4 by default), whichever is larger.

When an output differs, nothing is written and the command exits with 1, naming the outputs. `tysirai-export.json` keeps the check: the samples, the tolerance, the largest difference of each output of the network and the result of each output of the graph.

## 3. TensorFlow Lite

`--to tflite` makes the ONNX file and checks it (Section 2), converts it with [onnx2tf](https://github.com/PINTO0309/onnx2tf), and checks the TensorFlow Lite file in the same way, with the interpreter of `ai-edge-litert`.

1. onnx2tf pins exact versions of its dependencies (numpy, onnx, onnxruntime, protobuf), so it runs in its own environment, never in the one of TysirAI: the `onnx2tf` on the PATH (`uv tool install onnx2tf`, Python 3.12 or later), else `uvx` with a pinned version. Without either, the command stops and says so.
2. The input keeps its layout (channels first), so the file reads the same tensor as the ONNX file.
3. The file is run one sample at a time: its input has a batch of 1.
4. Only the float32 file is kept. onnx2tf also writes a float16 file, but the TensorFlow Lite LSTM kernel takes float32 only, so the STR models with a BiLSTM do not run in float16.

## 4. `tysirai-export.json`

| Field | Content |
|---|---|
| `model`, `provenance` | the model, its host, revision and the SHA-256 of its files |
| `file`, `sha256` | the exported file (`model.onnx` or `model.tflite`) and its checksum |
| `onnx` | for TensorFlow Lite: the ONNX file it was converted from, and its checksum |
| `input`, `outputs` | the ONNX names, the graph values they stand for (`node:port`), their shape (`batch` first) and dtype |
| `network` | the nodes in the file |
| `python` | the nodes left in Python, `before` and `after` the network |
| `check` | Section 2, for the exported file |
| `tools` | the versions of tysirai, torch, onnx, onnxscript, onnxruntime and ai-edge-litert, and the onnx2tf used |

To use the file, run the nodes of `before` in Python (or their equivalent), the file, then the nodes of `after`.

## 5. Published models

Exported on CPU from the published models. "Same outputs" is the check of Sections 2 and 3 on the 16 samples of their fidelity sets; the number is the largest difference of the network output.

| Model | Network | ONNX | TensorFlow Lite |
|---|---|---|---|
| `tysirai/CRNN-STR@v1` | `processing:pixels` to `permute_2:out` (CNN, BiLSTM) | same outputs (1.6e-3) | same outputs (1.0e-3) |
| `tysirai/VGG-CTC-STR@v1` | `processing:pixels` to `prediction:out` (CNN, CTC head) | same outputs (2.3e-2) | same outputs (3.1e-2) |
| `tysirai/TPS-ResNet-BiLSTM-Attn-STR@v1` | `processing:pixels` to `prediction:logits` (TPS, ResNet, BiLSTM, attention decoder) | same outputs (6.9e-4) | same outputs (5.9e-4) |
| `tysirai/PARSeq-STR@v1` | | fails to trace: the decoder stops when every sequence has ended, a test on the values | |
| `tysirai/MiVOLO-v2-Age@v1`, `tysirai/RetinaFace-MobileNet0.25-FaceDet@v1` | | nothing to export: no node has torch weights | |

The text decoders stay in Python, so the differences of the logits do not change the text on these samples; a sample whose two best characters are nearly tied can still read differently.

## 6. Without a local install

1. **GitHub workflow.** In the repository, open Actions, then "Export a model", then "Run workflow". Give the pinned model name and the format. The workflow runs `tysirai export` on a GitHub runner (CPU) and keeps the folder (the files and `tysirai-export.json`) as an artifact of the run, named after the model and the format. An export that fails the check fails the run and keeps nothing.
2. **MCP tool.** `tysirai mcp --root FOLDER --allow-export` offers an `export` tool to agents ([MCP server](mcp.md)): `model` (pinned) and `to` (`onnx` or `tflite`). It runs the same export in the background and writes the folder to `exports/<job>/` under the first root; `run_status` gives its progress and, when done, the manifest.

## 7. A demo in the browser

`demos/str` is a static page that reads a word with the ONNX file of `tysirai/CRNN-STR@v1` in the browser, with ONNX Runtime Web; the image is not uploaded. It checks the file against its SHA-256 before it runs it. The steps before and after the network (Section 4, `python`) are written again in `demos/str/recognize.js`: torchvision's float to 8-bit conversion, Pillow's gray conversion and bilinear resize (with the pass order of Pillow 13), and greedy CTC decoding. `tests/unit/test_demo_str.py` checks with Node that it gives the network input of Python value for value. Serve the folder with the exported file next to it and open `index.html?model=model.onnx`.

## 8. Limits of this version

1. TensorFlow SavedModel is not written: onnx2tf writes TensorFlow Lite directly.
2. VLMs are not exported: they run in `transformers` and their size is several GB.
3. A model whose network loops over its own outputs (an attention decoder that reads the character it just gave) may fail to trace; the command names the node.
