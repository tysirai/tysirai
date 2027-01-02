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

To build the network again in another framework by hand, `--to layers` writes [every operation of it](../reference/layers.md).

## 1. What is exported

A graph is more than a network: it resizes and normalizes the images before the network, and decodes its outputs after it (CTC or attention decoding to text, for example). The export takes the part in between, the one that runs as tensors from end to end:

1. It starts at the input of the first node with weights. The nodes before it stay in Python, since they read images of any size.
2. It ends at the tensors that the outputs are made from: from each output of the graph, it steps back over the nodes that give something else than tensors (a decoder that gives a text and its scores), through every value that such a node reads. Tensors of the network that a later node reads are outputs too.
3. The nodes after it stay in Python.

`--start node:port` and `--end node:port` (repeatable) replace the values found. The first dimension of the input and of the outputs is the batch, of any size.

Some published models have a large encoder whose weights are in another repository, with a small head of our own. The file holds both: the encoder is loaded from its repository and exported with the head. Three rules follow:

1. The file is a copy of these weights, so their license also holds for it. The command prints the repository and the license, and `tysirai-export.json` keeps them in `weights_of`.
2. A network that cannot go into the file, such as a face detector that runs in OpenCV, stops the export with the names of its nodes. With `--start` or `--end`, the chosen part is exported, and `left_out` names what is not in the file.
3. A network with more than 1.6 GB of weights is refused. PyTorch writes such weights to a second file, which the export does not keep yet.

## 2. The check

The export runs the graph on the inputs of the fidelity set with the network replaced by the ONNX file (ONNX Runtime, on CPU), and compares every expected output, as `tysirai models check` does ([Fidelity sets](../reference/fidelity.md)):

1. labels and text must be equal;
2. floating-point outputs must agree within the tolerance of the card, or within `--atol` and `--rtol` (1e-4 by default), whichever is larger.

The first sample is also run alone, since a network may treat a batch of one apart. When an output differs, nothing is written and the command exits with 1, naming the outputs. `tysirai-export.json` keeps the check: the samples, the tolerance, the largest difference of each output of the network and the result of each output of the graph.

An equal text or class can hide different scores. When an output of the network differs by more than `--atol` and `--rtol`, the command prints a warning with the largest difference, and `check.differ` names the output. The file is still written.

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
| `precision` | `float32`, `fp16` or `int8` |
| `file`, `sha256`, `bytes` | the exported file (`model.onnx`, `model-fp16.onnx`, `model-int8.onnx` or `model.tflite`), its checksum and its size |
| `onnx` | for TensorFlow Lite, fp16 and int8: the float32 ONNX file it was converted from, and its checksum |
| `calibration` | for int8: the dataset, the split, the seed and the ids of the samples |
| `input`, `outputs` | the ONNX names, the graph values they stand for (`node:port`), their shape (`batch` first) and dtype |
| `network` | the nodes in the file, from the first to the last |
| `weights_of` | for an encoder of another repository: its node, repository, commit, files with their SHA-256, and license |
| `left_out` | the nodes with a network of their own that is not in the file, when `--start` or `--end` was given |
| `python` | the nodes left in Python, `before` and `after` the network |
| `check` | Section 2, for the exported file; `equal` is `false` when an fp16 or int8 file changes an output |
| `tools` | the versions of tysirai, torch, onnx, onnxscript, onnxruntime and ai-edge-litert, and the onnx2tf used |

To use the file, run the nodes of `before` in Python (or their equivalent), the file, then the nodes of `after`.

## 5. Published models

Exported on CPU from the published models. "Same outputs" is the check of Sections 2 and 3 on the 16 samples of their fidelity sets; the number is the largest difference of the network output.

| Model | Network | ONNX | TensorFlow Lite |
|---|---|---|---|
| `tysirai/CRNN-STR@v1` | `processing:pixels` to `permute_2:out` (CNN, BiLSTM) | same outputs (1.6e-3) | same outputs (1.0e-3) |
| `tysirai/VGG-CTC-STR@v1` | `processing:pixels` to `prediction:out` (CNN, CTC head) | same outputs (2.3e-2) | same outputs (3.1e-2) |
| `tysirai/TPS-ResNet-BiLSTM-Attn-STR@v1` | `processing:pixels` to `prediction:logits` (TPS, ResNet, BiLSTM, attention decoder) | same outputs (6.9e-4) | same outputs (5.9e-4) |
| `tysirai/PARSeq-STR@v1` | `processing:pixels` to `model:logits` (ViT, decoder with every step, one refinement) | same outputs (2.3e-5) | not tried |
| `tysirai/MiVOLO-v2-Age@v1`, `tysirai/RetinaFace-MobileNet0.25-FaceDet@v1` | | nothing to export: no node has torch weights | |

The text decoders stay in Python, so the differences of the logits do not change the text on these samples; a sample whose two best characters are nearly tied can still read differently. Section 6 measures it on a whole test set.

## 6. Evaluating the exported file

The check of Section 2 reads a few samples. To know the score of the file that is deployed, evaluate the folder of the export on a protocol, then compare its run with the one of the model:

```bash
tysirai export tysirai/CRNN-STR@v1 --out crnn
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --datasets IIIT5K --device cpu
tysirai evaluate file://crnn --protocol str/benchmark@v1 --datasets IIIT5K
tysirai compare RUN_OF_THE_MODEL RUN_OF_THE_FILE
```

1. The original model is loaded from the address in `tysirai-export.json` (`provenance`), and its network is replaced by the file. The nodes before and after the network run as in the original.
2. The run is refused when the SHA-256 of the file is not the one of `tysirai-export.json`, or when the files of the model are not those that were exported. The export of a local model (`file://`) has no address to load the original from, so it is not evaluated.
3. The run has its own id: the SHA-256 of the file is part of it. It is named `tysirai/CRNN-STR@v1 (onnx export)`, so no board takes it for a run of the model. The engine and its version are in the settings of the run (`onnxruntime 1.32.0`).
4. The file runs on the CPU, and another `--device` is refused. A TensorFlow Lite file runs one sample at a time, whatever the batch size.
5. The training data are those of the original model, so the leak check is the same. The parameters and FLOPs are not measured.

| Model | File | Dataset | Samples | Word accuracy, model | Word accuracy, file | Predictions that differ |
|---|---|---|---|---|---|---|
| `tysirai/CRNN-STR@v1` | ONNX, float32 | IIIT5K of `str/benchmark@v1` | 3000 | 80.20 | 80.20 | 0 |
| `tysirai/CRNN-STR@v1` | TensorFlow Lite, float32 | IIIT5K of `str/benchmark@v1` | 3000 | 80.20 | 80.20 | 0 |

Measured on the CPU of one machine with onnxruntime 1.32.0 and ai-edge-litert 2.4.1.

### 6.1 A smaller file: fp16 and int8

```bash
tysirai export tysirai/CRNN-STR@v1 --precision fp16 --out crnn-fp16
tysirai export tysirai/CRNN-STR@v1 --precision int8 --out crnn-int8 \
  --calibrate tysirai/IIIT5K-STR@v1:train --samples 500 --seed 0
```

The float32 ONNX file is made and checked first (Section 2), then converted with the tools of ONNX Runtime. Both files are kept.

1. `fp16` stores the weights and computes in float16. The input and the outputs stay in float32.
2. `int8` is the static quantization of ONNX Runtime, with one scale per channel of the weights. In a network with layer normalization (the transformers), only the convolutions and the matrix products are converted. It needs the range of each tensor, which it measures on `--samples` images (500 by default) of the split given by `--calibrate`, drawn with `--seed`. Their ids are in `tysirai-export.json`. The model must have one input, the image.
3. A split that a benchmark or a protocol of the catalog tests on, or whose name starts with `test`, is refused: the ranges would be chosen on the test images. This includes a validation split that a protocol scores (`valid` of COCO-Text in `str/benchmark@v1`), and every fold that a cross-validation protocol tests on.
4. These files do not give the same outputs, so a difference on the fidelity set is recorded and does not stop the export. A file that does not run, or that gives values that are not finite, is refused.
5. What the conversion costs is measured by an evaluation. The run is named after the precision, for example `tysirai/CRNN-STR@v1 (onnx int8 export)`.
6. Only ONNX files are converted. For TensorFlow Lite, see Section 3, item 4.

### 6.2 One table for the files of a model

Three commands give the columns: `tysirai evaluate` the score, `tysirai compare RUN_OF_THE_MODEL RUN_1 RUN_2 ...` the paired differences with their intervals, and `tysirai benchmark-latency file://FOLDER --device cpu` the time. The size is `bytes` in `tysirai-export.json`.

`tysirai/CRNN-STR@v1` on IIIT5K of `str/benchmark@v1` (3000 words of its `test` split; int8 is calibrated on 500 images of its `train` split, as in Section 6.1):

| File | Size (MB) | Word accuracy | Difference with the model [95% interval] | Predictions that differ | Median ms per image |
|---|---|---|---|---|---|
| the model (PyTorch) | | 80.20 | | | 9.0 |
| ONNX, float32 | 33.5 | 80.20 | 0.00 [0.00, 0.00] | 0 | 3.8 |
| ONNX, fp16 | 16.8 | 80.27 | +0.07 [0.00, +0.17] | 17 | 3.9 |
| ONNX, int8 | 16.3 | 79.90 | -0.30 [-1.07, +0.47] | 398 | 3.0 |

We can observe three things:

1. int8 changes 398 of the 3000 readings, although the accuracy moves by 0.3 points only: 70 words are lost and 61 are won. The score alone does not show this.
2. All 16 samples of the fidelity set are read the same by the fp16 and the int8 file, so the fidelity set does not show it either.
3. The int8 file is not a quarter of the size, because ONNX Runtime keeps the LSTM layers in float32. fp16 is not faster on this CPU.

**Transformers: use fp16, not int8.** `tysirai/RAD-DINO-NIH-CXR@v1`, a vision transformer, on the first 400 images of `cxr/nih14@v1`; int8 is calibrated on 100 images of `train_val`:

| File | Size (MB) | Mean AUROC |
|---|---|---|
| the model (PyTorch) | | 0.7615 |
| ONNX, fp16 | 174.7 | not scored: the probabilities of the fidelity set move by at most 0.002 |
| ONNX, int8 | 90.8 | 0.6563 |

The int8 file loses 0.105 of AUROC. 400 images are too few for the score of the model, but enough to see this loss.

For the CRNN, the predictions are compared as text, before the normalization of the protocol. The time is for one image per call, with 500 images, two passes and 4 threads, on one desktop CPU. It includes the image processing and the decoding in Python, and says little about a phone.

## 7. Without a local install

1. **GitHub workflow.** In the repository, open Actions, then "Export a model", then "Run workflow". Give the pinned model name and the format. The workflow runs `tysirai export` on a GitHub runner (CPU) and keeps the folder (the files and `tysirai-export.json`) as an artifact of the run, named after the model and the format. An export that fails the check fails the run and keeps nothing.
2. **MCP tool.** `tysirai mcp --root FOLDER --allow-export` offers an `export` tool to agents ([MCP server](mcp.md)): `model` (pinned) and `to` (`onnx`, `tflite` or `layers`). It runs the same export in the background and writes the folder to `exports/<job>/` under the first root; `run_status` gives its progress and, when done, the manifest.

## 8. A demo in the browser

The folder `str/` of [tysirai/examples](https://github.com/tysirai/examples/tree/main/str) is a static page that reads a word with the ONNX file of `tysirai/CRNN-STR@v1` in the browser, with ONNX Runtime Web; the image is not uploaded. The steps that stay in Python (Section 4, `python`) are written again in JavaScript: the image processing before the network and the CTC decoding after it. Its notebook exports the network with a pinned release, checks that the JavaScript gives the network input of Python value for value, and reads a word with both.

<a id="7-limits-of-this-version"></a>

## 9. Limits of this version

1. TensorFlow SavedModel is not written: onnx2tf writes TensorFlow Lite directly.
2. VLMs are not exported: they run in `transformers` and their size is several GB.
3. A model whose network loops over its own outputs (an attention decoder that reads the character it just gave) may fail to trace; the command names the node.
