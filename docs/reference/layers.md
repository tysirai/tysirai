# The list of layers, `layers.json`

`layers.json` lists every operation of the network of a model, also those without weights, such as an addition or a slice. It is for a person who builds the model again in another framework. It is generated from the PyTorch model, never written by hand.

```bash
tysirai export tysirai/CRNN-STR@v1 --to layers            # CRNN-STR-v1-layers/layers.json
tysirai export tysirai/CRNN-STR@v1 --to layers --blocks   # and blocks.safetensors
```

The network is the part of the graph that [the export](../guides/export.md) takes: the nodes before it (resizing, normalization) and after it (decoding to text) stay in Python, and `python` names them.

A new version of a model on the Hub has its list in `backends/torch/`, made by `scripts/model_builds.py`. When the list cannot be made, the version is published without it, and the model card says why (`layers` of the PyTorch build). Versions published before are not changed: make their list with the command.

## 1. The check

The network is built again from the file and the weights alone, and takes the place of the nodes of the model on its fidelity set. Labels and text must be equal. The largest difference that passes for a floating-point output is `atol + rtol * |expected|`, with 1e-4 for both, or the tolerance of the card when it is larger; `--atol` and `--rtol` change it. `check` in the file has these values and the largest difference that was found. When an output differs, or PyTorch cannot export the network, nothing is written and the command gives the reason.

## 2. The file

| Field | Content |
|---|---|
| `layers` | the version of this format, `layers/1` |
| `model`, `graph` | the model, and the hash of its graph |
| `made_with` | the versions of torch and tysirai, and of the libraries that layers come from (`timm`, `transformers`, `diffusers`) |
| `weights` | the files that hold the weights, each with a short name and its SHA-256; `file` is relative to the folder of the build, which is the model folder or `backends/<name>/`; `main` is `model.safetensors` of the model, `hub-` and the name of a node, or `original-` and a number, is a file of another repository (Section 2.1) |
| `inputs`, `outputs` | the name in this file, the value of the graph it stands for (`node:port`), shape and dtype |
| `python` | the nodes of the graph `before` and `after` the network |
| `constants` | numbers of the network that are not in the weights file: up to 64 values in `values`, a larger tensor of one value as `fill`, others in `layers.safetensors` |
| `operations` | Section 3, in the order in which they run |
| `left_out` | operations that change nothing in evaluation mode, such as dropout, with their number. Some versions of PyTorch write a dropout in evaluation mode as `clone`, others leave it out themselves |
| `check` | Section 1 |

A size is a number, `batch`, or a multiple of it such as `26*batch`. When the network fixes the size of the batch, every size is a number.

The file holds for the input size that `inputs` names. A network that takes several sizes has other numbers for another size.

### 2.1 Weights in another repository

A node such as `histo.HubTimmViT@1` reads its weights from a file of another repository. That file is named and never copied:

```json
"hub-enc": {
  "file": "hf:owner/name@<commit>/RETFound_mae.pth",
  "sha256": "...",
  "key": "model",
  "read_as": "float32"
}
```

1. `key` is the entry of a `.pth` or `.bin` checkpoint that holds the weights. It is left out when the weights are at the top.
2. `read_as` is given when the file has another type, such as `float16`: its numbers are converted to this type before the first operation.
3. The names are those of the original file, also when the network renames them: `hub-enc:blocks.0.mlp.w12.weight`. They are found by comparing the values.
4. When the network computes a weight from the file, such as a position embedding resized to another image size, the steps are operations with `"at_loading": true`. They come first, do not depend on the input, and need to run only once.
5. A weight that the file does not have and that keeps its first value is in `constants`.

A [rebuild model](../guides/rebuild.md) publishes no `model.safetensors`, so its weights are named in the same way: `original-1`, `original-2` are the original files of its card, and `main` (then `main-2`) is the file with the part that its publisher trained, such as `head.safetensors`. A weight that is a part of an original one, such as the query of a joint `qkv`, is cut out by an operation at loading. When an original file is not on Hugging Face, `main` is the `model.safetensors` that `tysirai models rebuild` makes on your computer.

The file can need an accepted license or a login at its repository.

## 3. An operation

```json
{
  "name": "conv2d",
  "op": "conv2d",
  "inputs": ["x"],
  "weights": {
    "weight": "main:nodes.feature_extraction.cnn.conv0.weight",
    "bias": "main:nodes.feature_extraction.cnn.conv0.bias"
  },
  "settings": {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "groups": 1},
  "shape": ["batch", 64, 32, 100],
  "dtype": "float32",
  "from": {"node": "feature_extraction", "path": "cnn.conv0", "class": "torch.nn.Conv2d"}
}
```

1. `name` is the operation with a number: `conv2d`, `conv2d_1`, `conv2d_2`.
2. `inputs` names earlier operations or an input of the file, in the order of the column "Inputs" of Section 4, without those that are in `weights` or `settings`. A list of tensors is a list, where a weight can stand too (`main:...`).
3. An operation with several outputs has lists in `shape` and `dtype`. A reader names one of them as `lstm:0`.
4. `settings` has every setting, also those with the default value. `null` means that an input or a setting is not given.
5. `from` is the place in the model: the node of the graph, the module inside it and its class.

## 4. The operations

The names are those of PyTorch without their endings. The settings are explained in the documentation of the function of PyTorch in the last column.

| Name | Computes | Inputs | PyTorch |
|---|---|---|---|
| `linear` | input times the transposed weight, plus the bias | input, weight, bias | `torch.nn.functional.linear` |
| `conv2d` | 2D convolution | input, weight, bias | `torch.nn.functional.conv2d` |
| `embedding` | the rows of the weight that the indices name | weight, indices | `torch.nn.functional.embedding` |
| `batch_norm` | normalization with the saved mean and variance | input, weight, bias, running_mean, running_var | `torch.nn.functional.batch_norm` |
| `layer_norm` | normalization over the last dimensions, `normalized_shape` | input, weight, bias | `torch.nn.functional.layer_norm` |
| `group_norm` | normalization over groups of channels | input, weight, bias | `torch.nn.functional.group_norm` |
| `lstm` | LSTM; gives all steps, the last hidden state and the last cell state | input, hx (two states), params | `torch.nn.LSTM` |
| `gru` | GRU; gives all steps and the last hidden state | input, hx, params | `torch.nn.GRU` |
| `attention` | `softmax(query key^T / sqrt(d) + mask) value` | query, key, value, attn_mask | `torch.nn.functional.scaled_dot_product_attention` |
| `relu` | `max(x, 0)` | input | `torch.nn.functional.relu` |
| `gelu` | GELU, exact or with `approximate: tanh` | input | `torch.nn.functional.gelu` |
| `silu` | `x sigmoid(x)` | input | `torch.nn.functional.silu` |
| `sigmoid` | `1 / (1 + exp(-x))` | input | `torch.sigmoid` |
| `tanh` | hyperbolic tangent | input | `torch.tanh` |
| `softmax` | softmax over `dim` | input | `torch.nn.functional.softmax` |
| `max_pool2d` | largest value of each window | input | `torch.nn.functional.max_pool2d` |
| `avg_pool2d` | mean of each window | input | `torch.nn.functional.avg_pool2d` |
| `adaptive_avg_pool2d` | means that give the size `output_size` | input | `torch.nn.functional.adaptive_avg_pool2d` |
| `upsample_nearest2d` | resizing, nearest value | input | `torch.nn.functional.interpolate` |
| `upsample_bilinear2d` | resizing, bilinear | input | `torch.nn.functional.interpolate` |
| `upsample_bicubic2d` | resizing, bicubic | input | `torch.nn.functional.interpolate` |
| `grid_sample` | values of the input at the points of a grid; `interpolation_mode` 0 is bilinear, 1 nearest, 2 bicubic; `padding_mode` 0 is zeros, 1 border, 2 reflection | input, grid | `torch.nn.functional.grid_sample` |
| `pad` | values added at the borders | input | `torch.nn.functional.pad` |
| `add` | `input + alpha * other` | input, other | `torch.add` |
| `sub` | `input - alpha * other` | input, other | `torch.sub` |
| `mul` | product of each pair of values | input, other | `torch.mul` |
| `div` | quotient of each pair of values | input, other | `torch.div` |
| `matmul` | matrix product of the last two dimensions | input, other | `torch.matmul` |
| `einsum` | sum of products that `equation` describes | tensors | `torch.einsum` |
| `clamp` | values limited to `min` and `max` | input, min, max | `torch.clamp` |
| `mean` | mean over `dim` | input | `torch.mean` |
| `max` | largest value; with `dim` also its index | input | `torch.max` |
| `argmax` | index of the largest value | input | `torch.argmax` |
| `vector_norm` | norm of order `ord` over `dim` | input | `torch.linalg.vector_norm` |
| `cumsum` | cumulative sum over `dim` | input | `torch.cumsum` |
| `eq` | true where the two are equal | input, other | `torch.eq` |
| `ge` | true where the first is at least the second | input, other | `torch.ge` |
| `and` | logical and of booleans, bits of integers | input, other | `torch.bitwise_and` |
| `any` | true when one value is true | input | `torch.any` |
| `where` | `input` where the condition is true, else `other` | condition, input, other | `torch.where` |
| `masked_fill` | `value` where the mask is true | input, mask, value | `torch.Tensor.masked_fill` |
| `reshape` | the same values in the form `shape`, last dimension first to vary | input | `torch.reshape` |
| `permute` | dimensions in the order `dims` | input | `torch.permute` |
| `transpose` | two dimensions exchanged | input | `torch.transpose` |
| `squeeze` | dimensions of size 1 removed | input | `torch.squeeze` |
| `unsqueeze` | a dimension of size 1 added | input | `torch.unsqueeze` |
| `expand` | dimensions of size 1 repeated to `size` | input | `torch.Tensor.expand` |
| `slice` | the values from `start` to `end` with `step` along `dim`; an `end` larger than the size is the end | input | `torch.Tensor.__getitem__` |
| `select` | one `index` along `dim`, which is removed | input | `torch.select` |
| `split` | parts of the sizes `split_sizes` along `dim` | input | `torch.split` |
| `unbind` | one output for each index along `dim` | input | `torch.unbind` |
| `concat` | tensors joined along `dim` | tensors | `torch.cat` |
| `stack` | tensors joined along a new `dim` | tensors | `torch.stack` |
| `to` | the same values in the type `dtype` | input | `torch.Tensor.to` |
| `zeros` | a new tensor of zeros |  | `torch.zeros` |
| `full` | a new tensor of `fill_value` |  | `torch.full` |
| `arange` | the numbers from `start` to before `end` with `step` |  | `torch.arange` |

An operation outside this table keeps its full PyTorch name, for example `aten.roll.default`, and has `"listed": false`.

The weights of `lstm` and `gru` (`params`) are, for each layer and direction: the weights of the input, those of the hidden state, and their two biases when `has_biases` is true.

## 5. Outputs after each block

`--blocks` writes `blocks.safetensors` for the first sample of the fidelity set. With it one sees where a port starts to differ. It is made on your computer and is not published.

| Name | Value |
|---|---|
| `input` | the input of the network |
| `node.path` | the output of a block: a direct member of a list of layers, such as `enc.blocks.0`. A second call of the same block is `node.path@1` |
| `node:port` | the output of a node of the graph |

## 6. What it does not have

1. A network whose steps depend on the image, such as the decoders of MAERec, DAN and CLIP4STR, is refused. The command gives the reason.
2. A model that runs outside PyTorch, and a node that prepares its images itself inside the network (`age.ImageClassifier@1`, `age.MiVOLO@1`), are refused.
3. A weight of another repository that is changed at loading in a way that the node does not describe is refused with its name.
4. The VLMs, and a translation to another framework.
