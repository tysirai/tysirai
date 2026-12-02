# Rebuild repositories

A model is published in one of two kinds. A `hosted` repository ships its weights. A `rebuild` repository is used when the license of the original weights does not allow redistribution: it ships the graph, the card and a weight map, and the weights are produced on your machine from the original checkpoint, which you download from its official source.

## 1. The card

```yaml
kind: rebuild
rebuild:
  method: remap
  source:
    url: https://example.org/original.pt   # official source of the original checkpoint
    sha256: <sha256 of the original checkpoint>
  map: weight_map.yaml                     # a file of the model folder
```

`method: remake` with a `recipe` is the other way: the weights are trained from a recipe. It is declared in the card format; running it comes with the trainer.

## 2. The weight map

`weight_map.yaml` turns the tensors of the original checkpoint into the state dict of the graph. The rules run in order. Each rule matches tensor names with a regular expression on the whole name, and must match at least one tensor.

```yaml
schema: weight-map/1
key: state_dict                  # nested state dict of the checkpoint (optional)
rules:
  - drop: {match: '.*\.num_batches_tracked'}
  - rename: {match: 'module\.(.*)', to: 'nodes.\1'}
  - transpose: {match: 'nodes\.proj\.module\.weight', dims: [0, 1]}
  - split: {match: '(.*)\.qkv', into: ['\1.q', '\1.k', '\1.v'], dim: 0}
  - concat: {match: '(.*)\.weight_a', from: ['\1.weight_a', '\1.weight_b'], into: '\1.weight', dim: 1}
  - cast: {match: '.*', dtype: float32}
```

| Rule | Effect |
|---|---|
| `drop` | Removes the matching tensors. |
| `rename` | Renames to `to`; `\1` and `\g<name>` refer to the groups of `match`. |
| `transpose` | Swaps the two dimensions `dims` (default `[0, 1]`). |
| `split` | Splits into the tensors `into`, in equal parts or by `sizes`, along `dim`. |
| `concat` | Concatenates the tensors `from` into `into` along `dim`; `match` selects one name per group, usually the first part. |
| `cast` | Converts to `dtype` (`float32`, `float16`, `bfloat16`, `int64`, ...). |

A rule fails when it matches no tensor (unless it says `optional: true`), needs a tensor that is missing, or produces a name that already exists.

## 3. Producing the weights

```python
from tysirai.core.model import GraphModel
from tysirai.models.remap import rebuild

rebuild("toy", "original.pt", out="toy-weights")
model = GraphModel.from_pretrained("toy-weights")
```

`rebuild` runs these steps and writes nothing if one fails:

1. `check_card` on the folder (files, graph, the `rebuild` section and its weight map);
2. `config.json`, `tysirai.json`, the weight map and the original checkpoint are each read once and checked against their SHA-256 (in the card, and `source.sha256`); the steps below use those bytes, so a file changed during the call is never used;
3. a safe read of the checkpoint (see [Converting checkpoints](converting-checkpoints.md));
4. the weight map;
5. the result against the graph: every problem names the tensors concerned (missing, unexpected, wrong shape, wrong dtype);
6. `model.safetensors`, which must match the SHA-256 recorded in `tysirai.json` at publication.

`out` receives `config.json`, `tysirai.json` and `model.safetensors`, so it loads like a hosted model. It must be outside the model folder, which stays the published repository. The three files are staged first and put in place only when all are ready, the weights last; if one of them cannot be put in place, the previous files of `out` are restored.

## 4. Publishing a rebuild repository

1. Save the converted model with `save_pretrained`: `tysirai.json` records the SHA-256 of its weights.
2. Remove `model.safetensors`, and add `weight_map.yaml`.
3. Make the card with `make_card(..., rebuild={"method": "remap", "source": {...}, "map": "weight_map.yaml"})`.
4. Check that `rebuild` reproduces the weights from the original checkpoint before publishing.
