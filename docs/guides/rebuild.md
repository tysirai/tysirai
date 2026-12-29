# Rebuild repositories

A model is published in one of two kinds. A `hosted` repository ships its weights. A `rebuild` repository is used when the license of the original weights does not allow redistribution, or when the weights are already on Hugging Face and need no second copy: it ships the graph, the card and a weight map, and the weights are produced on your machine from the original checkpoint files, from their official source. Files on Hugging Face are downloaded for you; other files you download yourself.

## 1. The card

```yaml
kind: rebuild
rebuild:
  method: remap
  sources:                                 # one or more original files, in this order
    - url: https://example.org/original.pt # official source of the file
      sha256: <sha256 of the file>
  map: weight_map.yaml                     # a file of the model folder
```

Some models are released as several files, for example one file per module with the same tensor names in each. Give each source a `prefix`: it is prepended to every tensor name of that file before the weight map runs, so the names cannot collide.

Some releases pickle the whole network (`torch.save(model)`), not its state dict. Give such a source `module: true`: its parameters and persistent buffers are read with the names of `state_dict`, without running the classes of the network (see [Converting checkpoints](converting-checkpoints.md)).

```yaml
  sources:
    - {url: https://example.org/M0.pth, sha256: <sha256>, prefix: M0.}
    - {url: https://example.org/M1.pth, sha256: <sha256>, prefix: M1.}
```

`method: remake` with a `recipe` is the other way: the weights are trained from a recipe. It is declared in the card format; running it comes with the trainer.

A source can also be a file of the model folder, `file` instead of `url`. It holds the parts trained by the publisher, such as the head of a linear probe on an encoder of another repository:

```yaml
  sources:
    - {url: https://huggingface.co/org/encoder/resolve/<commit>/model.safetensors, sha256: <sha256>, prefix: enc.}
    - {file: head.safetensors, sha256: <sha256>}
```

## 2. The weight map

`weight_map.yaml` turns the tensors of the original checkpoint into the state dict of the graph. The rules run in order, on the merged and prefixed tensors of all sources. Each rule matches tensor names with a regular expression on the whole name, and must match at least one tensor. The syntax is that of the `re` module of Python. The pattern of one rule has 10 s for all the names, and the rule is refused after that: a map comes with a model, and the time of a pattern such as `(a|aa)+b` can grow without limit with the length of a name. A usual map takes a few milliseconds.

```yaml
schema: weight-map/1
key: state_dict                  # nested state dict in each original file (optional)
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

rebuild("toy", ["original.pt"], out="toy-weights")  # one path per source, in card order
model = GraphModel.from_pretrained("toy-weights")
```

`rebuild` runs these steps and writes nothing if one fails:

1. `check_card` on the folder (files, graph, the `rebuild` section and its weight map);
2. `config.json`, `tysirai.json`, the weight map and every original file are each read once and checked against their SHA-256 (in the card, and `sha256` of each source); the steps below use those bytes, so a file changed during the call is never used;
3. a safe read of each original file (see [Converting checkpoints](converting-checkpoints.md)), the `prefix` of its source on every tensor name, and the merge of the files: a name given by two files is an error;
4. the weight map;
5. the result against the graph: every problem names the tensors concerned (missing, unexpected, wrong shape, wrong dtype); a missing `num_batches_tracked` takes the value of the graph, as BatchNorm does on load (checkpoints of torch before 0.4 have none);
6. `model.safetensors`, which must match the SHA-256 recorded in `tysirai.json` at publication.

`out` receives `config.json`, `tysirai.json` and `model.safetensors`, so it loads like a hosted model. It must be outside the model folder, which stays the published repository. The three files are staged first and put in place only when all are ready, the weights last; if one of them cannot be put in place, the previous files of `out` are restored.

## 4. Loading a rebuild model by name

```bash
tysirai models rebuild tysirai/ABINet-Synth-STR@v1 --original best-train-abinet.pth
```

`tysirai models rebuild` (`tysirai.api.rebuild_model` in Python) fetches the published version
and runs `rebuild` into the local cache, `<cache>/rebuilt/<host>/<org>/<name>/<version>/`; give
one `--original` per source of the card with a `url`, in its order. `tysirai.load` and `tysirai evaluate`
then load the model by its name. They check that the rebuilt `config.json` and `tysirai.json`
are the host's files, and the weights against the SHA-256 recorded at publication, as for a
hosted model. `model.provenance` lists the host's files, so a run of a rebuilt model enters a
board like any other.

When every `url` of the card is a file of a Hugging Face repository at a full commit SHA, no
command is needed: the first `tysirai.load` or `tysirai evaluate` downloads the files, checks
them and makes the weights. For other sources, the error gives the command to run.

## 5. Publishing a rebuild repository

1. Save the converted model with `save_pretrained`: `tysirai.json` records the SHA-256 of its weights.
2. Remove `model.safetensors`, and add `weight_map.yaml`.
3. Make the card with `make_card(..., rebuild={"method": "remap", "sources": [{...}], "map": "weight_map.yaml"})`.
4. Check that `rebuild` reproduces the weights from the original files before publishing.
