# Training

`tysirai train` trains a graph from a recipe: the model, the data, the loss, the optimizer and the schedule, in one file. Install the extra first: `pip install "tysirai[train,vision]"`.

```bash
tysirai train recipe.yaml --out runs/crnn              # CUDA when available
tysirai train recipe.yaml --out runs/crnn --resume     # continue after an interruption
```

```python
import tysirai

folder = tysirai.train("recipe.yaml", "runs/crnn")  # returns runs/crnn/model
model = tysirai.load("file://" + folder.as_posix())
```

## 1. Recipe

```yaml
recipe: recipe/1
model: tysirai/CRNN-STR@v1          # a model name, a file:// folder, or a graph file (.json, .yaml)
init: scratch                       # scratch: new random weights; loaded: start from the loaded weights
data:
  train:
    - {dataset: tysirai/MJSynth-STR@v1, split: train}
  media: image                      # the column fed to the graph input
  target: text                      # the column the loss compares with
  resize: [32, 100]                 # height and width of every image of a batch
loss: {type: ctc, logits: <node>:<port>}
optimizer: {name: adadelta, lr: 1.0}
schedule: {name: constant}
steps: 300000
batch_size: 192
seed: 0
precision: "no"                     # no, fp16 or bf16
grad_clip: 5.0
checkpoint_every: 10000
```

1. `loss.logits` names the graph output that the loss reads, as `node:port`: an inner output, not a public one. For a CTC model it is the input of its `str.CTCTokenizer` node; list the nodes with `tysirai.load(name).graph.nodes` and their bindings.
2. `ctc` encodes the labels with the alphabet of the CTC decoder that reads `loss.logits` (class 0 is the blank). As in DTR, a model without upper-case characters reads lower-case labels, and characters outside the alphabet are dropped.
3. `cross_entropy` reads class scores `(B, K)` and integer targets.
4. `schedule`: `constant`, `cosine` or `linear` decay to zero at the last step, after `warmup_steps` of linear warmup.
5. `resize` is applied when the batch is made. Without it, the images of a batch must have the same size, unless the graph input accepts images of different sizes.
6. `data.filter_targets: true` keeps only the samples whose label the CTC decoder can read: every character in its alphabet (case folded as the loss does), at most its `max_length` characters, and no more frames than the model gives (one per character, plus a blank between two equal characters; the frames are measured on the first sample, so set `resize`). The clova STR training code filters on the first two. Without the filter, a label that cannot be aligned to the frames of the model stops the training.
7. `adadelta` takes `rho` and `eps` (torch's defaults 0.9 and 1e-6; the clova STR models used 0.95 and 1e-8).

### 1.1 Reference recipe: CRNN on MJSynth and SynthText

`src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml` retrains `tysirai/CRNN-STR@v1` from scratch with the settings of the clova training code (Adadelta, batch 192, 300,000 iterations). It needs local copies of MJSynth and SynthText, recognized by `tysirai data scan`. The SynthText copy is described by the catalog from `tysirai/catalog@v4` on. With the default setting (`tysirai/catalog`, no version), `tysirai catalog refresh` moves to the latest version (it needs network access: with `HF_HUB_OFFLINE=1` it keeps the cached version); a setting that pins an older version (`@v3`) or names an older local folder (`TYSIRAI_CATALOG`) must name `tysirai/catalog@v4` or later. `tysirai catalog status` shows the version in use. The file lists where it differs from the clova code. The commands run from the root of a clone of tysirai/tysirai; in an installed package, the recipe is `recipes/crnn-mjst-v1.yaml` under the folder of `tysirai.packs.str` (`python -c "from importlib.resources import files; print(files('tysirai.packs.str') / 'recipes' / 'crnn-mjst-v1.yaml')"`).

```bash
tysirai data scan /path/to/MJSynth_STR /path/to/SynthText_STR
tysirai train src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml --out runs/crnn-mjst
tysirai evaluate file://runs/crnn-mjst/model --protocol str/benchmark@v1
```

## 2. Output folder

| File | Content |
|---|---|
| `recipe.json` | the recipe as it was run |
| `log.jsonl` | one line per step: `step`, `loss`, `lr` |
| `checkpoints/step-<N>/` | the weights (`model.safetensors`) and the state (`state.pt`: step, optimizer, schedule, random states), read with `weights_only=True` |
| `model/` | the trained model, a normal saved model: evaluate it as `file://<out>/model` |
| `train.json` | model source, steps, framework version, environment |

## 3. Exact resume

The order of the samples depends only on the seed and the epoch, and a checkpoint keeps the random states, so a run stopped and resumed gives the same steps as a run that was never stopped. `--stop-after N` stops after N steps with a checkpoint, for jobs with a time limit; `--resume` continues from the last checkpoint and drops the log lines written after it.

## 4. Limits of this version

1. One device; multi-GPU training (DDP, FSDP) comes with step 1.1b.
2. No augmentation in the recipe yet; the joint transforms of `tysirai.data.transforms` are for use in code.
3. No validation during training: evaluate the trained model with `tysirai evaluate file://<out>/model --protocol ...`.
