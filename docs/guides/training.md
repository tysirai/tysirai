# Training

`tysirai train` trains a graph from a recipe: the model, the data, the loss, the optimizer and the schedule, in one file. Install the extras first: `pip install "tysirai[train,vision]"`; evaluation also needs the `text` extra (`pip install "tysirai[train,vision,text]"`), which scores the predictions.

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
batch_size: 192                     # the global batch of a step, over every process
device_batch_size: 48               # optional: the batch of one pass on one process
seed: 0
precision: "no"                     # no, fp16 or bf16
grad_clip: 5.0
checkpoint_every: 10000
checkpoint_keep: 2                   # the newest ones and the best epoch; default null: all
```

1. `loss.logits` names the graph output that the loss reads, as `node:port`: an inner output, not a public one. For a CTC model it is the input of its `str.CTCTokenizer` node; list the nodes with `tysirai.load(name).graph.nodes` and their bindings.
2. `ctc` encodes the labels with the alphabet of the CTC decoder that reads `loss.logits` (class 0 is the blank). As in DTR, a model without upper-case characters reads lower-case labels, and characters outside the alphabet are dropped.
3. `cross_entropy` reads class scores `(B, K)` and integer targets; `l1` and `mse` read one number per sample, scores `(B,)` or `(B, 1)`, and numeric targets (an age, for example); `bce` reads one logit per class `(B, K)` and, per sample, a list of K labels (multi-label, as the findings of a chest X-ray): 1 positive, 0 negative, -1 uncertain, `null` missing. A missing label is skipped; an uncertain one is skipped, or counted as 0 or 1, as `loss.uncertain` says (`ignore`, the default, `zeros` or `ones`). The loss is the binary cross-entropy averaged over the labels that count in the whole step, however the step is split over processes or `device_batch_size`. Every target of the training and validation rows is checked at the first step, before a weight changes: the error names the first row that does not fit, its value and the count of such rows. For `ctc`, a target that needs more frames than the model gives for its image is refused, and a warning counts the targets with characters that are not in the alphabet, which the loss leaves out. The targets of a dataset with a transform in code (`with_transform`) are checked at their batch.
   `cross_entropy` takes `label_smoothing`, from 0 (the default) to below 1, for example `{type: cross_entropy, logits: <node>:<port>, label_smoothing: 0.1}`: this part of each target is spread evenly over the K classes, the right one included, as in torch. The `loss` of `log.jsonl` is the smoothed one, so it is higher than without it and does not go to 0; the validation scores the true labels.
   `class_weight` gives rare classes more weight in `cross_entropy` and `bce` (Section 1.12).
   These five are the losses of a recipe; a generative model has an `objective` instead (Section 1.8). A model is a `torch.nn.Module`, so another loss (a focal loss, or one from your own package) is trained in a plain PyTorch loop and the model saved with `save_pretrained`; the [plugin template](https://github.com/tysirai/examples/tree/main/plugin) of the examples does this, with a node, a metric and a protocol of its own.
4. `schedule`: `constant`, `cosine` or `linear` decay to zero at the last step, after `warmup_steps` of linear warmup; also `step`, `one_cycle` and `cosine` with restarts (Section 1.13).
5. `resize` is applied when the batch is made. Without it, the images of a batch must have the same size, unless the graph input accepts images of different sizes.
6. `data.filter_targets: true` keeps only the samples whose label the CTC decoder can read: every character in its alphabet (case folded as the loss does), at most its `max_length` characters, and no more frames than the model gives (one per character, plus a blank between two equal characters). With `resize` the frames are measured on the first sample; without it, on each image size, which decodes every image. The clova STR training code filters on the first two. Without the filter, a label that cannot be aligned to the frames of the model stops the training.
7. `adadelta` takes `rho` and `eps` (torch's defaults 0.9 and 1e-6; the clova STR models used 0.95 and 1e-8). `adam` and `adamw` take `betas` and `eps` (torch's defaults `[0.9, 0.999]` and 1e-8), for example `{name: adamw, lr: 1.0e-4, betas: [0.9, 0.99]}`; the other optimizers refuse `betas`. A run saved before `betas` existed keeps the values that it was trained with.
8. `batch_size` is the global batch of a step. `device_batch_size` is the batch of one forward pass on one process; the gradients of `batch_size / (processes × device_batch_size)` such passes are accumulated in each step, so a large batch fits on a small GPU. Without it, each process takes `batch_size / processes` rows at once. `batch_size` must be a multiple of `processes × device_batch_size`.
9. `init` is `scratch` (new random weights from the seed), `loaded` (the weights of the model as loaded), or a checkpoint to start from:

   ```yaml
   init:
     from:
       hub: {repo: MCG-NJU/videomae-base-finetuned-kinetics, revision: <40-hex commit>, file: model.safetensors}
       sha256: <64-hex>                # or url: https://... with its sha256
     map:                              # a weight map (weight-map/1), as for rebuild repositories
       rules:
         - drop: {match: 'classifier\..*'}
         - rename: {match: '(.*)\.attention\.attention\.q_bias', to: '\1.attention.attention.query.bias'}
         - rename: {match: '(.*)\.attention\.attention\.v_bias', to: '\1.attention.attention.value.bias'}
         - rename: {match: 'videomae\.(.*)', to: 'nodes.backbone.net.\1'}
     cover: [backbone]                 # every backbone weight from the checkpoint
   ```

   The graph is drawn from the seed first; then the tensors that the map makes from the checkpoint replace those of the same name. Every tensor the map gives must be a weight of the graph, with its shape and dtype (drop the others with `drop` rules); the weights it does not give keep the draw of the seed, so each seed of `seeds` gets its own head. The file is fetched at its revision (`hub`) or address (`url`: https only, also after redirects, with no query, fragment or user part, since the recipe is published with the model), checked against its SHA-256, and read safely (a pickle checkpoint with `torch.load(weights_only=True)`). `cover` (optional) names nodes whose every weight must come from the map, for example `cover: [backbone]`: a weight of these nodes that the map misses is refused instead of being drawn from the seed. `train.json` records the `init` as given, and in `init_drawn` the number of weights of each node that the seed drew. A resumed run takes all its weights from its checkpoint and does not fetch the file again.

   Numbers are checked when the recipe is read: `true` or `false` for a number, `inf` and `nan`, a negative `weight_decay` or seed, a `momentum` outside [0, 1) and a `resize` that is not positive are refused.

### 1.1 Reference recipe: CRNN on MJSynth and SynthText

`src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml` retrains `tysirai/CRNN-STR@v1` from scratch with the settings of the clova training code (Adadelta, batch 192, 300,000 iterations). It needs local copies of MJSynth and SynthText, recognized by `tysirai data scan`. The SynthText copy is described by the catalog from `tysirai/catalog@v4` on. The default setting pins a version from `tysirai/catalog@v9` on; with `catalog: tysirai/catalog` (no version), `tysirai catalog refresh` moves to the latest version (it needs network access: with `HF_HUB_OFFLINE=1` it keeps the cached version); a setting that pins an older version (`@v3`) or names an older local folder (`TYSIRAI_CATALOG`) must name `tysirai/catalog@v4` or later. `tysirai catalog status` shows the version in use. The file lists where it differs from the clova code. The commands run from the root of a clone of tysirai/tysirai; in an installed package, the recipe is `recipes/crnn-mjst-v1.yaml` under the folder of `tysirai.packs.str` (`python -c "from importlib.resources import files; print(files('tysirai.packs.str') / 'recipes' / 'crnn-mjst-v1.yaml')"`).

```bash
tysirai data scan /path/to/MJSynth_STR /path/to/SynthText_STR
tysirai train src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml --out runs/crnn-mjst
tysirai evaluate file://runs/crnn-mjst/model --protocol str/benchmark@v1
```

### 1.2 Results of the STR recipes

The three recipes of `src/tysirai/packs/str/recipes/` were run to 300,000 steps from scratch, each on one NVIDIA L4 (PyTorch 2.15.0, CUDA 13.2). The code was not a release: CRNN was trained at commit `d717441` (the branch of #205) and the two PBBN models at commit `f500e4a` (the branch of #210); the runs record 0.0.7, the version of the installed package metadata, and the final models were evaluated on `str/benchmark@v1`. Word accuracy (%):

| Model | Parameters | IIIT5K | SVT | IC03 | IC13 | IC15 | SVTP | CUTE80 | SVHN | COCO-Text-V2 | TextZoom | classic | harder | u14m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CRNN-STR (published weights) | 8.3M | 80.2 | 82.1 | 83.6 | 81.8 | 59.8 | 66.7 | 59.4 | 30.7 | 41.5 | 72.2 | 73.4 | 48.1 | 22.2 |
| CRNN, `crnn-mjst-v1` | 8.3M | 82.2 | 82.5 | 89.3 | 84.4 | 62.3 | 68.1 | 62.8 | 58.8 | 51.5 | 78.2 | 75.9 | 62.8 | 24.0 |
| PBBN P4B2 + CTC, `pbbn-ctc-mjst-v1` | 2.1M | 63.9 | 55.6 | 70.9 | 68.9 | 34.0 | 34.3 | 33.7 | 26.6 | 26.2 | 59.5 | 51.6 | 37.5 | 17.3 |
| PBBN P4B2 + BiLSTM + CTC, `pbbn-bilstm-mjst-v1` | 5.0M | 81.7 | 81.1 | 88.9 | 85.1 | 61.2 | 67.4 | 59.4 | 54.9 | 50.7 | 77.2 | 75.0 | 60.9 | 23.5 |

1. The retrained CRNN is 2.5 points above the published CRNN-STR on the classic average and 14.7 points above it on the harder average, mostly on SVHN (58.8 against 30.7) and COCO-Text-V2. The published weights (crnn.pytorch) were trained on MJSynth only; the recipe adds SynthText, as the clova training code does. The two are therefore not the same training, and the retrained model is not expected to fall within the interval of the published one.
2. PBBN with a linear CTC head stays far below CRNN (final training loss 0.40, against 0.07 for CRNN): without a sequence model, each frame sees only the receptive field of the network. With a BiLSTM it reaches CRNN within 1 point on the classic average with 60% of its parameters (final loss 0.09).
3. All three are weak on the Union14M-Benchmark subsets (u14m), as the other CTC models of [STR results](../packs/str/results.md) (22.2 to 28.8).
4. The three trained models are published on the Hub: `tysirai/CRNN-MJST-STR@v1`, `tysirai/PBBN-CTC-MJST-STR@v1` and `tysirai/PBBN-BiLSTM-MJST-STR@v1` (Apache-2.0 weights). Their training data, SynthText, is licensed for research only (VGG Terms of Access): check its terms before any commercial use. Each fidelity set holds the model's own outputs on 16 rendered words, so `tysirai models check` checks that a later release still gives the same outputs on these inputs.

```bash
tysirai evaluate tysirai/PBBN-BiLSTM-MJST-STR@v1 --protocol str/benchmark@v1
```

Speed on one L4, batches of 192 crops of 32 x 100, random inputs, without data loading (milliseconds per step, measured before training, #210):

| Model | Parameters | Train | Inference |
|---|---|---|---|
| CRNN | 8.3M | 70.9 | 20.6 |
| PBBN P3B3, as in the paper | 2.5M | 216.5 | 61.8 |
| PBBN P3B3, `pool_stride` 2 | 2.5M | 93.0 | 24.6 |
| PBBN P4B2, `pool_stride` 2, CTC head | 2.1M | 54.3 | 15.0 |
| PBBN P4B2, `pool_stride` 2, BiLSTM and CTC head | 5.0M | 73.0 | 19.2 |

Only the two P4B2 graphs were trained.

### 1.3 Video clips, augmentation, validation and seeds

```yaml
data:
  train: [{dataset: lab/Clips@v1, split: train, ids: splits/13/train-sub.txt}]
  val: [{dataset: lab/Clips@v1, split: train, ids: splits/13/val.txt}]
  id: path                          # the column matched against the ids files
  media: video                      # a clip column
  target: label
  augment: {hflip: 0.5, brightness: [0.8, 1.2], contrast: [0.8, 1.2], redraw: per_run}
loss: {type: cross_entropy, logits: head:logits}
epochs: 5                           # instead of steps
select: {metric: f1, mode: max}
seeds: [42, 43, 44, 45, 46]
```

1. **Clips and arrays.** A clip read without decoding (a `video` column of a parquet card, or bytes) is decoded with `tysirai.data.video.decode_video` into uint8 frames `(T, 3, H, W)`. Clips of different lengths go to the graph as a list, so the graph starts with `video.SampleOrPad@1` ([video nodes](video.md)); only the frames it keeps are then held in memory, unless `augment.transforms` is set, another node also reads the clip, or two nodes keep different numbers of frames. A medium of type `array` (a depth map, a latent) is read as float32 in the unit of its card ([dataset cards](../reference/dataset-cards.md), Section 12); `resize` and `augment` are refused for it, and all the splits must describe it the same way.
2. **Sample ids.** `ids` names a file with one sample id per line, as written by `scripts/blink_validation_split.py`; only these rows of the split are used, in the order of the split. `data.id` is the column the ids are matched against. An id that no row has is refused. A relative `ids` file, like a relative graph file in `model`, is read from the folder of the recipe file when it is there (a recipe shipped in a pack with its graphs and split files), else from the current folder.
3. **Augmentation**, training rows only, in this order: a horizontal flip with probability `hflip`, then a brightness factor and a contrast factor drawn uniformly in their ranges (`torchvision.transforms.v2.functional`). A row gets one draw, applied to all frames of a clip. The draw depends only on the seed, the row number in the training rows and, with `redraw: per_epoch` (the default), the epoch. With `redraw: per_run` a row keeps its draw for the whole run: the model then sees one changed version of each image and never the original, which can be worse than no augmentation. Use it to reproduce a paper that prepared its augmented data once. Before v0.1.9 the default was `per_run`; a run started then resumes with it. The run prints the value. A resumed run therefore gets the same rows as a run that was never stopped. `transforms` adds a list of transforms of `torchvision.transforms.v2` (or `HorizontalFlipSwap` of `tysirai.data.transforms`), each `{name, args}`, applied after the contrast in that order; their random draws come from the same seed, row and epoch, so they are reproduced too. For example `transforms: [{name: RandomRotation, args: {degrees: 10}}]`. A name that is not a v2 transform (or `Lambda`), a transform that gives several images (`FiveCrop`, `TenCrop`), or arguments it refuses, stop the run before the data is read. A transform must give a tensor of the dtype, frames and channels of the image, only its height and width may change (not `ToPILImage` or `Grayscale`); one that does not stops the run at its first batch. With `filter_targets`, an image that a transform resized or cropped is resized back to its size before the transforms, the size the targets were filtered for.
   `mixup: 0.2` and `cutmix: 1.0` mix the rows of a batch, for the `cross_entropy` loss only, with `MixUp` and `CutMix` of `torchvision.transforms.v2`; the number is the alpha of the Beta distribution that gives the weight. Mixup averages each image with another one; CutMix takes a box from it. The target is weighted in the same way, so the `loss` of `log.jsonl` is that of the mixed targets and does not go to 0; the validation is not mixed. They come last, on the uint8 images, and all the frames of a clip are mixed alike. With both, each forward pass takes one of them, evenly. The draw is new at every step, whatever `redraw` says, and depends on the seed and the step, so a resume is exact. A row is mixed with another one of the same forward pass, so `device_batch_size` must be 2 or more, and another `device_batch_size` gives other pairs.
4. **Epochs.** `epochs` replaces `steps` (one of the two): `epochs` times the number of full batches of the training rows. The schedule decays to zero at the last step.
5. **Validation.** After every epoch, or as `validate_every` says (item 10), the validation rows are run without augmentation, and the argmax of `loss.logits` is scored against `target` with the binary metrics of the protocols ([protocols](../reference/protocols.md), Section 11): `accuracy`, `precision`, `recall`, `f1`, `specificity`. With more than two classes, `accuracy` and `f1_macro` (the mean F1 over the classes that are a label or a prediction). Both also give `balanced_accuracy`, the mean recall over the classes that are a label: with rare classes it says more than `accuracy` (Section 1.12). With an `l1` or `mse` loss, the values are scored with `mae`. With a `bce` loss (install the `cxr` extra, which brings scikit-learn: `pip install "tysirai[train,vision,cxr]"`), each class is scored with its AUROC (`auroc_0`, `auroc_1`, ... by class index, on the labels 0 and 1), and `auroc_mean` is their mean. A `ctc` loss has no validation. `select.metric` must fit the loss: `mae` for `l1` and `mse` (minimized unless `mode` is given), `auroc_mean` for `bce`, a class metric for `cross_entropy`; a metric that the validation of the model does not give (`f1_macro` with two classes, `f1` with more) stops the run at the first epoch.
6. **Selection.** With `select`, the model saved in `model/` is the one of the epoch with the best value of `metric` (`mode: max` or `min`); a tie keeps the earlier epoch, and an epoch whose metric is undefined is never chosen. `train.json` names the selected epoch and step.
7. **Test parts.** A `val` split that is the test part of a benchmark of the catalog, for example the `test` split of a card whose official benchmark tests on it, is refused, because `select` would choose the epoch on the test samples. So is a split that a protocol scores, of the catalog or of the card of the dataset, whatever its name: `valid` of COCO-Text is a test set of `str/benchmark@v1`. The `val` part of a split that is divided by `parts` is allowed, also when a protocol scores the whole split. A split whose name starts with `test` is refused too, as some datasets have neither file. The rule cannot know which fold a model is for, so a fold of AgeDB or UTKFace that a cross-validation protocol tests on is refused as well, although it is a correct choice for the model of another fold. `data.val_on_test: true` allows all of these, and can be added to the recipe of a run that is resumed; the recipe, recorded in `recipe.json`, marks the run, and an evaluation on a split that chose the model has the `leak_check` `selected` ([evaluation](evaluation.md)). A probe recipe (section 7) has the same check and flag.
8. **Seeds.** With `seeds`, each seed runs as a recipe with that `seed` into its own folder `<out>/seed-<seed>/`. The seed fixes the order of the samples, the augmentation draws and the new weights. The order of an epoch is drawn with the seed `seed + epoch` by default, so consecutive seeds share most of their orders (seed 42 at epoch 1 reads the order of seed 43 at epoch 0); `order: pair` draws it from the pair (seed, epoch) instead, so each seed and epoch get their own order. The default stays `seed + epoch` so that the runs of older recipes are trained again in the same order.
9. **Sensitive labels.** `media` can be a field that is made from a label, such as an image marked by the gender. When the label is sensitive, the recipe is refused, unless `allow_sensitive: [gender]` in `data` names it. `training.json` of the model then has it in `sensitive_inputs`. The column of a condition (Section 1.8, item 10) needs the same permission. A target needs no permission. What is sensitive: [dataset cards](../reference/dataset-cards.md), Section 16.1. A probe has the same key.

10. **More validations, fewer rows.** An epoch of a large dataset can take days. `validate_every: 5000` scores the validation rows every 5,000 steps, and `validate_every: 0.25` four times in each epoch: a whole number is a number of steps, a number below 1 a part of an epoch. It replaces the validation at the end of each epoch; the last step is always scored, and `select` chooses among all of them. A checkpoint is written after each validation, so set `checkpoint_keep` too (Section 3). `data.val_limit: 20000` scores at most this many rows. They are drawn once at random with a fixed seed that is not the one of the run, so all seeds and all runs of a sweep are scored on the same rows; `val_rows.json` has their numbers, counted from 0 over the validation splits in the order of the recipe. Neither field changes a training step, but `select` may choose another checkpoint.
11. **Early stop.** `stop_early: {patience: 5, min_delta: 0.001}` ends the run after five validations in a row that did not improve the metric of `select` by at least `min_delta` (default 0: any improvement counts). `target: 0.95` ends it at the first score that is as good or better; give one of the two or both. An undefined score is no improvement. `select` still keeps the best score, also one that improved by less than `min_delta`. A run that ends this way is complete: its state is `done`, `steps` of `train.json` is the number of steps that it trained, and `stopped_early` gives the step, the length of the recipe and the reason. A resumed run counts the validations of `val.jsonl`, so it ends at the same step. The schedule keeps the length of the recipe: with `cosine` or `linear`, a run that ends early never reaches the small learning rates of the last steps.

### 1.4 Frozen nodes and the feature cache

```yaml
freeze: [backbone]                  # graph nodes whose weights are not trained
freeze_cache: auto                  # auto (default), off, or a limit such as 20GB
```

1. **Frozen nodes.** The nodes in `freeze` keep their weights (new, loaded or pretrained, as `init` gives them) and run in eval mode for the whole run, so their dropout is off and their batch norm uses its running statistics. A name that is not a node of the graph stops the run.
2. **Feature cache.** When the frozen nodes are the first part of the graph, their outputs are computed once per training row and the trained nodes read them from there at every step. The first part means: the frozen nodes read only the graph input and each other, no trained node reads the graph input, and at least one trained node lies between them and `loss.logits`. The run says `feature cache: computed N rows` or `feature cache: read N rows`.
3. **Key.** The outputs are saved in `TYSIRAI_CACHE/features/prefix-<key>-<i>.npy`, one file per output that a trained node reads (`TYSIRAI_CACHE` defaults to the user cache folder of the platform). The key is the hash of the frozen nodes (their entries in the graph and their resolved types), the hash of their weights, the outputs read from them, the fingerprint of the training rows, `media`, `resize` and the device type. A change to any of these computes the outputs again into a new file; an unreadable file is computed again. Rows without a fingerprint (a dataset in memory that has none) are kept for this run only, in memory. The files `prefix-<key>.npz` of earlier versions are not read; they can be deleted.
4. **When it is off.** The cache is not used, and the run says `feature cache: off` with the reason, when the training rows are augmented (`augment`; the frozen nodes then run at every step on the augmented images), when the frozen nodes are not the first part of the graph, when the run reads fewer rows than there are (`steps` times `batch_size`) and no file has the outputs yet, when the outputs do not fit (item 5), or when an output of the frozen nodes is not a tensor with one row per image of the same shape in every batch. The frozen nodes still keep their weights. On several processes, all use the cache or none does.
5. **Memory and disk.** The outputs are written batch by batch and read memory-mapped, so a run holds one batch of them, and the system keeps in memory what fits. The first batch gives the size of them all: one vector per image is small, but the tokens of a ViT-L/14 are 1.05 MB per image, 53 GB for 50,000 images. The cache is off when that is more than 90% of the free space of the cache folder (the rest is for the checkpoints), or more than the limit in `freeze_cache` (`20GB`, `500MB`). The limit is for new files: those of an earlier run are read, since they take no more space. On Linux and macOS, only the owner of the files can read them. `freeze_cache: off` never uses it. The field changes the speed and not the steps, so a resume may give another value. The files stay after the run, for the next one; delete them when they are not needed.
6. **Several runs.** A run that needs outputs which another run is computing waits for them, and says so. A run that is stopped before the files are whole leaves none with their names.
7. **Results.** Without mixed precision, a run gives the same losses with and without the cache (the cached outputs are computed in float32). On CPU, a head on a frozen 4-layer CNN with 256 images of 64 x 64 and 320 steps took 10.7 s without the cache, 2.9 s with the cache computed and 2.6 s with it read (4 threads). Tests: `tests/unit/test_trainer_cache.py`.

### 1.5 Check before a long run

`tysirai train recipe.yaml --out runs/crnn --check` finds the problems that would stop the run
later, all in one call, and trains nothing. It checks the device, the recipe, the output folder,
the batch size, the model and the local copies of the data. When these are there, it trains one
step on the first rows and validates, in a temporary folder that is removed: a wrong
`select.metric` or a loss that does not fit the targets is found there, and the disk space is
compared with the size of all the checkpoints that the run will leave (Section 3). Then every target of the training and validation rows is
compared with the loss and the model (`targets`), as a run does at its first step (Section 1, item 3).
With `data.filter_targets` this check is left out, since the rows that do not fit are dropped.
For a split with `ids`, the check says how many of its rows are kept (`ids`), and `training rows` gives
their total and the number of epochs.
For classes, `classes` gives the share of each one in the training rows, and warns when the largest
has more than 10 times the rows of the smallest and `select.metric` is `accuracy` (Section 1.12).

1. Each check is `ok`, `warn`, `fail` or `not checked`. Exit code 1 when one failed. A check that
   could not be made is counted at the end and does not change the exit code. `--json` gives the
   list.
2. Nothing is downloaded: weights that are not in the cache are `not checked`. The output folder is
   not written. The rows are read as by the run, so a large dataset takes as long to open here, and
   its cache is then used by the run.
3. Run it without `accelerate launch`: it uses one process. The run also needs `batch_size` to be a
   multiple of its number of processes.
4. It does not predict the time or the memory of the run, and it reads `recipe/1` recipes only.

#### Test that a recipe learns

`--check` does not tell if the model can learn. Two options of `tysirai train` test this; both read
`recipe/1` recipes only.

```bash
tysirai train recipe.yaml --out runs/crnn-test --overfit 1 --stop-after 500
tysirai train recipe.yaml --out runs/crnn-nan --detect-anomaly
```

1. `--overfit N` trains on the rows of the first `N` batches only, again and again, for
   `--stop-after` steps (default 200), and prints the loss of the first and the last pass over them. A model
   that cannot learn one batch by heart has an error in its targets, its loss or its learning rate; a
   loss that does not fall by half gives a warning. The learning rate is constant, after a warmup of at
   most a tenth of the steps; each image is augmented once; `mixup`, `cutmix` and `class_weight` are
   left out. It does not find labels that are wrong but always the same: they are learned by heart too.
   A loss that cannot reach 0, as with label smoothing or a generative model, may give the
   warning without an error.
2. `--detect-anomaly` trains as the recipe says, with the anomaly detection of PyTorch: when the backward
   pass gives a NaN, the run stops and names the operation, and a warning shows the line of the
   forward pass. A NaN of the forward pass is named by its graph node, as in every run. It is slow, and runs on
   one process only.
3. Both skip the validation and write `test.json` with the result in `--out`, and no checkpoint, no
   model and no `training.json`. Such a folder cannot be resumed.

### 1.6 Adapters (LoRA)

```yaml
adapter:
  nodes: [encoder]                  # graph nodes that get the adapters
  target_modules: [qkv]             # names or name endings of their layers
  r: 8                              # rank (default 8)
  alpha: 16                         # scale alpha / r (default 16)
  dropout: 0.0                      # dropout on the adapter input (default 0)
  train: [head]                     # layers of these nodes trained in full (default none)
```

1. **What is trained.** The adapters come from `peft` (`pip install "tysirai[peft]"`): LoRA weights are added to the layers `target_modules` of each node in `adapter.nodes`, and the other weights of these nodes are not trained, except the layers named in `train` (the head inside a classifier node, such as `head` of a timm ViT or `fc` of a ResNet). The nodes that are neither adapted nor frozen are trained in full, such as a new head. The adapted nodes run in train mode, so a batch norm in them still updates its running statistics.
2. **Checkpoints.** A checkpoint holds the trained weights and the buffers only. A resume builds the model again from `init` and reads the adapters from the checkpoint, so it gives the same losses as a run without a stop. The SHA-256 of the base weights is kept in `adapter-base.sha256`: a resume with other base weights at the same `init` stops.
3. **Saved model.** The adapters are merged into their layers: `<out>/model` is a plain graph model of the same size as the base model, read by `tysirai evaluate file://<out>/model` like any other. `training.json` keeps `init`, so the leak check still knows where the weights started.
4. **Errors.** A node that is not in the graph or that no output reads, a node with no layer named in `target_modules` or in `train`, or a node in both `adapter.nodes` and `freeze` stops the run. Adapters do not run under FSDP2 yet; with DDP they are not checked yet.

Tests: `tests/unit/test_trainer_adapter.py`.

### 1.7 Parameter groups

To train a pretrained encoder with a smaller learning rate than its new head:

```yaml
optimizer:
  name: adamw
  lr: 1.0e-3
  weight_decay: 0.05
  no_decay: [bias, norm, model]     # no weight decay on these weights (default none)
  groups:
    - {nodes: [backbone], lr_scale: 0.1, layer_decay: 0.75}
```

1. **`groups`.** The weights of the graph nodes in `nodes` get the rate `lr` times `lr_scale`; the other nodes keep `lr`. The warmup and the schedule apply to every group. A node is in one group at most.
2. **`layer_decay`.** The rate shrinks by this factor from each layer to the one before it, so the first layers move least. timm gives the layer of each weight, so the node must hold one timm model (`cls.TimmBackbone@1`, `cls.TimmClassifier@1`); another node is refused.
3. **`no_decay`.** `bias` is every weight named `bias`; `norm` is every other weight with at most one dimension, such as the scales of the normalization layers. `model` is every weight that a module of the graph names itself in a method `no_weight_decay()`, such as the position embedding and the class token of a ViT of timm, or the relative position tables of a Swin; the names can be patterns. The optimizer of timm uses the three together. `--check` prints the names that `model` matched.
4. **Check the grouping.** A wrong grouping does not stop a training, it only makes it worse. `train.json` gives, in `param_groups`, the node, the tensors, the weights, the rate and the weight decay of each group, and `--check` prints them.
5. **Log.** `lr` in `log.jsonl` is the rate of the recipe at that step, not the one of a group.
6. **Errors.** A node that is not in the graph, that no output reads, that is in `freeze` or that has no trained weight, or a name in `no_decay` that matches no weight stops the run. Groups do not run under FSDP2 yet.

Without these two fields a recipe gives the same steps as before. Tests: `tests/unit/test_trainer_groups.py`.

### 1.8 Generative models

A diffusion or flow matching model has no target: the noise is drawn, added to the data, and the network is compared with it. An `objective` replaces `loss` and `data.target`:

```yaml
data: {train: [{dataset: lab/Depth@v1, split: train}], media: depth}
objective:
  type: flow_matching               # or ddpm, with schedule: linear | cosine and steps: 1000
  input: images                     # the graph input that takes the data
  time: t                           # the graph input that takes the time of each row
  prepare: "prepare:x"              # optional: the data in the space of the model
  output: "net:velocity"            # what the network gives
  restore: "restore:images"         # optional: the unit of the data again
```

The graph holds the whole model, so a sample is always in the unit of the data:

```yaml
inputs: {images: image, t: time}
nodes:
  prepare: {type: my.ToModelSpace@1, inputs: {images: images}}
  net: {type: my.UNet@1, inputs: {x: "prepare:x", t: t}}
  restore: {type: my.ToDataSpace@1, inputs: {x: "prepare:x"}}
outputs: {velocity: "net:velocity", sample: "restore:images"}
```

1. **Where the noise is added.** To the output of `prepare`, which must be a float tensor, or to the input without it. An image is uint8, so it needs a `prepare` node. The weights of `prepare` and `restore` are not trained.
2. **`flow_matching`.** `x_t = (1 - t) x + t noise` with `t` uniform in [0, 1]; the network gives the velocity `noise - x`. The noise is at `t = 1`, as in diffusers; some papers put it at 0.
3. **`ddpm`.** The network gives the noise that was added at the step `t`, an integer from 0 to `steps - 1`. The schedules are those of diffusers (extra `generate`): `linear`, from 0.0001 to 0.02 for 1,000 steps, and `cosine`. For another number of `steps` the two numbers of `linear` are multiplied by `1000 / steps`, so the last step is noise for any number of them; it needs more than 20. `steps` is rarely worth changing: to sample faster, give fewer `--steps` to `tysirai sample` (Section 1.9).
4. **Refused.** The network must read the time, the noisy value and its conditions (item 10) and nothing else: one that also reads the data without the noise would learn to copy it. `output` and `restore` must also be outputs of the graph, since the saved model has only the nodes that an output needs.
5. **Draws.** The time and the noise of a row depend on the seed, the epoch and the row number only. They do not depend on `device_batch_size`, the number of processes or a resume.
6. **Validation.** The score of the validation rows is their mean `loss`, with the same draws after every epoch, so `select: {metric: loss}` compares the epochs on one task. A lower loss does not always mean better samples.
7. **Check.** `--check` runs `prepare`, then `restore`, on one row, and fails when the result is more than 10 % of the deviation of the data away from it.
8. **`generation.json`**, in the saved model and, from the start of the training, in the run folder, has the objective, the times of the data and of the noise, and the shape of a sample in the space of the model. For `ddpm` with the `linear` schedule it also has `beta_start` and `beta_end`; for a model without them the sampler takes 0.0001 and 0.02, which every number of steps had before they were written.
9. **Own objectives.** A package adds one with an entry point of the group `tysirai.objectives`: a function or class that takes the settings and returns `(run, batch, draws) -> loss`, where `run(x, t)` runs the network and `draws` holds one random generator per row. `train.json` records the package in `plugins`. `run` gives the network its conditions too, so an objective needs no change for them.
10. **Conditions.** A model of the digits can learn to draw a 7 when it also gets the class of each row. The graph has one more input, of the type `class` (one whole number per row), and the recipe says which column it takes:

    ```yaml
    objective:
      type: flow_matching
      input: images
      time: t
      output: "net:velocity"
      condition: {y: {field: label, classes: 10, empty: 10}}   # graph input: its column
      drop_condition: 0.1                                      # optional, with empty
    ```

    The classes are 0 to `classes - 1`; another value stops the run before the first step, with its row. The labels of a transform in code (`with_transform`) are checked at their batch. A condition cannot be the column of `data.media`. A model can have several conditions.

    `drop_condition` is for classifier-free guidance ([Ho and Salimans](https://arxiv.org/abs/2207.12598)): that share of the training rows gets `empty` in place of all its conditions, so the network also learns to draw without a class. `empty` is a number that is not a class, so an embedding of 10 classes has 11 rows. The draw depends on the seed, the epoch and the row number, and leaves the times and the noise as they are without it. The validation never drops a condition.

Not yet: FSDP2, and a condition that is not a class (a text, another image). The moving average of the weights is in Section 1.11. The outputs of frozen nodes are not cached with an objective.

### 1.9 Samples of a generative model

```bash
tysirai sample file://runs/flow/model --n 1000 --first-seed 0 --steps 50 --out runs/flow-samples
```

1. **Seeds.** Sample `i` uses the seed `first-seed + i` for its first noise and for the noise of every step. Two models are so compared from the same noise. On the CPU with the same versions, shards and a resume give the same samples, and another `--batch-size` gives them up to rounding. On a GPU they are close, not equal.
2. **Solvers.** `euler` for `flow_matching`, `ancestral` for `ddpm`, both of diffusers (extra `generate`). The one that fits is the default. The `--steps` times are evenly spaced from the noise to the data. The predicted data are not clipped, unlike the default of diffusers, since the data need not be in [-1, 1].
3. **Files.** The folder has parts of 128 samples, `part-<K>.arrow`, with the columns `seed` and `sample`: a PNG image when the graph input is an image and `restore` gives it back (rounded, and cut to 0 to 255), else a float32 array. `tysirai.sampling.load_samples(folder)` reads a complete folder as one dataset.
4. **`sample.json`** (`sample/1`) has the model, the hashes of its graph and weights, the arguments changed at load (`overrides`), the content of `generation.json`, the solver, the steps, the seeds and the precision; for a training checkpoint also its step (`checkpoint`). `made_by` has the parts of each call, with the device, the batch size, the code and the environment.
5. **Long runs.** `--resume` keeps the finished parts. `--shard I/N`, one per GPU, writes its parts into the same folder; the folder is complete when all shards are done. Another model or other settings in the same folder are refused.
6. **Half precision.** `--precision fp16` or `bf16` runs the network under `torch.autocast`, which is faster on most GPUs. The noise, the solver and `restore` stay in float32. The samples are close to those of full precision, not equal. `sample.json` records it (`precision.autocast`), and a folder has samples of one precision only. `fp16` needs a GPU. The default, `no`, runs the network in the dtype of its weights.
7. **Classes.** A model with conditions (Section 1.8, item 10) needs the class of the samples, by its graph input: `--condition y=7` for all of them, or `--condition y=0,1,2` to take them in turn: sample `i` gets the value `i` of the list, which starts again at its end. The files have the class in the column `condition_y`.

   `--guidance 3` makes the samples follow the class more strongly, for a model trained with `drop_condition`. Each step takes `none + guidance * (class - none)` of the outputs of the network with the class and without one, so it runs the network twice. 1, the default, is without guidance. A high value moves the samples away from the real data: on the 8 x 8 digits of scikit-learn, a classifier saw the wanted digit in 97% of the samples with 1, 99.9% with 2 and 100% with 4, but with 4 the values of a class varied 37% more than those of the real digits. `sample.json` records both options.
8. **Python.** `tysirai.sample("file://runs/flow/model", "runs/flow-samples", n=1000)`, with the options of the command as arguments. `condition={"y": rows["label"]}` draws the classes of a dataset.

A training checkpoint is sampled in the same way, also while the training runs:

```bash
tysirai sample file://runs/flow/checkpoints/step-000010000 --n 64 --out runs/flow-at-10000
```

It reads `generation.json` of the run folder and writes nothing there. With `ema`, it samples the averaged weights, so without `select` the last checkpoint gives the samples of the final model. A run started by an older version has the file after its training is resumed or done.

A protocol with a `generation` section scores the samples ([Protocols](../reference/protocols.md), Section 16), but not yet those of a model with a condition.

### 1.10 Worker processes for the images

At each checkpoint the run says how long a step waited for its images, for example
`data: 0.29 s of 0.50 s per step`. When the wait is a fifth or more of the time of the steps 11 to
60, the run warns once, and names what can help. Mostly it is to read the images in processes:

```bash
tysirai train recipe.yaml --out runs/x --workers 4
```

1. **Same result.** The losses and the weights are those of a run without workers, on any number of
   them, also with `augment.transforms`, and a run can be resumed with another number. It is an
   option of the command, since it does not change what is trained.
2. **Several GPUs.** Each training process has its own workers: 4 GPUs with `--workers 4` start 16.
3. **Cost.** Each worker is a Python process with torch, and keeps two batches ready. Starting and
   ending them took about 7 s for 2 and 15 s for 4 on Windows. On Linux they use `/dev/shm`, which is small in a container by default.
4. **Not used** with a transform of the dataset (`with_transform`) and with the feature cache; the
   run says so. The validation is still read in the loop. `pairs/1` and `probe/1` recipes refuse it.
5. In a Python script, call `tysirai.train(..., workers=4)` under `if __name__ == "__main__":`, as
   Python asks for new processes on Windows and macOS.

Measured on an AMD Radeon RX 7900 XTX with 16 logical CPUs, Windows: ResNet-18, batches of 64
synthetic JPEG images of 1024 px, resized to 224 px. The wait is the range over the runs, without
the first 12 of 48 steps:

| Workers | Wait for the images per step |
|---|---|
| 0 (one thread) | 0.22 to 0.33 s |
| 2 | 0.02 to 0.03 s |
| 4 | less than 0.01 s |

The time of the step itself varied between 0.2 and 1.0 s on this GPU, and a run of 48 steps was not
shorter in total, because of the start and the end of the workers. They pay off in long runs.

### 1.11 Moving average of the weights

A generative model usually gives better samples with an average of its weights over the last steps
than with the weights of the last step:

```yaml
ema: {decay: 0.9999}
```

1. **The average.** After each step, `average = decay * average + (1 - decay) * weights`, with
   `AveragedModel` of torch. It starts as the weights after the first step. A decay of 0.9999
   averages over about 10,000 steps, so a short run needs a smaller one.
2. **What uses it.** The validation, `select`, the saved model and an evaluation of a checkpoint
   (Section 3.4) all use the average. `train.json` says so with `ema`. The training itself does not
   read it: the losses are those of a run without `ema`.
3. **Buffers.** The statistics of a batch normalization are copied from the training, not averaged.
4. **Checkpoints.** `model.safetensors` of a checkpoint holds the weights of the training, and
   `state.pt` the average, so a resume is exact. The average takes the memory of the model once
   more, on the device and in each checkpoint.
5. **Not used** with adapters or FSDP2 yet: both are refused.

A recipe without `ema` trains as before. Tests: `tests/unit/test_trainer_ema.py`.

### 1.12 Rare classes

When 98% of the images are healthy, a model that always answers "healthy" has an accuracy of 0.98.
There are two ways to make the training count the rare classes; give one of them, not both:

```yaml
loss: {type: cross_entropy, logits: head:logits, class_weight: balanced}
# or
data: {sample: balanced, ...}
select: {metric: balanced_accuracy}   # with either one
```

1. **`loss.class_weight`** gives the errors on a class more weight. `balanced` is the rule of
   scikit-learn, `n / (K * n_c)`: `n` rows, `K` classes, `n_c` rows of the class. `sqrt_balanced` is
   its square root, a weaker correction for when a class has only a few rows. A list gives one
   number per class. The loss is the weighted mean over the whole step, as in torch, however the
   step is split over processes or `device_batch_size`. With `mixup` or `cutmix` torch divides by
   the number of images instead.
2. **With `bce`** the weight of a class is that of its positives (`pos_weight` of torch):
   `balanced` is the number of negatives over that of positives, without the missing labels, and
   an uncertain label counts as `loss.uncertain` says.
3. **`data.sample: balanced`**, for `cross_entropy`, draws the rows of an epoch with replacement, so
   that each class has the same share. An epoch keeps its number of steps: the rows of a rare class
   come back several times, and some rows of a common one are left out. A row that comes back in an
   epoch gets a new augmentation, unless `redraw` is `per_run`. The draw depends on the seed and the
   epoch only, so it is the same after a resume and on several processes.
4. **The count** is made once, at the first step, on the training rows after the `ids` files.
   `train.json` gives it as `classes`, with the weights of `class_weight`. A resume counts again and
   stops when the numbers changed. A class without a training row stops the run with its number, since nothing can
   balance it; a list of weights needs no such row. The labels are read more than once, so a
   transform of the dataset (`with_transform`) must give a row the same label every time.
5. **The cost.** Both change what the scores mean: the model sees a rare class more often than it
   occurs, so its probability is too high and the model is less calibrated. When the
   probabilities matter, train without either and move the decision afterwards: choose the
   threshold of the rare class on the validation rows. This often does as well, so compare the two.

A recipe without these fields trains as before. Tests: `tests/unit/test_class_balance.py`.

### 1.13 Schedules with steps, one cycle and restarts

```yaml
schedule: {name: step, milestones: [3000, 6000], factor: 0.1, warmup_steps: 500}
# or
schedule: {name: one_cycle}
# or
schedule: {name: cosine, restarts: 3, warmup_steps: 500}
```

1. **`step`.** The rate is multiplied by `factor` (default 0.1) at each step of `milestones`, as in `MultiStepLR` of PyTorch. The steps are those of the run, warmup included. A milestone after the last step has no effect.
2. **`one_cycle`.** The rate rises from `lr / 25` to `lr` in the first 30% of the steps and falls to `lr / 250000` at the last one, both with a cosine: the defaults of `OneCycleLR`. Only the rate changes: the momentum (or the first beta of Adam) stays that of the recipe, as with `cycle_momentum=False`. It takes no `warmup_steps`.
3. **`cosine` with `restarts`.** The steps after the warmup are divided into `restarts + 1` equal parts; in each the rate falls from `lr` towards zero, and the next one starts again at `lr`, as in `CosineAnnealingWarmRestarts`.
4. **Resume.** The rate depends only on the step and the length of the recipe, so a run that was stopped and continued gives the same weights. A field of another schedule is an error.

### 1.14 Compiled nodes

```yaml
compile: [backbone]                 # graph nodes that torch.compile compiles; default: none
```

1. **What it does.** Each node in the list is compiled with `torch.compile`, with its default settings and the
   option `fallback_random`, so a dropout draws the same numbers as without compilation. The work is
   done at the first step, which takes longer; a batch of another size can start it again.
2. **The model stays the same.** The names of the weights do not change, and `model/` is a normal saved
   model that runs without compilation. `train.json` has the list (`compile`), and the version of PyTorch in
   `environment`.
3. **Results.** The losses can differ in the last digits from a run without it, since the compiled code may
   order its operations in another way.
4. **Resume.** A run can be resumed with another list, also an empty one.
5. **Errors.** A name that is not a node of the graph, or a node that no output reads, stops the run, and so does a node that cannot be
   compiled: the error names it. PyTorch needs a C++ compiler for the CPU (on Windows `cl`, in the
   command prompt of Visual Studio) and Triton for a GPU. `--check` trains one step, so it finds both.
   It is refused with FSDP2, and `--overfit` and `--detect-anomaly` leave it out.

Measure before you use it. Compiling is meant for a long training on a GPU; on a busy CPU, compiling a ResNet-18 took
about two minutes at the first step and the next steps were not faster.

### 1.15 Less memory in the backward pass

```yaml
recompute: [backbone]               # graph nodes whose activations are not kept; default: none
```

1. **What it does.** A training keeps the activations of the forward pass for the backward pass. For a node in
   this list they are computed again when the backward pass needs them: less memory, and more time.
2. **Per block.** For a model of `timm` or `transformers` the switch of the library is used, which works block by
   block. Another node is computed again as one piece. That helps when the graph has several large nodes, and hardly
   when one node is nearly the whole model.
3. **The result is the same.** A dropout draws the same numbers, and the statistics of a batch normalization are
   updated once per step. So a run can be resumed with another list, and the saved model does not depend on it.
   `train.json` has the list (`recompute`).
4. **With other fields.** It works on several GPUs (DDP), with `adapter`, `ema` and `compile`, also on the same node. A node in
   `freeze`, a name that is not in the graph, a node that no output reads, and FSDP2 are refused.

Measured on one NVIDIA L4, with random images of 224 x 224 and without mixed precision (PyTorch 2.14.1, timm 1.0.32):

| Model | Batch | Peak memory without | Peak memory with | Time of a step without | Time of a step with |
|---|---|---|---|---|---|
| ResNet-50 | 64 | 5.29 GB | 2.22 GB | 295 ms | 391 ms |
| ViT-Base | 32 | 3.97 GB | 1.04 GB | 395 ms | 496 ms |

## 2. Output folder

| File | Content |
|---|---|
| `recipe.json` | the recipe as it was run |
| `graph.json` | the graph of the model, with the version of each node, written when the run starts; the checkpoints are read with it (Section 3.4) |
| `generation.json` | with an `objective`, what a sampler needs (Section 1.8), written when the run starts; the checkpoints are sampled with it (Section 1.9) |
| `log.jsonl` | one line per step: `step`, `loss`, `lr` |
| `checkpoints/step-<N>/` | the weights (`model.safetensors`) and the state (`state.pt`: step, optimizer, schedule, random states, those of each process in a run on several; with `ema`, the averaged weights), read with `weights_only=True`. All of them stay, unless the recipe has `checkpoint_keep` (Section 3) |
| `model/` | the trained model, a normal saved model: evaluate it as `file://<out>/model`. With an `objective`, also `generation.json` (Section 1.8) |
| `train.json` | model source, steps, framework version, environment (with the full list of `packages`), the thread settings (`threads`, Section 3), the code (`code`: git commit and `dirty`, `null` for a wheel), the packages outside TysirAI that gave a node (`plugins`, as in [`run.json`](evaluation.md), read when the last attempt started) and `attempts`: the start time, the code and the end of each attempt, with the type of an error and not its text; for a graph file, its git blob id (`graph_blob`) and, if it uses [modules](../reference/graph-format.md), the source of each module node (`modules`) |
| `attempts.jsonl` | two lines per attempt: its start (`started`, `code`) and its end (`finished`, `state`, `from_step`, `step`). `state` is `done`, `stopped` (`--stop-after`), `cancelled` (Ctrl+C, SIGTERM, SIGHUP) or `failed`, with `error`: the type, the first line and the category of the exception (Section 3.3). An attempt without an end was killed (out of memory, power loss). `--resume` prints how the last attempt ended |
| `error.txt` | the traceback of each failed attempt; it can hold local paths, so do not publish it |
| `graph.blob` | the git blob id of the graph file when the run started; a resume after the file changed is refused |
| `ids.json` | the sha256 of each `ids` file the run reads, when the run started; a resume after a list changed is refused. `train.json` gives them as `ids` |
| `classes.json` | with `loss.class_weight` or `data.sample`, the training rows of each class and the weights of `class_weight` (Section 1.12), written at the first step; a resume after these numbers changed is refused. `train.json` gives them as `classes` |
| `val.jsonl` | with validation splits, one line per validation: `epoch`, `step`, `n` and the metrics of Section 1.3, item 5; a checkpoint is written after each of them |
| `val_rows.json` | with `data.val_limit`, the number of validation rows (`of`) and the numbers of those that are scored (`rows`) |
| `mlflow.json` | with `--track mlflow`, the id of the MLflow run of the curves (Section 3.2) |

## 3. Exact resume

A checkpoint is written every `checkpoint_every` steps, after each validation, and at
the last step. With AdamW it is about three times as large as the model, so a long run can fill a
disk. `checkpoint_keep: 2` keeps the two newest ones, and with `select` also the checkpoint of the
best epoch; the others are deleted when a new one is in place. The smallest value is 2, because a
resume goes back to the one before when the newest is damaged. The saved model is the same with and
without it. A run can be resumed with another value, also to free a disk that is full: the resume
deletes before it writes. `tysirai evaluate-checkpoints` can only evaluate the checkpoints that are
left, so leave the field out when you want the curve of all epochs.

`checkpoint_minutes: 30` also writes a checkpoint when the last one, of any kind, is 30 minutes old, so a machine that disappears costs about that much work at most, whatever the time of a step. The main process decides and all processes save at the same step. `checkpoint_keep` counts these checkpoints too. The weights do not depend on it, and a run can be resumed with another value.

On Windows a checkpoint cannot be moved into place while another program, a virus scanner for example, has one of its files open. The run tries again for up to 10 s. When it still fails, the run says it and goes on without this checkpoint. It stops when the checkpoint is needed: the last one, that of a stop, and with `select` that of an epoch.

The order of the samples depends only on the seed and the epoch, and a checkpoint keeps the random states, so a run stopped and resumed gives the same steps as a run that was never stopped. These are the states of torch, on the CPU and on the accelerators, and not those of `random` and `numpy.random`: a random transform of a dataset given in code (`with_transform`) must draw on the CPU from torch, else its images differ after a resume. This holds where the computation itself is repeatable: on CPU it is tested, while on a GPU two runs with the same seed can already differ after the first steps (CUDA kernels that are not deterministic), so there a resumed run is as close to the uninterrupted one as a second uninterrupted run is. `--stop-after N` stops after N more steps with a checkpoint, counted from the step where the run starts or resumes, for jobs with a time limit (a resume with `--stop-after 50` runs 50 more steps); `--resume` continues from the last checkpoint and drops the log and validation lines written after it. A last checkpoint that is damaged (cut by a full disk, or a bad copy) is named, the run resumes from the one before, and the damaged one is renamed to `damaged-step-<N>`, so that no later resume takes it; nothing is deleted. An error of the disk or of the memory while a checkpoint is read is not damage: a failed read is tried once more, then the resume stops with that error and the checkpoints stay as they are, so the same command can be run again. On CPU, a run repeats exactly only with the same thread settings; `train.json` records them in `threads` (`torch.get_num_threads()`, `torch.get_num_interop_threads()`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`).

A loss that is not finite stops the run before the optimizer step, so the weights stay as they were. The message names the first node of the graph that gave a value that is not finite on the last batch of the step (or says that every node gave finite values, so the loss itself is not finite), and the rows of that batch: their `data.id` values, else their row numbers in the training rows.

A cluster that interrupts jobs sends SIGTERM first. `tysirai train` then finishes the current step (and a validation in progress), writes a checkpoint and exits with 143, so `--resume` loses no step; SIGHUP (a closed terminal) does the same, with 129. On several processes, all of them stop at the same step, also when only one gets the signal. A second signal, more than 2 seconds later, ends the run at once. The scheduler must leave enough time for a step and the checkpoint before it kills the process (`accelerate launch` passes the signal on to its processes and kills them after 30 seconds); a checkpoint that is cut leaves the one before. Ctrl+C, and the cancel of a job of the page or the HTTP API, write no checkpoint.

### 3.1 Several GPUs

The same command runs on several GPUs under `accelerate launch` (data parallel, DDP):

```bash
accelerate launch --multi_gpu --num_processes 4 -m tysirai train recipe.yaml --out runs/crnn
```

1. Each step takes the same `batch_size` rows of the permutation of the epoch as on one GPU. Each process takes its own slice of them, so no row is read twice in an epoch, and the gradients are averaged over the processes.
2. The learning rate goes with the global batch: it is the same on one GPU and on several, and for a model without batch normalization or dropout the steps are the same up to floating-point rounding (item 5). A recipe tuned on one GPU runs unchanged when `batch_size` divides evenly over the processes (and over `device_batch_size` times the processes, when set); otherwise the trainer stops with an error before the first step. Use `device_batch_size` when the batch of one process does not fit on its GPU.
3. The main process writes the log, the checkpoints and the model, and prints the model folder; every process scores the validation rows.
4. Every process draws its own random numbers (dropout, for example), from the seed plus its process index. A checkpoint keeps the random states of every process, so a run on several processes resumes exactly when it resumes on the same number of processes, each seeing the same GPUs; on another number it continues with a warning, and its random draws differ from those of an uninterrupted run. A process that sees fewer GPUs than when the checkpoint was written restores the random states of the GPUs it has, with a warning.
5. Batch normalization and dropout depend on how a step is split. Batch normalization computes its statistics on the rows of one forward pass: per process, and per pass with `device_batch_size`. With `sync_batchnorm: true` in the recipe they are those of the rows of all processes in this pass, which helps when each GPU has only a few rows. PyTorch has this on GPUs only; it is refused on the CPU and with FSDP2, and does nothing on one process. It changes the result, so a resume cannot change it, and `train.json` has it. Dropout draws its masks from the random numbers of the process that runs the pass, so the rows of a split step get other masks than in one pass. A model with either (CRNN has batch normalization, the `videomae-mlp` head has dropout) gives other steps on several GPUs or with `device_batch_size` than in one pass on one GPU; a model with neither gives the same steps.
6. DDP runs with `find_unused_parameters=True`, and PyTorch warns about it when every weight has a gradient. The flag stays on purpose: a graph can hold a trainable node that is off the path of the loss, and a wrapped model can skip weights in some steps only (layer drop), which fails under DDP without the flag. Its cost is one more walk of the autograd graph per step. When you know that every trained weight gets a gradient in every step, `find_unused_weights: false` in the recipe turns it off. If one gets none, the run stops before that step is applied or saved, and names the weight and this field. A resume may change it. Measure before you use it: for a ResNet-50 on two NVIDIA L4, 32 images per GPU, a step took 148 ms with the search and 156 ms without it (PyTorch 2.14.1). There the GPUs were connected with `gloo`; with NCCL, the usual choice, it was not measured.
7. The processes divide the batches of the validation rows, and the scores are computed once on the predictions of all rows, not as a mean of parts. Every process first takes the buffers of the main process, such as the statistics of a batch normalization, since the saved model has those.

#### 3.1.1 Sharded weights (FSDP2)

A model whose weights, gradients and optimizer state do not fit on one GPU is sharded over the processes with FSDP2:

```bash
accelerate launch --use_fsdp --fsdp_version 2 --num_processes 4 -m tysirai train recipe.yaml --out runs/crnn
```

1. The steps are those of DDP on the same GPUs, up to floating-point rounding: the same global batch, the same slices and the same averaged gradients. A run stopped and resumed gives the same steps as a run that was never stopped, as in Section 3. The default wrapping of accelerate (`--fsdp_auto_wrap_policy NO_WRAP`) shards the whole model as one unit; it is the only policy checked.
2. The checkpoints and the model are written whole by the main process: all processes gather the weights and the optimizer state at each checkpoint, so `model/` and `checkpoints/step-<N>/model.safetensors` are read as those of a run on one GPU. The optimizer state of the checkpoint is keyed by parameter name; a run is resumed with the same kind of launch (FSDP2 or not) it was started with.
3. A resume reads the whole checkpoint on every process, and each keeps its shard.
4. Validation gathers the whole weights on every process for the validation pass, then shards them again.
5. The recurrent layers (`torch.nn.LSTM`, `GRU`, `RNN`) run without cuDNN under FSDP2, so they are slower than under DDP. With cuDNN, an LSTM of a sharded model computed with stale weights after the first step (torch 2.16, #395).
6. FSDP2 under accelerate shards on GPUs only; a launch on CPUs runs DDP.

#### 3.1.2 Several machines

The same recipe runs on several machines with one `accelerate launch` per machine. With two machines of 4 GPUs each, run on the first one (`HOST` is the address of the first machine):

```bash
accelerate launch --multi_gpu --num_machines 2 --machine_rank 0 --num_processes 8 \
  --main_process_ip HOST --main_process_port 29500 -m tysirai train recipe.yaml --out runs/crnn
```

and the same command with `--machine_rank 1` on the second. `--num_processes` counts the processes of all machines, and `batch_size` is still the global batch of a step.

1. Only the main process (rank 0, on the first machine) writes the log, the checkpoints and the model. The other machines create the empty output folder and write nothing in it.
2. Every process draws its random numbers from the seed plus its global rank, so no two processes of the run share a seed.
3. Every machine reads the data itself: each needs the datasets of the recipe, from the Hub or as local copies found by `tysirai data scan` on that machine ([datasets](data.md)), since the registry of local copies is per machine.
4. A resume reads the checkpoint on every process and the run folder on every machine, so it needs one run folder shared by all machines (a network file system). Without one, run without interruption, or copy the run folder of the main process to every machine before `--resume`. The processes compare the names of their checkpoints first, and the resume stops when they differ. A checkpoint that is damaged for one process is passed over by all of them.
5. A model to start from (`init` with a hosted model) is fetched by each machine into its own cache.

### 3.2 Training curves in MLflow

With the `mlflow` extra, `--track mlflow` also logs the curves of a `recipe/1` run to [MLflow](https://mlflow.org/), which shows them in its own UI on a port (5000 by default):

```bash
pip install 'tysirai[train,mlflow]'
tysirai train recipe.yaml --out runs/crnn --track mlflow
mlflow ui --port 5000 --backend-store-uri sqlite:///$HOME/.tysirai/mlflow.db   # then open port 5000
```

1. Logged: the recipe as parameters (`optimizer.lr`, `steps`, ...), the loss and the learning rate at each step, and the validation scores of each epoch as `val/<score>`. The run is named after the output folder, in the experiment `tysirai` (`TYSIRAI_MLFLOW_EXPERIMENT` changes it); with `seeds`, each seed folder is its own MLflow run.
2. Where: `MLFLOW_TRACKING_URI`, or else the database `mlflow.db` of the TysirAI home (`TYSIRAI_HOME`, or `~/.tysirai`), whatever the current folder. For runs on several machines, start one tracking server (`mlflow server --host 127.0.0.1 --port 5000`) and set `MLFLOW_TRACKING_URI=http://localhost:5000` on every machine that trains. A machine that is not the server opens a tunnel to it first, `ssh -N -L 5000:localhost:5000 USER@HOST` with `HOST` the server, so the port stays closed to the network.
3. A resume logs into the same MLflow run (its id is in `mlflow.json`), also without `--track` again, and logs again the steps after the last checkpoint, so MLflow may show two points at such a step; `log.jsonl` stays the record.
4. Not logged: checkpoints, models, samples and images. The output folder keeps them, and the MLflow server gets only numbers and the recipe.
5. The values are sent in batches, so a remote server does not slow each step. The curves are a side record: when MLflow fails (no server, a server that stops answering), the run warns once and trains on without them. In a run on several GPUs, only the main process logs. `pairs/1` and `probe/1` recipes have no curves to log: `--track` is refused for them.

### 3.3 Fields on the command line, and sweeps

`--set FIELD=VALUE` changes a field of a `recipe/1` recipe for one run, by its dotted name; a number in the name indexes a list, and the value is read as JSON, else as YAML (so `1e-05` is a number, as JSON reads it; YAML 1.1 reads it as a text). A key given twice in a recipe or a sweep file is refused. The recipe file is not changed, so the files it names are read next to it as before, and `recipe.json` of the run holds the values used:

```bash
tysirai train recipe.yaml --out runs/lr-1e-3 --set optimizer.lr=0.001 --set data.train.0.ids=splits/2/train.txt
```

A sweep trains every combination of values of some fields. The sweep file names the recipe (relative to the sweep file) and the values:

```yaml
sweep: sweep/1
recipe: recipe.yaml
grid:
  optimizer.lr: [0.003, 0.01]
  batch_size: [8, 16]
retries: 1        # a failure that may pass is tried again this many times (default 1)
```

```bash
tysirai sweep sweep.yaml --out runs/sweep                               # one run at a time
tysirai sweep sweep.yaml --out runs/sweep --device cuda:0 --device cuda:1   # one run per GPU
```

1. Each configuration is a `tysirai train RECIPE --set ...` in a process of its own, into `OUT/cfg-<hash>/`, the hash of its values; its output goes to `OUT/logs/cfg-<hash>.log`.
2. A configuration whose run is complete (`train.json`, or one in each `seed-<seed>/` with `seeds`) is skipped, so the same command continues a stopped sweep. A run that stopped in the middle resumes from its last checkpoint. When the recipe changed since a run was made, the run is kept and its configuration is reported as `failed` with the fields that differ: give the changed sweep another `--out`. Only the recipe is compared, not the files it names (the graph, the `ids`). On SIGTERM or SIGHUP, the sweep passes the signal to the trainings that run, waits for their checkpoints and starts nothing more (on Windows, they end without a checkpoint).
3. A configuration that fails is tried again `retries` times, from its last checkpoint, then reported as `failed`. The others go on. The `category` of the failure decides:

   | Category | Failures | Tried again |
   |---|---|---|
   | `invalid` | a wrong recipe or option (exit code 2), an unknown dataset, missing data, code that is not trusted, a loss or weights that are not finite | no |
   | `transient` | a host or the catalog cannot be reached | yes |
   | `unexpected` | every other error, also an out-of-memory error, and a process that was killed | yes |

   `OUT/sweep.json` lists every configuration with its values, its status (`done`, `skipped`, `failed`), its attempts, its log, for a failure its category and error and, for a run with `select`, `selected`: the metric, its value, the epoch and the step of the model kept (one entry per seed with `seeds`); the command exits with 1 when one failed. A new call of the same sweep tries the failed configurations again.
4. With several `--device`, as many runs go at once, each on its device. Recipes of other kinds (`pairs/1`, `probe/1`) have no resume and are not swept in this version. For a scheduler such as SLURM, write one job per configuration with `tysirai train --set`.
5. **The ranking.** With `select` in the recipe, the sweep ends with its configurations from the best to the worst. `ranking` in `sweep.json` holds the same, and `tysirai sweep --out runs/sweep --show` prints the last result again without training (the sweep file is not needed):

   ```text
   rank  name            optimizer.lr  batch_size  accuracy, mean (lowest to highest) of the seeds
   1     cfg-82d8ffe881  0.002034      64          1.000 (1.000 to 1.000), 3 seeds
   2     cfg-eb9ac17438  0.0002716     32          0.9333 (0.8850 to 0.9700), 3 seeds
   3     cfg-4392e6643c  0.000516      32          0.9000 (0.8150 to 0.9950), 3 seeds
   Close to the first: cfg-4392e6643c.
   The score of the first is the best of 3, so it is probably too good: evaluate it on data that the sweep did not use.
   ```

   With `seeds`, the mean over the seeds is ranked. A configuration is close to the first when their mean difference, seed by seed, is at most twice its standard error: these runs cannot tell the two apart. So a configuration whose seeds differ a lot can be close although another one with a better mean is not. One run per configuration cannot tell this at all, and the output says so. A configuration that failed, or that has no score for one of its seeds, is listed below as not ranked. There is no ranking when the configurations have different validation rows, targets, objectives, `seeds` or `select`, since their scores are not comparable.
6. **Random search.** With more than two or three fields, a grid grows fast. `sample` and `space` in place of `grid` draw `n` configurations:

   ```yaml
   sweep: sweep/1
   recipe: recipe.yaml
   sample: {n: 20, seed: 0}
   space:
     optimizer.lr: {log_uniform: [1.0e-5, 1.0e-2]}
     optimizer.weight_decay: {uniform: [0, 0.1]}
     batch_size: [32, 64]
   ```

   `uniform` draws a number between the two, `log_uniform` does it on a log scale (for a learning rate), both with 4 digits; a list gives one of its values, also for whole numbers. The values depend only on the seed, so every computer draws the same ones, and a larger `n` keeps the first configurations and adds to them.
7. Checked on CPU: four configurations of a small CNN (two learning rates, two batch sizes, 20 steps each) gave four complete runs in 39 s, and a second call skipped all four. Tests: `tests/unit/test_sweep.py`.

### 3.4 Evaluating the checkpoints

The validation of Section 1.3 scores classes and single values. For the curve of any other metric (word accuracy, AP), evaluate the checkpoints with the evaluator, also while the training goes on:

```bash
# one checkpoint, as any model
tysirai evaluate file://runs/crnn/checkpoints/step-000020000 --protocol lab/str-val@v1
# all of them, one row each: step, metric, run id
tysirai evaluate-checkpoints runs/crnn --protocol lab/str-val@v1 --every 2 --device cuda:1
```

1. `lab/str-val@v1` stands for a protocol of your own on a validation split, in a catalog of the [configuration](evaluation.md). `--every N` takes every Nth checkpoint; the last one is always taken.
2. The runs go to the run store, so a second call evaluates only the checkpoints that are new. The weights of the last checkpoint are those of `model/` when the recipe has no `select`, so both give the same run.
3. The command runs on its own: the trainer does not wait for it, and it reads only checkpoints that are whole. Give it another device than the training.
4. The leak check knows the training splits of the recipe, as for `model/`.
5. **Test parts.** A curve on test samples would choose the step on them. The command refuses a protocol unless every split is named as a validation split (`val...`, `dev...`) and is not the test part of a benchmark of the catalog. A training split or a split with another name is refused as well, since most datasets do not say which part is the test. `--allow-test` allows them, and each run it makes records it (`model.checkpoint` in `run.json`: `step` and `curve_on_test`). An evaluation of one checkpoint with `tysirai evaluate` records the step only.
6. No checkpoint is chosen, and the training does not stop early on these values.
7. A run started before `graph.json` existed is read with the graph of `model/`, once its training is done or resumed. The folder of a run with `seeds` is given one `seed-<seed>/` at a time.
8. `pairs/1` and `probe/1` recipes have no checkpoints.
9. A checkpoint of a run with adapters (Section 1.6) holds only the trained weights: the base is built again from `init`, as in a resume, checked against `adapter-base.sha256`, and the adapters are merged. A merge on another device than that of the training may round differently, so the last checkpoint and `model/` may then be two runs.
10. A checkpoint of an FSDP2 run has the same files and names (Section 3.1.1) and is read by the same code; this was not checked on a run with several GPUs. Tests: `tests/unit/test_train_progress.py`.

## 4. Limits of this version

1. Several GPUs run data parallel (DDP) or sharded with FSDP2 (Section 3.1.1). Several machines were checked only as two accelerate nodes on one machine (Section 3.1.2): runs on separate hosts are untested.
2. Augmentation in the recipe changes the image only: the transforms get no boxes, masks or keypoints, since the trainer reads none.
3. Validation during training scores classes and single values only; for other tasks (text, detection), evaluate the checkpoints (Section 3.4) or the final model (`file://<out>/model`).
4. The images of the next batch are read, decoded, resized and augmented in one thread while the step runs, and the run says `data: the next batch is read ahead`. The order of the rows and the augmentation of a row depend on the seed, the row and the epoch only, so the result is the same as a reading in the loop, and a part read ahead before a stop is read again at the resume. The reading stays in the loop, and the run says `data: read in the loop` with the reason, with `augment.transforms` (they draw from the generator of torch, which the step also uses), with a transform of the dataset (`with_transform`), and with the feature cache. When one thread cannot read a batch in the time of a step, use `--workers` (Section 1.10).

## 5. Training record on the Hub

A model trained with `tysirai train` and published on Hugging Face can show how it was trained
on its page:

```bash
python scripts/training_cards.py tysirai/CRNN-MJST-STR --version v1 --run <out> \
    --recipe-file src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml --commit <full sha> [--apply]
```

1. The script checks that the head is the version given and that the run trained it (the
   SHA-256 of `<out>/model/config.json` and `model.safetensors` are those of the manifest at
   the head), and that the log reaches the steps of the recipe, or the step at which `stop_early`
   ended the run.
2. It writes `training.json` (schema `training-record/1`: the recipe as it was run, the recipe
   file, the code commit, the GPU, CUDA, PyTorch and Python versions, the final loss and the
   mean of the last 1,000 steps) and the README generated again with a `## Training` section,
   in one commit. The board results already in the README are kept, and
   `scripts/board_cards.py` keeps the section.
3. The hardware is given as versions only (GPU, CUDA, PyTorch, Python), with no host name. A
   recipe whose model or datasets are not host names (`org/name@version`) is refused, as the
   recipe is published as it was run; the model may also be a graph file of the repository
   (`src/tysirai/...`), which the code commit publishes. The recipe file and such a graph must
   be files of `tysirai/tysirai` at that commit on GitHub, so push the commit first. For such
   a graph, the blob id that `tysirai train` recorded must equal the blob of the file at the
   commit: a run that read an edited copy, or that did not record it, is refused. Without
   `--apply` the script prints the section and writes nothing: read it before publishing. A version whose manifest lists a
   `training.json` of its own is left unchanged.
4. The folder of a linear probe (`probe.json` and `model/`) works in the same way. The record then
   holds the chosen `C` with the score that chose it in place of the loss, and `--commit` is a
   commit whose recipe file is the recipe of the fit. Two differences are allowed and written in
   the section: an encoder read from a local copy (the record names the published one), and other
   training data, as for the folds of a cross-validation. If the version publishes only its head
   (`head.safetensors`), the tensors of the head are compared.
5. A board reads the seed from the record: the row of a model trained with one seed says so
   ([leaderboards](../reference/leaderboards.md), Section 3).

## 6. Heads on frozen embeddings (`pairs/1`)

A `pairs/1` recipe trains the head of a verification model on the embeddings of a frozen
speaker model, with training triplets: a parent, its child and the child of another family,
with the gender and language codes of the parent and the child. The model is a graph (often a
stack with the speaker model as a component) that gives `embedding` and the outputs `left` and
`right` of a head of `tysirai.packs.voice.kinship` ([Voice models](../packs/voice/index.md)):

```yaml
recipe: pairs/1
model: graphs/affine.json             # a graph file (relative to the recipe) or a model name
slots: {speaker: tysirai/ECAPA-Speaker@v1}
protocol: voice/kinship-matched@v1    # its dataset, key layer and clips name the clips
split: train
triplets:                             # in the folder of the protocol
  file: train/kinshipvoice-matched-train-seed0.csv
  sha256: ...
head: head                            # the node trained by its `fit`
seed: 0
threads: 8                            # CPU threads of torch during `fit` (default 8)
settings: {epochs: 15, lr: 0.001}     # passed to `fit`
```

```bash
tysirai train recipe.yaml --out runs/affine          # CPU
tysirai evaluate file://runs/affine/model --protocol voice/kinship-matched@v1
```

1. The triplets file has the columns `left`, `right`, `negative` (clip names `<key>/<role>`, as
   in a trials file), `left_gender`, `right_gender`, `left_language` and `right_language`, and
   is checked against the SHA-256 of the recipe.
2. Every clip of the file is embedded once (output `embedding`); the head is then trained by
   its `fit(triplets, seed=..., **settings)` alone, on CPU, from the seed of the recipe, with
   `threads` torch threads. The thread count, the torch version and, for the null-space
   projection, the number of BLAS threads (the head uses one) change the weights in the last
   bits, and some heads move by up to 0.02 EER with them; embeddings that differ in the last
   bits move them by up to 0.023 EER on KinshipVoice. With torch 2.7.1, 8 threads and the
   embeddings of the paper, the heads give the KinshipVoice numbers exactly, except the
   TripletNet, which standardizes test negatives differently ([Voice models](../packs/voice/index.md),
   Section 4: up to 0.006 EER).
3. `slots` fill the slots of a graph file. With a model name or an address they are refused.
4. The output folder holds `recipe.json` (the recipe with the seed and the slots that were used),
   `train.json` (the model, the slots, the seed, the triplets file, the framework version, the environment, the code and what `fit` returned) and
   `model/`. There is no resume: a head trains in seconds to minutes.
5. `tysirai.train.pairs.train_pairs` takes `seed` and `slots` to override the recipe, and
   `embeddings` (clip name to embedding) to train on embeddings computed elsewhere.

## 7. Linear probe (`probe/1`)

A `probe/1` recipe fits a logistic regression, or a linear support vector regression for numbers, on the features of a frozen encoder, the
evaluation of pathology foundation models ([protocols](../reference/protocols.md), Section 15). It needs
scikit-learn (`pip install "tysirai[train,report]"`) and runs with `tysirai train`:

```yaml
recipe: probe/1
model: tysirai/<encoder>@v1          # a model name, a file:// folder, or a graph file
features: encoder:features           # the node:port read as features, (B, D)
data:
  train: [{dataset: tysirai/NCT-CRC-HE@v1, split: train}]
  val: []                            # empty: `holdout` of the training rows choose C
  media: image
  target: tissue
classes: 9                           # the targets are the class numbers 0 to classes - 1
labels: multiclass                   # or multilabel: each target is a list of classes 0/1
C: [0.001, 0.01, 0.1, 1.0, 10.0]
select: balanced_accuracy            # or accuracy, f1_macro, quadratic_kappa, auroc; auroc_mean for multilabel
holdout: 0.1
holdout_group: null                  # or card: the patient or subject that the dataset card names;
                                     # or a regex on the sample id, for example '(\d{8})_'
folds: null                          # or 5: in place of `holdout`, every row is used to choose C
max_iter: 1000
class_weight: null                   # or balanced, sqrt_balanced, or one number per class
seed: 0
task: medical/classification/multiclass  # of the saved graph; default: the encoder's
```

1. Features. The encoder runs once on each split, frozen, and its output is cached in `TYSIRAI_CACHE/features/<key>.npz` (`tysirai.train.features`). The key is the SHA-256 of the graph and weights of the encoder, its node types as resolved (with their versions), the output read, the card and files of the split, and the media and target read; a change of any of them gives a new file. The split is read on every call, so the copy is checked and the labels are those the reader gives now; only the features come from the cache, and only when their sample ids match. The output must come from nodes the model runs (the public graph); a node outside it would get state that was not loaded, and is refused. A batch with images of different sizes runs once per size, as in the evaluator, unless the graph input accepts images of different sizes (RFMiD has photographs of three sizes).
2. Fit. The features are standardized with the mean and standard deviation of the training rows, then scikit-learn `LogisticRegression` (L-BFGS) is fitted for each `C` on the training rows without the validation rows: the `val` splits, or `holdout` of the training rows drawn with `seed`. With `class_weight: balanced` the weights of each fit come from its own rows; `OUT/probe.json` gives those of the last fit, on all the training rows. With `holdout_group`, the holdout takes whole groups, drawn until they hold `holdout` of the rows, so no group is on both sides. `holdout_group: card` takes the clusters of the dataset cards (`samples.cluster` or `clusters.tsv`, for example the patient). The dataset is part of the group, and the rows of a dataset whose card names no cluster are drawn one by one; when no card names one, the fit stops. Any other value is a regex on the sample id: its first group names the group of a row (`(\d{8})_` gives the patient of an NIH ChestX-ray14 image), and a sample id without a match stops the fit. Without `holdout_group` single rows are drawn; when a card names a cluster, a warning says so, since images of one patient on both sides make the scores in `probe.json` too good. A `val` row that is also a training row (same card and version, split and sample id), or a row read twice, stops the fit. The `C` with the best `select` on the validation rows is kept (the first on ties), and the head is fitted again with it on all training rows. `select` is scored as the multiclass protocols score it ([protocols](../reference/protocols.md)): `quadratic_kappa` is Cohen's kappa with quadratic weights of the class of highest probability, for ordered grades; `auroc` is, with two classes, the AUROC of the probability of class 1, and with more the mean of the AUROCs of the classes. `class_weight` weights the classes in the fit by the rules of Section 1.12, from all the training rows (not for number labels); `probe.json` gives the count and the weights as `classes`.

   A holdout of 10% of a small dataset is a few images, and the `C` it chooses is mostly chance. `folds: 5` takes its place (not together with `holdout` or `data.val`): the training rows are split into 5 parts drawn with `seed`, each part is held out once, and the score of a `C` is the mean over the parts. The classes are spread evenly over the folds (scikit-learn `StratifiedKFold`; with `labels: multilabel` a row counts for the rarest of its classes), and with `holdout_group` each group is in one fold (`StratifiedGroupKFold`). Equal scores are decided by the lowest log loss, not by the order of the list (for number targets, whose score is the error itself, the first is kept). A class with fewer rows (or groups) than folds is named in `select.fewer_than_folds` of `OUT/probe.json`; when every class has fewer rows than folds, the rows are shared out without regard to their class. When a class has no row in the training part of a fold, `select.log_loss` can be very large (above 100). The same is added for each `C`, so this does not mean a bad fit. Folds need about as many times more fits as there are folds; the features are still computed once. Use them below about 5,000 rows, and a holdout above, where it is large enough.

   With or without folds, a warning says when the best `C` is the smallest or the largest of the list, since a longer list may then hold a better one; it does not when every `C` has the same score. When the rows that choose `C` give no AUROC at all, because each class has one value only among them, the recipe is refused before the first fit.
3. Model. The standardization is folded into the linear layer, so `OUT/model` is the encoder graph and one `cls.LinearHead@1` node (`probe`) reading the raw features, with the outputs `cls:logits`, `cls:probs` and `cls:label`, and the task `task` when the recipe gives one (an encoder graph usually has an embedding task); it is evaluated and published as any graph model. `OUT/probe.json` records the recipe, the score of each `C` (with `folds` the mean, and also `select.spread`, the standard deviation over the folds, and `select.log_loss`), the iterations of each fit and whether they converged (`converged: false` when a fit reached `max_iter`; raise it then), the unit and the number of groups held out (`select.unit`: the unit of the card, one per dataset when they differ, `group` for a regex, `row` without groups), the `C` kept, the cache keys of the features and the environment, and `OUT/model/training.json` the splits, for the leak check of an evaluation. They are written in a staging folder next to `OUT`, which is then renamed to `OUT`, so a stopped fit leaves no model without its record. An unreadable cache file is computed again.
4. Multi-label targets (`labels: multilabel`, for example the 14 findings of NIH ChestX-ray14). Each target is a list of `classes` values 0 or 1. One binary `LogisticRegression` per class is fitted on the same standardized features (a class with one value in the training rows gets the constant logit of that value), `C` is chosen by `auroc_mean`, the mean of the per-class AUROCs on the validation rows (`select: auroc_mean` is required, and allowed only here), and the head is `cls.MultiLabelHead@1`, with the outputs `multilabel:logits` and `multilabel:probs` (the sigmoid of each logit).
5. Number targets (`labels: number`, for example an age). The head is a linear support vector regression (scikit-learn `LinearSVR` with the squared epsilon-insensitive loss), saved as `reg.LinearSVR@1` with one output. `classes` is not given, `select: mae` is required and allowed only here (the lowest error is kept), and these fields are added:

   ```yaml
   labels: number
   output: age:years         # the output of the saved graph
   semantic: age.real        # and its tag
   epsilon: 1.0              # errors below it cost nothing, in units of the target
   keep: 0.05                # share of the features kept, by their Fisher score; default 1.0, all
   interval: 5               # width of the classes of the Fisher score
   select: mae
   ```

   The features kept are chosen and scaled to [0, 1] on the rows of each fit, so the validation rows have no part in it. Both steps are folded into the linear layer: a feature left out has the weight 0, and the model stores no training row, as a kernel machine would.
6. Prefix of a protocol (`data.prefix: age/utkface@v2`, for any kind of labels). The prefix graph of that protocol, for example the face detector and the alignment, runs on the images first, and the encoder reads its output, as in an evaluation. The prefix is part of the cache key. A row where the prefix finds nothing is left out of the fit, and `OUT/probe.json` records their number (`rows_without_prefix_output`).
7. Handcrafted encoders. The encoder can be a graph without weights to learn: `texture.Histograms@1` gives histograms of LBP, LPQ and BSIF codes in the blocks of an image pyramid. The recipes `lbp-bsif-svr.yaml` and `pml-svr.yaml` of the age pack use it. `model` can be a graph file given relative to the recipe.
8. There is no augmentation and no resume: the features are those of the images as stored. Tests: `tests/unit/test_probe.py` and `tests/unit/test_texture.py`.

## 8. Arrays with missing cells

A depth map, a range image or a signal often has cells without a measurement. The card says which stored value marks them (`missing`, [dataset cards](../reference/dataset-cards.md), section 12), and the node `array.Prepare@1` fills them and scales the others. This example trains a small network on depth maps in metres, where 0 means missing.

The entry in the card:

```yaml
samples:
  id: "{path}"
  media: {depth: array}
  arrays:
    depth: {shape: [1, 64, 64], stored: uint16, scale: 0.001, unit: m, missing: 0}
layers:
  label: {type: cls.label, scheme: the class of the object}
```

The graph, `depth.json`:

```json
{
  "schema": "graph/1",
  "task": "image-classification",
  "inputs": {"depth": "tensor"},
  "nodes": {
    "prepare": {"type": "array.Prepare@1",
                "args": {"missing": 0, "fill": "mean", "mean": [4.0], "std": [1.2], "clip": [0.2, 10.0]},
                "inputs": {"values": "depth"}},
    "conv": {"type": "torch.nn.Conv2d", "args": {"in_channels": 1, "out_channels": 24, "kernel_size": 3, "stride": 4},
             "inputs": {"x": "prepare:values"}},
    "act": {"type": "torch.nn.ReLU", "inputs": {"x": "conv:out"}},
    "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "act:out"}},
    "head": {"type": "cls.LinearHead@1", "args": {"in_features": 6144, "num_classes": 2},
             "inputs": {"features": "flat:out"}}
  },
  "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs", "cls:label": "head:label"}
}
```

The recipe names the medium, and nothing else changes:

```yaml
recipe: recipe/1
model: depth.json
data:
  train: [{dataset: lab/Depth@v1, split: train}]
  media: depth
  target: label
loss: {type: cross_entropy, logits: "head:logits"}
optimizer: {name: adam, lr: 0.002}
epochs: 20
batch_size: 64
```

```bash
tysirai train depth.yaml --out runs/depth --check
tysirai train depth.yaml --out runs/depth
tysirai evaluate file://runs/depth/model --protocol lab/depth@v1
```

The steps of the node, always in this order:

| Step | Argument | Meaning |
|---|---|---|
| 1 | `missing` | The value that means missing, as in the card, or `"nan"`. Without it every value counts. |
| 2 | `clip` | The lowest and the highest value, for the outliers of a sensor. A missing cell is not concerned. |
| 3 | `mean`, `std` | One value per channel, in the unit of the card. |
| 4 | `fill` | What a missing cell gets: `mean` (default), which is 0 after the scaling, or a number in the unit of the card. |
| 5 | `mask` | `true` adds one channel per input channel, 1 where the cell is missing. The next layer then has twice as many input channels. |

1. Compute `mean` and `std` without the missing cells. With them, the scale is wrong.
2. The output `mask` is True where a cell is missing, for a node of your own that needs it.
3. The arrays are `(B, C, H, W)`, `(B, C, T)` or of any other rank with the channels second, or a list of arrays. A list of equal sizes is stacked to one batch; with different sizes the output is a list too, and the next node must accept one.
4. The node does not resize: a depth must not be interpolated across a missing cell.
5. The settings are part of the graph, so the model prepares its input in the same way in an evaluation, a pipeline and an export.
