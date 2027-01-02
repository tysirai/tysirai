# Evaluation and runs

An evaluation runs one model on one protocol with your local copies of the data, and writes one
run: every prediction, the scores, and what was evaluated.

```bash
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --device cuda
tysirai runs list
tysirai runs merge /path/to/runs/of/another/machine
```

```python
import tysirai

run = tysirai.evaluate("tysirai/CRNN-STR@v1", "str/benchmark@v1", device="cuda")
run.metrics["averages"]["classic"]["word_accuracy"]
run.predictions("IIIT5K")[0]  # {"sample_id": "test/0", "prediction": "private", "label": "PRIVATE"}
```

The datasets of the protocol must be scanned first (see [Datasets](data.md)). Options:
`--device` (default `cuda` when available, else `cpu`), `--batch-size` (default 64), `--limit N`
(the first N samples of each dataset), `--trust-code`, `--json`, and two options for ablations:

1. `--datasets SVT,IC13`: only these datasets of the protocol (`datasets=[...]` in Python).
   Groups left without a dataset are not averaged.
2. `--set NODE.ARG=VALUE`, repeatable: the model with one node argument changed, and the same
   weights (`overrides={...}` in Python). The value is read as JSON when it parses (`true`, `3`,
   `[32, 128]`), else as text:

```bash
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --set processing.keep_ratio=true
tysirai evaluate tysirai/Qwen3-VL-2B-STR@v1 --protocol str/benchmark@v1 --datasets SVT,multi-words   --set "prompt.text=What text is written in this image? Reply with only the text, nothing else."
```

Both give runs of their own: a subset changes the content of the protocol, and an override the
graph, so their runs are never taken for runs of the published model on the whole protocol (a
board refuses them). The run record keeps the published name and lists the overrides
(`model.overrides`).

With `--corruptions corruptions/basic@v1` (`corruptions=` in Python) the model is also scored on
changed copies of the test images: noise, blur, JPEG compression, less contrast and less light, at
the levels 1, 3 and 5. The command prints the primary metric for every change and level, and the
mean loss against the images as they are:

```bash
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --corruptions corruptions/basic@v1
```

It takes one pass over the data for every change and level, 15 more than usual. The passes are
stored one by one as `predictions/<dataset>@<change>-<level>.jsonl`, so an interrupted run goes on
after the last saved batch, and `--limit` and `--shard` work as usual. `tysirai runs score` gives
other metrics for the changed images too. This is a run of its own too:
`run.json` names the set (`corruptions`), and a board of the protocol never takes it. The changes
are described in [Protocols](../reference/protocols.md), Section 18; a protocol that names them has
its own board.

With `--check`, `evaluate` finds before a long run what would stop it, and writes no run: the
device, the protocol against its dataset cards, the local copies, the model, whether the store
already has the run, the training data of the model against the test samples, and one batch of each
dataset, predicted and scored in a temporary folder. Nothing is downloaded, so a model that is not
in the cache is `not checked` (fetch it with `tysirai models get`). A model that was chosen on a
split which is scored is a warning. Exit code 1 when a check
failed; the [training guide](training.md) describes the statuses.

## 1. The run and its id

A run is identified by a hash of:

1. the model: the hash of its graph and of the bytes of its weights, so a changed weight gives a
   new run, whatever name it was loaded under; for an exported file, its SHA-256 too
   ([Exporting a model](export.md), Section 6);
2. the protocol: its name, version and content;
3. the data: for each dataset of the protocol, the SHA-256 of its card, its version, its split,
   the variant that was read (a derived copy such as `crops-2021` is named in the run), and the
   SHA-256 of the files of the split;
4. the limit, and the version of TysirAI. Between two releases `main` has a development version
   (`0.2.1.dev0`), so its runs never carry the version of a release. The runs of v0.1.7 and the
   ones made from `main` right after it both say `0.1.7`: the commit in `run.json` (`code`) tells
   them apart.

The device, the batch size and the machine are recorded but not hashed: the same evaluation
made on another machine has the same id. When the store already has a run with that id,
`evaluate` returns it without running the model again, and says so when the device or the
batch size asked differ from those of the run, or the `torch.autocast` around the call. The
settings also record the precision: `dtype`, the dtypes of the weights, and `autocast`, the dtype
of the autocast or `null`; on a GPU `bfloat16` can change some predictions. A run made in shards lists the settings, the
environment and the code of each shard in `shards`. A run that was interrupted and resumed
lists the start, the settings, the environment and the code of each attempt in `attempts`,
and `evaluate` prints a warning when the attempts used different settings (a model whose
output depends on the batch then gives predictions of mixed settings).

The code is not hashed either. `run.json` records it as `code`: the git commit and whether the
source files of the package were changed (`dirty`), when TysirAI runs from a git checkout, and
`null` for both from an installed package, and `sources`, the SHA-256 of its Python files. A reused run made by another commit, or a reuse from
a changed checkout, prints a warning: remove the run from the store to evaluate the new code. A
leaderboard does not take a run made from a changed checkout, in any of its shards or attempts.

A node, a metric or a set of corruptions can come from a package outside TysirAI (a plugin, or a
class named by its import path with `--trust-code`). `run.json` then has `plugins`, one entry per
such package that the run used: its `nodes`, `metrics` and `corruptions`, the `version` of its distribution (`null` for a module
without one) and the `sha256` of its Python files. When these files changed since the stored run
was made, a reuse prints a warning, also with TysirAI installed from PyPI. Three limits:

1. The name of the package is not recorded, as a run folder is published as it is and the name
   may be private. The names of the registered node types, the metrics and the sets are recorded.
2. The hash covers the package that gives the node, not the other packages that it imports.
3. A run made before this field existed has nothing to compare, so its reuse prints nothing.

Before any model or sample is read, `evaluate` checks the protocol against the cards of its
datasets (the card, the splits, the benchmark and part, the layers and the media) and stops with
the list of problems.

The evaluator also refuses a run whose test samples are in the training data of the model, as
its card names it by benchmark and part. When it cannot compare them, `run.json` records
`leak_check` of the dataset as `unknown` with the reasons, and the evaluator prints them: the
model has no card, its training data is undisclosed, a training dataset is another dataset or
has no benchmark part, the part is on another version of the dataset, or the variant read has
no file of its split. Otherwise `leak_check` is `checked`. A model that `tysirai train` wrote has no
card yet: the evaluator reads `training.json` in its folder, which names the training splits
of the recipe. A run that scores a whole training split is refused; a split of the same card
that is not scored shares no sample with the test; a part of the scored split chosen by an ids
file is `unknown`, as its ids are not in the record, and so is a training that started from
other weights (`init` is not `scratch`) or names a dataset without its version. When a scored split
chose the model (`selected_on` of the record: the validation splits of a recipe with `select`, or
the `val` splits of a probe), `leak_check` is `selected`: the score is not a test score, and a
board shows the overlap of such a run as unknown. A record written by v0.1.7 or earlier does not
name these splits.

A published model is checked in the same way by the `training.json` of its repository, in addition
to its card: the file of the loaded version, or the record beside the versions
([training](training.md)) when it is of the loaded version. What the training started from is then
taken from the card. Without such a record, and offline for a record beside the versions, only the
card is used. When the host cannot be reached, the evaluation goes on and `leak_check` is
`unknown` with this reason. The record beside the versions does not have the units of arrays.

The components of a stack are checked in the same way, each by its own card and record, and a
message starts with the name of the component (`component det: ...`). Four points:

1. A stack without a card is `checked` when each component is, and all its weights are in them.
2. When the card of the stack names its training data, what is not known of a component is not
   listed. A component that was trained on the test samples is refused all the same.
3. A saved stack does not have the records of its components. Those of a published component are
   read from its host; a component from a local folder is `unknown`.
4. An oracle has no training data, so it is not checked. The units of arrays are not compared for
   a component.

For a model trained on numeric arrays, `training.json` also has `arrays`: the unit and the missing
value of the training data, or the unit of each field of a lidar scan, and the sensor when the model
converts scans to range images. A test set with another unit, missing value or sensor is refused
before the first batch ([dataset cards](../reference/dataset-cards.md), sections 12 and 13). `run.json` has both descriptions in `arrays`, per dataset and medium (`test` and
`model`, which is `null` for a model without the record); the id of the run does not change.

When the model was trained on another dataset, a reviewed overlap report
([data](data.md), section 7) says which test images are also in its training data. `leak_check`
then has an `overlap`: `samples`, the scored samples that are in the training data, `of`, the
scored samples, `without`, the scores without them, and `reports`, the files used with their
SHA-256. The status stays `unknown`, as a search that finds nothing is not a proof. The scores of
the run, its id and its place on a board do not change. A run that is already in the store keeps
its record: a report added later counts in new runs only. A model card needs the benchmark and
part of its training data, and a part of a split chosen by an ids file is not compared.

During an evaluation, each tensor that goes into or out of a node is checked against the port
the node declares: its rank (a `...` stands for any number of dimensions) and the family of its
dtype (float, integer, bool), not its width, so a half precision run fits a `float32` port. A
tensor that does not fit stops the run with the node and the port named, for example `node
'head' (cls.LinearHead@1): input 'features' is declared Tensor(B, D), got shape (4, 5, 8),
float32`. Other values (lists of clips, texts) are not checked. Outside an evaluation the check
is off; turn it on with `model.executor.check_ports = True`. A prediction that is NaN or
infinite (a number or a class score) is a failure of its sample, counted in `failures`, and
never a score.

## 2. The run folder

```
<store>/<id>/run.json                  identity, model name and provenance, taxonomy
                                       record, settings, environment, complexity,
                                       times, SHA-256 of every file
<store>/<id>/metrics.json              scores per dataset and averages per group; `cut`, the cut answers
                                       per dataset, for a VLM that marks them; `answer_mass`,
                                       how much probability the counted answers of a VLM hold
<store>/<id>/predictions/<name>.jsonl  sample_id, prediction, label; `cut` when the answer was cut;
                                       `<name>@<change>-<level>.jsonl` for the changed images
<store>/<id>/models/<hash>.json        another model that reused the run: name, provenance
```

The model name and its card are not part of the identity, so the same weights published under
another name or version (a new card version, or a staging folder evaluated before publication)
give the same run. When `evaluate` reuses a run for a model with a name that the run does not
list yet, it adds that model to `models/`. A leaderboard finds the run under every model it
lists, and still checks that the provenance files are the published files. `models/` is
outside the files of `run.json`, so the run and its id do not change; `merge_runs` copies it
too.

The store is `TYSIRAI_RUNS`, or `runs` in the TysirAI folder (`TYSIRAI_HOME`, or `~/.tysirai`). A run is made in `<store>/.partial/<id>/`
and moved in place when complete, under a lock per run id. Each batch of predictions is appended to
`predictions/<dataset>.jsonl.part` as it is made, so an interrupted run, run again with the same command,
resumes after the last saved batch (the saved samples must be the first ones of the dataset, in order;
else the dataset starts again). Predictions are kept only when the same code made them: the attempt
records the SHA-256 of the Python files of TysirAI and of the packages that give a node or a metric,
and whether the checkout had changes. If one of them differs, `evaluate` prints `the code changed
since the interrupted attempt: its predictions are made again` and starts the run, or the shard,
again. Another commit with the same source files is the same code. A line cut by the interruption is dropped. While it runs, the command prints
`<dataset>: <done> of <total> samples, <rate>/s, about <time> left` at the first batch, then at most once a
minute, and at the end of the dataset. Verification protocols (trials) keep the older rule: a dataset is
kept only when it is complete. Runs hold no local path or machine name: the environment lists
the Python and library versions, the operating system, the processor and the GPU. Its field
`dependencies` gives the version of every installed direct dependency of TysirAI, core and
extras (`transformers`, `opencv-python-headless`, `scikit-learn`, ...), and `packages` the
version of every installed package that TysirAI depends on, directly or not (`numpy`,
`safetensors`, ...). A package that TysirAI does not depend on, a package of your own for
example, is not named. `weights_from_folders` is there only when a file of weights came from a
folder of the setting `weights` ([Datasets](data.md), Section 3): it has the repository, the
commit and the path in the repository, never the folder. It names every such file that the
process has read, so a run of a second model in the same process also names those of the first.
None of these fields is part of the run id.

Complexity is measured once per model and kept in `<store>/.complexity/`: parameters, bytes of
the weights, and the FLOPs of one forward pass on the first sample of the protocol, kept per
model and input shape (later runs with the same shape reuse it; the protocol is recorded), counted by
`torch.utils.flop_counter` (operations outside PyTorch, such as Pillow resizing, are not
counted). The count depends on the PyTorch version, which is recorded with it
(`flops_counter`). One multiply-add is two FLOPs. The fused kernels of PyTorch for attention and
LSTM layers are off during the count, since the counter would take them as 0. A value kept by a
version that counted in another way is measured again.

`tysirai runs list` lists the runs of the store. To find the runs that used something:

```bash
tysirai runs list --dataset tysirai/IIIT5K-STR           # every version of the dataset
tysirai runs list --model tysirai/CRNN-STR@v1 --protocol str/benchmark
tysirai runs list --outdated                             # a dataset card changed since the run
```

1. A name without a version matches every version. The filters can be combined. `--model` also
   finds a run through a model that reused it (`models/`).
2. `--outdated` compares the SHA-256 of each dataset card in the run with the card of the
   catalogs in use: the card is `changed`, or `unknown` when the catalogs do not have this
   version of the dataset. The same evaluation made now would be another run.
3. A run that cannot be read is always listed, with its error.

## 3. Several machines

Runs made on several machines (a local GPU, servers reached over SSH) are copied into one store
with `tysirai runs merge SOURCE`. Each run is checked against the SHA-256 recorded in its
`run.json` before it is copied. A run that the store already has with the same files is skipped;
a run with the same id and other files is a conflict: it is reported and never overwritten, and
the command exits with 1.

A board is spread over machines by model or by protocol, one evaluation per run:

1. On every machine, the same TysirAI version and the same catalog version
   (`tysirai catalog status`). The TysirAI version is part of the run id (Section 1). The catalog
   version is not, but the content of the protocol and the SHA-256 of the dataset cards are: a
   catalog version that changes them gives runs of their own, which the board of the other
   machines does not use.
2. On every machine, its own data registry: `tysirai data scan` on its local copies (see
   [Datasets](data.md)). The SHA-256 of the files is in the run id, so a copy with other files
   gives another run.
3. Each machine evaluates its share into its store. For a clean run, set `TYSIRAI_RUNS` to a new
   folder: `evaluate` reuses any run that the store already has.
4. The stores are copied back (for example with `rsync`) and merged into one, or given to the
   board build as they are (`STORE_A` and `STORE_B` are the copied stores):

```bash
tysirai runs merge STORE_A
tysirai runs merge STORE_B
tysirai leaderboard build medvqa-slake --out board/
# or, without merging:
tysirai leaderboard build medvqa-slake --out board/ --runs STORE_A --runs STORE_B
```

5. Before a release, `scripts/release_check.py` builds the board again from the runs (it takes
   several `--runs` too) and compares it with the published rows.

A run made from a source checkout records the version of its `pyproject.toml`; before v0.1.5,
an editable install that was not installed again after a version bump recorded its old version.

One slow run, for example a VLM asked 14 questions on each of 25,596 chest X-rays, can be split
over the GPUs of one machine with `--shard I/N`, one process per GPU:

```bash
for i in 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$((i - 1)) tysirai evaluate MODEL --protocol cxr/nih14@v1 --shard $i/4 &
done
wait
```

1. Shard I predicts the samples at positions I-1, I-1+N, I-1+2N, ... of each dataset, in the
   order of the protocol (the batch size does not change it), into
   `<store>/.partial/<id>/shards/I-of-N/`, under a lock of its own, so the shards run side by
   side. A shard makes no metrics and no `run.json`, so it is never a run and never a board row.
2. The shard that finishes last finds all N, puts the predictions back in protocol order, removes
   the shards and completes the run as a run made in one piece: the same id, predictions,
   metrics and files. The other shards print that they are done and return no run.
3. An interrupted shard resumes like a run, by the same code only: run it again. Shards made by
   different code are combined with a warning, and the record lists the code of each. Shards of another N in the same work
   folder are refused; remove them, or keep the same N.
4. On several machines, each one runs its shards into its own store, with the same model,
   catalog and data files (they are in the run id). `runs merge STORE` copies the finished
   shard files of the copied store, then any shard run again on the target finds all N and
   completes the run (its own predictions are kept, so it does not predict again):

```bash
tysirai runs merge STORE_B                                     # shards 3 and 4, from machine B
tysirai evaluate MODEL --protocol cxr/nih14@v1 --shard 1/4     # completes the run
```

   A shard file that the target has with other bytes, or shards of another N, is a conflict and
   is not copied. A shard still running gives the files of the datasets it has finished, and a
   shard running on the target is skipped: merge again when it is done.
5. Not yet: verification protocols and oracle stacks.

## 4. Latency, throughput and peak memory

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 tysirai benchmark-latency tysirai/CRNN-STR@v1 --device cuda
```

```python
from tysirai.eval.latency import benchmark_latency

result = benchmark_latency("tysirai/CRNN-STR@v1", device="cuda")
```

An image classification model is timed on its single-label or multi-label protocol, here 32
images per call:

```bash
tysirai benchmark-latency tysirai/MedSigLIP-448-Figshare@v1 --protocol brain/figshare@v1 \
  --batch-size 32 --device cuda
```

The folder of an exported file (`file://FOLDER`) is timed in the same way, on the CPU
([Exporting a model](export.md), Section 6.2).

The setting is that of the STR study (DTR `scripts/latency.py`):

1. Batch size 1 (`--batch-size`), on the first 210 images of the first dataset of the protocol,
   IIIT5K for `str/benchmark@v1` (`--dataset` names another), read from the local copy as
   `evaluate` reads it. Text protocols and single-label and multi-label protocols with one
   input are accepted.
2. The first 10 images (`--warmup`) are run once and not timed; the next 200 (`-n`) are timed
   2 times (`--repeats`).
3. Each call of `batch_size` images is timed around the call that `evaluate` makes: the conversion to a tensor, the
   copy to the device, and the model with its preprocessing and decoding (generation for a VLM).
   Reading the dataset is not timed. On a GPU the time is taken after the device synchronizes (`tysirai.devices.synchronize`).
4. Peak memory is the memory allocated by PyTorch on the device over the timed passes, weights
   included (`max_memory_allocated` of the device module; `null` on the CPU or a device that does
   not report it). The peak counter of the device is reset after the warm-up, for the whole
   process.
5. Energy is read from the energy counter of the device before and after the timed passes, with
   xpustat (`pip install "tysirai[monitor]"`): `joules_per_crop` is the energy between the two
   readings divided by the number of timed images, and `mean_power_w` that energy divided by
   the time between the readings (each timed at the middle of its query). The interval also
   holds part of the two queries, a small share of a run of hundreds of images (on NVIDIA a
   reading takes well under a millisecond, as `xpustat.read` keeps NVML open). The counter
   covers the whole device, so other work on it in the same time is counted too; the xpustat
   device is found once, by its UUID. `null` on the CPU, without xpustat, or on a device
   without a counter (xpustat 0.8 reads one for NVIDIA, AMD, Intel and Apple GPUs).

The JSON gives the protocol, the dataset and the batch size; the mean, median and 90th
percentile in milliseconds per image (the time of a call divided by its images: `ms_per_crop_*`
for text, `ms_per_image_*` for classification); the throughput (`images_per_second`, the timed
images over the time of the timed calls); the peak memory in GiB; the energy per image
(`joules_per_crop` or `joules_per_image`) and mean power; a check that the model works on the
first timed pass (the word accuracy for text, the number of images whose scores are not finite,
`failures`, for classification); the device name, the torch version and the number of torch
threads. Measure on a GPU that runs nothing else. On a
shared machine, set `OMP_NUM_THREADS`: with one thread per core, generation by a VLM can be much
slower when other jobs use the CPU.

## 5. Comparing runs

`tysirai compare` compares two or more runs of one protocol by pairs, for the text and tables
of a paper:

```bash
tysirai compare 0f3a9c2b1d4e5f60 7b8c9d0e1f2a3b4c 5d6e7f8091a2b3c4 --latex compare.tex
```

1. The runs must be of the same protocol, have read the same data and have the same sample ids;
   their values are scored again from the predictions and must equal the metrics of each run.
2. For each pair (the first run minus the second): the difference of the metric (`--metric`,
   default the primary), as the mean over the averaged datasets, in the unit of the metric. For
   a metric that is a mean of per-sample values (MAE, word accuracy), it is the mean of the
   paired differences over the samples that both runs score.
3. Its interval is a paired percentile bootstrap (`--resamples`, default 2,000, `--seed` and
   `--confidence`): both runs are scored on the same resamples. A dataset whose card names a
   cluster (the patient of an X-ray) is resampled by whole clusters, as on the boards.
4. The p-value is the two-sided bootstrap p-value of a difference of 0, `2 (1 + k) / (B + 1)`, at most 1: `B`
   is the number of resamples and `k` the number of them on the rarer side of 0. It is never 0;
   with 2,000 resamples the smallest value is 0.001. `p_holm` corrects the p-values of one call
   with Holm's method. When `B` is too low for any `p_holm` to reach 0.05 (2,000 resamples with
   more than 50 pairs, which is 11 runs), a warning names the number of resamples needed.
5. For a metric that is right or wrong per sample (word accuracy, exact match, single-label
   accuracy), `mcnemar` gives McNemar's exact test: `b` the samples that the first run gets
   right and the second wrong, `c` the reverse, its p-value and `p_holm`. It treats the samples
   as independent, also on a dataset with clusters.
6. Missing answers are treated as on the boards: a per-sample metric leaves the sample out (a
   text metric scores it), and a classification metric fills it as its card says.
7. `differences` lists the versions and settings that are not the same in all the runs, with the
   values of each run: the version of TysirAI, the limit, the metric card, the overrides and
   oracles of the model, the device, batch size, dtype and autocast, the commit and `dirty`, Python, the system,
   the GPU and its runtime, and the packages. The command also names them in a note on stderr.
   They refuse nothing and change no number: you decide whether a difference matters. A run
   made in shards or in several attempts can have several values. A value that a record does not
   have is `unknown` and always listed; when a record has no full package list (older runs),
   only the short list `libraries` is compared.

The JSON gives each run with its value and each pair with `difference`, `interval`, `p_value`,
`p_holm` and `mcnemar`; `--latex` also writes them as a table (booktabs rules). Friedman and
Wilcoxon tests across datasets are not given: they have little power on one to three datasets.

## 6. Scoring a prediction file

Predictions made by other code (PyTorch, Lightning, an API) are scored on a protocol without a
TysirAI model, with the labels of the local copies of its datasets:

```bash
tysirai score predictions.jsonl --protocol brain/figshare@v1 --name "Our method"
```

The file has one JSON object per line, as `predictions/<name>.jsonl` of a run:

```json
{"dataset": "Figshare", "sample_id": "100360/1.mat", "prediction": [0.10, 0.75, 0.15]}
{"dataset": "Figshare", "sample_id": "100360/2.mat", "prediction": null}
```

1. `sample_id` is the id of the sample in the dataset card; `dataset` is the name of the
   dataset in the protocol, and may be left out when the protocol has one dataset.
2. A prediction is one probability per class, in the order of the classes of the protocol
   (single-label protocols), or a text (text protocols). `null` is no answer. Single-label
   classification and text protocols are accepted in this version.
3. The labels are read from the local copy, never from the file. A sample that the file does
   not name is a missing answer, scored as on the boards (wrong; an empty text). A repeated id,
   an id that the dataset does not have, or a dataset with no line at all stops the scoring,
   with their numbers.
4. The result is a run of the run store, with the SHA-256 of the file and the number of
   missing answers (samples not named and `null` predictions) in `scored_from_file`;
   `tysirai compare` reads it. No model ran, so `leaderboard build` and `tysirai report` never
   take it. The same file with the same `--name` on the same data reuses the run.

## 7. Combining runs into an ensemble

The mean of the predictions of several models is often better than each of them. When every
model has a run on the same protocol, no model has to run again:

```bash
tysirai runs combine 0f3a9c2b1d4e5f60 7b8c9d0e1f2a3b4c 5d6e7f8091a2b3c4 --name my-ensemble
```

1. The runs must be of the same protocol, have read the same data, and have the same samples and
   labels. Every problem found is in the message, with the id of the run.
2. The prediction of a sample is the mean over the runs: of the probabilities for single-label
   and multi-label classification, of the numbers for regression (then bounded by the `clip` of
   the protocol). Class numbers, yes or no answers, texts, boxes and pairs have no such mean and
   are refused, and so are multi-label scores out of 0 to 1.
3. `--weights 1,1,2` gives one weight per run, in the order of the command; only their ratios
   count. The order of the runs does not change the result.
4. A sample that one run did not answer has no answer in the result, and is scored as the
   protocol says. With `--missing others` it gets the mean of the runs that answered it. The
   record keeps this choice and the numbers of such samples.
5. The result is a run of the run store. Its record names its members with their weights in
   `combined`; `tysirai compare` and `tysirai runs score` read it. No model ran, so
   `leaderboard build` and `tysirai report` never take it. The same members, weights and name
   reuse the run.
6. The command shows the primary metric of the result and of each member, and the paired
   difference to the best member with its interval and p-value (section 5). The best member is
   chosen on the same samples, so its own value is a little too good.

Choose the members and the weights on a validation split, never on the test set: with enough
tries, some mix of runs is better on any test set by chance. The command does not search for
weights.

## 8. A model of `transformers` or `timm`

An image classifier of another library ([using a model](../start/using-models.md), section 6) is
evaluated by its name and commit, on a single-label or multi-label protocol:

```bash
tysirai evaluate google/vit-base-patch16-224@<commit> --protocol <protocol>
```

Such a model has its own classes, in its own order. They are matched with the classes of the
protocol by name, before the first image, and the scores are put in the order of the protocol:

1. Upper and lower case, `_`, `-` and a WordNet number in front of the name do not count. A name
   with commas is a list of synonyms (`tench, Tinca tinca`), and the first one goes before the
   others. Two classes with one name (ImageNet has two `crane`) are told apart by their number,
   only when all the other classes have the same number in both; a line names them.
2. When a class of the protocol has no class of the model, the evaluation stops and shows the lines
   to fill in. Give the names that differ in a file, `--classes classes.yaml`, with the name or the
   number (from 0) of the class of the model; in Python, `classes={"hound": "dog"}`:

   ```yaml
   hound: dog          # class of the protocol: class of the model
   tabby cat: 281
   ```

3. A model with more classes than the protocol also needs this file. The scores of its other
   classes are left out, and the kept ones are not scaled to a sum of 1.
4. A model without names (many models of `timm`) needs a number for every class, or
   `--classes same-order`, which says that its classes have the order of the protocol. Nothing can
   check that, so a line repeats it. It is refused when the names of the model show another order.

`--check` does this matching too. The order is part of the id of the run. `run.json` has two more
fields in `model`: `source` (the host, the repository, the commit, the SHA-256 of the weights, the
library and its installed version; for a local folder the files only, never its path) and `classes`
(`matched`: `name`, `mapping` or `same-order`; `by_number`, the classes told apart by their number;
`left_out`, the number of classes left out; `mapping`, as given). `leak_check` is `unknown`, since
the training data of such a model is not recorded.

Limits: binary protocols, and several classes of the model for one class of the protocol, are not
supported. In a stack, the classes are matched when the stack gives the scores of the classifier
itself; otherwise a line says that they were not compared. The latency benchmark (section 4) needs
a model with as many classes as the protocol. A model in a local folder can be evaluated, and is on
no board ([leaderboards](../reference/leaderboards.md), section 1).
