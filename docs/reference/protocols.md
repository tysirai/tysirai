# Protocols

A protocol fixes every choice that changes a number: the datasets and their splits, the labels,
the preprocessing (with a prefix graph run before every model), the normalization or the
clipping, the metrics and the averages. It is a versioned file of the
core catalog, `protocols/<pack>/<name>-<version>.yaml`, named `<pack>/<name>@<version>`. A run
records the protocol it used, and any change of a choice is a new version.

```python
from tysirai.eval.protocol import load_protocol

protocol = load_protocol("str/benchmark@v1")
protocol.check_datasets()  # [] when every card, split, target and media exists
```

## 1. Fields (`protocol/2`)

A `protocol/1` file is read as `protocol/2`; it cannot use the fields added by `/2` (`prefix`,
`clip`, `target_std`, `age_groups`, numeric metrics).

| Field | Content |
|---|---|
| `name`, `version` | `<pack>/<name>` and `v1`, `v2`, ... |
| `title`, `task` | Description and task, for example `str/recognition`. |
| `inputs` | Model input to the media of the dataset that feeds it: `{images: image}`. A verification protocol feeds one input with each clip of its trials: `{audio: clip}`. A VQA protocol feeds two, the images and the questions (a `text` media of the card): `{images: image, questions: question}`; no other protocol feeds more than one. The input of the other protocols is an image, a video or an array: a `text` or `audio` media is refused before the model is loaded. |
| `target` | Layer of the dataset that holds the label: `text`, `age`. A generation protocol has none. |
| `target_std` | Layer with the standard deviation of the label (apparent age), needed by `epsilon_error`. |
| `prediction` | Output of the model that is scored: `text:labels`, `age:years`. A generation protocol has none. |
| `preprocessing` | What happens to the data before the model, in one line. |
| `prefix` | A graph run before every model (`graph`: file relative to the protocols folder of the pack; or `model`: a published model with its version, such as `tysirai/YuNet-FaceCrop@v1`), the output that feeds the model (`output`), the output that marks the samples where the prefix found its object (`found`), and, for a prefix that gives all the faces of an image, its `(B, N)` mask of face slots (`valid`, optional). `not_found`: `drop` (default here) does not score a sample where nothing was found, `image` gives the model its full image. |
| `normalization` | Text only: `lowercase` and `keep` (the characters kept, as a regular expression class), applied to predictions and labels after both are brought to the composed Unicode form (NFC). A `keep` that removes every character of all the labels of a dataset is refused, unless they are punctuation only. |
| `clip` | Numbers only: predictions are bounded to `[low, high]` before scoring. |
| `metrics`, `primary` | Metrics computed and the one used for ranking: text (`word_accuracy`, `one_minus_ned`), numeric (`mae`, `cs@k`, and `epsilon_error` of the age pack), detection (`ap`, `ap@<subset>`, `coco_ap`, `coco_ap50`, `coco_ap75`, `coco_ar100`), segmentation, verification (`eer`, `eer_roc`, `tar@far<x>`), binary (`accuracy`, `precision`, `recall`, `f1`, `specificity`, `f1_macro_by`, with `binary`), multi-label (`auroc_mean`, `auroc_<class>`, with `multilabel`), single-label (`accuracy`, `balanced_accuracy`, `f1_macro`, `auroc`, with `multiclass`) or VQA (`exact_match`, `token_recall`, each also with `_closed` and `_open`, with `vqa`) or generated sets (`frechet`, `mmd`, with `generation`), one kind per protocol. A name may also be a card of a pack with a scorer, of the family of the protocol ([Metrics](metrics.md), Section 4); at least one metric is of the core. |
| `detection` | Detection only: the outputs of the model with the scores and the validity mask of its boxes (`scores`, `valid`); `prediction` names the boxes. |
| `verification` | Verification only: the layer that names a sample in the trials files (`key`), the role of a clip to its media (`clips`, for example `{parent: parent_audio}`) and the scoring (`cosine`). See Section 10. |
| `binary` | Binary classification only: `by`, a layer whose values get their own metrics, and `values`, the names shown for them (`{zuo: left, you: right}`). See Section 11. |
| `multilabel` | Multi-label classification only: `classes`, the class names in the order of the model scores and of the target labels. See Section 12. |
| `multiclass` | Single-label classification only: `classes`, the class names in the order of the model probabilities; the target is the class number. See Section 15. |
| `vqa` | Visual question answering only: `kind`, a layer with the kind of each question, and `values`, its values mapped to `closed` or `open`; both left out (`vqa: {}`), a question is closed when its answer is yes or no. See Section 14. |
| `generation` | Generated sets only: how the samples are drawn (`samples`, `sets`, `first_seed`, `solver`, `steps`) and, optionally, the encoder whose output is compared (`features`). See Section 16. |
| `age_groups` | Edges of the age groups of the MAE by group: `[0, 13, 20]` gives 0-12, 13-19 and 20+. |
| `by_layers` | Layers of the dataset cards whose values split the MAE (`mae_by_layer`), for example `[gender, race]`. Numeric metrics with `mae` only; every dataset must have the layers. The run records the values of each sample (`layers`). |
| `groups_by` | Layers of the dataset cards whose values split the samples into groups, each with every metric of the protocol, for example `[{layer: hospital}]`. Text, numeric, binary, multi-label and single-label metrics. See Section 17. |
| `min_group` | With `groups_by`: a group with fewer samples is reported but not compared with the others. Default 100. |
| `classes` | Lower edges of the classes of `class_accuracy` and `one_off`: `[0, 3, 10]` gives the classes 0-2, 3-9 and 10+, numbered 0, 1, 2. Only with these two metrics, and without `clip` or `age_groups`. |
| `groups` | Groups of datasets, in table order; `average: false` reports a group without an average. |
| `datasets` | In table order: `name` (column), `dataset` (card with a pinned version), `split` (one split, or a list read as one set), `group`, `benchmark` (the [benchmark](benchmarks.md) whose `test` part is this split; optional), `fold` (the fold of `benchmark` whose `test` part this split is; 0 when left out), `label_map` (text labels replaced before scoring; refused with numeric metrics), and `trials` (verification only: the trials file, relative to the protocols folder of the pack, and its SHA-256). |
| `notes` | Facts a reader of the results should know, one line each. |

### 1.1 Several datasets in short (`protocol/3`)

A `protocol/3` file has the common part once, and gives for each dataset only what differs, in the
form of an entry of its `protocols.yaml`. It is read as a `protocol/2` with these datasets.

```yaml
protocol: protocol/3
name: face/race
version: v1
title: Ethnicity on two datasets
task: facial-ethnicity-classification
inputs: {images: image}
target: ethnicity
prediction: ethnicity:probs
classes: [White, Black, Asian, Indian]
metrics: [accuracy, balanced_accuracy]
datasets:
  FairFace:
    dataset: tysirai/FairFace@v1
    data: {split: val, train: train, where: {ethnicity: [White, Black, Asian, Indian]}}
    fields:
      ethnicity:
        from: race
        map: {White: White, Black: Black, Indian: Indian, East Asian: Asian, Southeast Asian: Asian}
  APPA-REAL:
    dataset: tysirai/APPA-REAL@v2
    data: {split: test, train: train}
    fields: {ethnicity: {from: race, map: {caucasian: White, afroamerican: Black, asian: Asian}}}
    lacks: {ethnicity: [Indian]}
```

1. `data.train` is the official training split. It changes no score and is not in the identity of
   the protocol.
2. `lacks` names, by label, the classes that a dataset does not have. A missing class that is not
   named is an error, and so is a named class that the dataset has. It is only for a label with one
   class per sample; with several labels per sample, a label of -1 is not scored (Section 12).
3. The datasets share the inputs, the label, the output of the model, the prefix and the metrics;
   a difference is an error. Each has one test set: folds are refused.
4. With several labels in `target`, each has a protocol of its own, `face/people-age@v1` of
   `face/people@v1`.
5. In Python: `tysirai.new_protocol` and `tysirai.open_protocol` ([guide](../guides/your-dataset.md),
   Section 3.1).

## 2. Text metrics

Both metrics are computed on the normalized prediction and label.

1. **Word accuracy:** the share of samples whose normalized prediction equals the normalized
   label.
2. **1 - NED:** per sample, `1 - d / max(len(prediction), len(label))`, with `d` the
   Levenshtein distance (insertions, deletions and substitutions cost 1); two empty strings give
   1, one empty string gives 0. The score of a dataset is the mean over its samples.

The average of a group is the unweighted mean over its datasets, as in the DTR study;
`<metric>_weighted` gives the mean weighted by the number of samples. Both are fractions in
[0, 1]. In every family, a metric whose card scores a missing answer (`missing: wrong`,
`worst` or `lowest`, [metrics](metrics.md)) weights each dataset by all its samples, and a metric that
leaves missing answers out (`excluded`) by the samples it scored.

The values are equal to those of the DTR study (`alnum` and `ned` of its `scripts/paper_data.py`)
on 48 fixed pairs, in `tests/fixtures/str/metrics.json`, made by `scripts/str_metrics_reference.py`.

## 3. `str/benchmark@v1`

The 18 test sets of the DTR study, with lowercase `[a-z0-9]` normalization:

| Group | Datasets (table order) | Average |
|---|---|---|
| Classic suite | IIIT5K, SVT, IC03, IC13, IC15, SVTP, CUTE80 | yes |
| Harder real-world sets | SVHN, COCO-Text-V2 (valid split), TextZoom | yes |
| Union14M-Benchmark | curve, multi-oriented, artistic, contextless, salient, multi-words, incomplete | yes |
| Union14M-Benchmark, repository split | incomplete-ori | no |

1. SVHN labels the digit 0 as "10"; `label_map` maps it to "0" before scoring.
2. The original labels are used for every dataset.
3. The images are given as stored, decoded as RGB; the processor node of each model converts and
   resizes them.

## 4. Numeric metrics

A sample is scored when it has a prediction. A sample where the prefix found no face
(`no_face`), or whose prediction holds no number (`failures`, for example an answer of a VLM
without a number), is counted and reported next to the metrics; it is never scored as a guess.
Predictions are clipped first when the protocol gives `clip`.

1. **MAE:** mean absolute error, in years.
2. **CS@k:** share of samples with an absolute error of at most `k` years (`cs@5`).
3. **Epsilon-error** (apparent age, ChaLearn LAP): the mean of
   `1 - exp(-(x - mu)^2 / (2 sigma^2))`, with `mu` and `sigma` the mean and the standard deviation
   of the votes. A sample with `sigma = 0` scores 0 when `x = mu` and 1 otherwise.
4. **MAE by age group:** the MAE and the number of samples of each group of `age_groups`.
   **MAE by layer** (`mae_by_layer`): for each layer of `by_layers`, the MAE and the number of
   samples of each of its values; a sample without a value is in no group.
5. **Class accuracy** (`class_accuracy`, models of age groups): the exact age of each label is put
   in its class of `classes`, and the prediction is a class number; the share of samples whose
   predicted class is the class of the label.
6. **One-off accuracy** (`one_off`): the share of samples whose predicted class is at most one
   class away from the class of the label.

The averages of a group follow Section 2; a dataset without a scored sample gives no average.

## 5. Age protocols (`age/<dataset>@v1`)

Every age protocol runs the same prefix (`prefixes/yunet-align5-v1.json`): YuNet keeps the
largest face, and `face.Align5` maps its 5 landmarks to a 224 x 224 crop with a margin of 0.4
([face nodes](../packs/face/index.md)). Predictions are clipped to [0, 120]. The metrics are MAE
(primary), CS@5 and the MAE by age group (0-12, 13-19, then decades up to 70+).

The prefix runs once per dataset: its crops and found flags are kept per sample in the local
cache folder (`<TYSIRAI_CACHE>/prefix/<key>/`, `safetensors` files), and the next models read
them from there. The key is the hash of the prefix graph, the outputs the protocol reads from
it and the media column it is fed, the dataset (card, variant, files of the splits with their
SHA-256; for a card of the format 3, its list of files, so all splits share one cache), and the
device type, so a change of any of them starts a new cache; the run record
lists the key of each dataset (`prefix_cache`). The results are the same with and without the
cache, and the folder can be deleted at any time. A prefix that gives all the faces of an image
(`face.Align5@2`) names its mask of face slots in `prefix.valid`: the cache keeps the valid
crops of each sample, and the model gets them first, padded with black to the most faces of
the batch, with and without the cache. Without `valid`, outputs padded to another batch are
not read from the cache: the prefix runs again on the batch.

| Protocol | Test sets | Target |
|---|---|---|
| `age/agedb@v1`, `@v2` | test folders of the 5 subject-exclusive splits of Paplham and Franc; v2 adds the MAE by gender | real age |
| `age/utkface@v1`, `@v2` | test folders of the 5 splits of Paplham and Franc; v2 adds the MAE by gender and race | real age |
| `age/cacd@v1` | test folder of Paplham and Franc | real age |
| `age/fg-net@v1` | all 1,002 images | real age |
| `age/imdb-clean@v1` | official test split | real age |
| `age/appa-real@v1`, `@v2` | official test split; epsilon-error too; v2 adds the MAE by gender and race | apparent age |

1. The splits come from the split files of Paplham and Franc (CVPR 2024), at a pinned commit of
   their repository (MIT). For the datasets with 10 folders, split `k` tests the folders of its
   `tst` entry in their README: [8, 9], [0, 1], [2, 3], [3, 4], [4, 5]. As written there, splits
   2 and 3 share folder 3, splits 3 and 4 share folder 4 (which the notes of the protocols do not
   say), and folders 6 and 7 are never tested. The average is the unweighted mean over the 5 test
   sets. Its interval, on the boards and in `tysirai compare`, draws the images or the people of the
   shared folders once per resample; before TysirAI 0.1.9 it drew each split on its own, and the
   interval of this mean was about 1.18 times too narrow.
2. UTKFace has no identities (`no_subject_ids`), so its folders are not subject-exclusive.
3. Their detector (RetinaFace) is not ours (YuNet), so the numbers are not equal to theirs.
4. The models are not trained here, so leave-one-person-out on FG-NET reduces to testing on every
   image once.
5. FACES has age groups only; it gets a protocol with the age group models.

## 6. Age-group protocols (`age/<dataset>-groups@v1`)

`age/agedb-groups@v1`, `age/utkface-groups@v1`, `age/cacd-groups@v1` and `age/fg-net-groups@v1`
keep the test sets and the prefix of their base protocol, for models that predict a class of age
(task `face/age/group`, output `age:group`). The exact age of each label is put in one of the 9
age classes of FairFace: 0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69 and 70+ (`classes:
[0, 3, 10, 20, 30, 40, 50, 60, 70]`). The metrics are the class accuracy (primary) and the
one-off accuracy; nothing is clipped.

## 7. Detection metrics

A detector gives, per image, `N` slots of a box `x, y, w, h` and a score, with a validity mask
(the output of the face detectors, [face nodes](../packs/face/index.md), Section 3); the run records the
valid boxes of each image. Average precision follows the evaluation of WIDER FACE
(`tysirai.eval.metrics.detection`, ported from the MIT Python port of wondervictor/
WiderFace-Evaluation):

1. The scores of all predictions of the set are normalized to `[0, 1]` with their minimum and
   maximum over the set.
2. In each image, each prediction in decreasing score order takes the face it overlaps most
   (pixels counted inclusively); with an IoU of at least 0.5 it finds that face, unless the face
   is outside the subset, in which case the prediction is ignored (neither a true nor a false
   positive). A face is found once.
3. Proposals and found faces are summed over the images at 1,000 score thresholds; AP is the
   area under the precision envelope (VOC, all points).

An image without a face is skipped, as in that evaluation. `coco_ap`, `coco_ap50`, `coco_ap75` and
`coco_ar100` count the predictions on it, and follow `pycocotools` (`tysirai.eval.metrics.coco`);
[Metric cards](metrics.md), Section 3, says when to use which.

`ap` scores every face; `ap@<subset>` scores the faces listed in the layer `<subset>` of the
card. Hand-computed cases are in `tests/unit/test_detection_metrics.py`. On the full WIDER FACE
validation set, YuNet (`face_detection_yunet_2026may.onnx`) at the setting of opencv_zoo
(original size, score threshold 0.3, NMS 0.45) gives 0.8844, 0.8657 and 0.7504 (Easy, Medium,
Hard), against 0.8844, 0.8656 and 0.7503 in the YuNet README of opencv_zoo at commit
`eb9f4f2d`, evaluated with its `tools/eval`.

## 8. `face/wider@v1`

The 3,226 images of the WIDER FACE validation set (`tysirai/WIDER-FACE@v1`), each
image at its own size; the metrics are AP on the Easy, Medium and Hard subsets of the official
evaluation (`ap@easy`, `ap@medium`, `ap@hard`; primary `ap@hard`). The boxes and the subsets
come from the ground-truth files of the evaluation tools, read by the face pack (label reader
`face.wider`). Each detector resizes the images as its card states, so the board gives the test
setting of each model.

## 9. Segmentation metrics

A segmentation model gives one binary mask per image, at the size of the image (`(B, H, W)` or
`(B, 1, H, W)`; values above 0.5 are foreground): resizing to its input size and back is part
of the model. The label is a mask file, read by the label reader of the card (`seg.isic` gives
`<image name>_segmentation.png`); pixels above 127 are foreground. A
mask that has other values above 0 only, for example 0 and 1, is refused with its values; a mask
of zeros is an empty mask. The run records, per image,
the pixel counts `[TP, FP, FN, TN]` and the HD95, not the masks
(`tysirai.eval.metrics.segmentation`):

| Metric | Definition |
|---|---|
| `dice`, `iou` | Per image, `(2 TP + s) / (2 TP + FP + FN + s)` and `(TP + s) / (TP + FP + FN + s)`, then averaged over the images. |
| `accuracy`, `precision`, `recall`, `specificity` | Per image, from the same counts, then averaged. |
| `pooled_dice`, `pooled_iou` | From the counts summed over the images. |
| `hd95` | 95th percentile Hausdorff distance in pixels (the definition of `medpy.metric.binary.hd95`, computed with scipy); 0 when both masks are empty, the image diagonal when one is; averaged. |

The smoothing term is `s = 1e-7`, as the reference code of the ISIC models, so an image whose
masks are both empty has a Dice of 1.

An empty prediction on a label that is not empty has `dice`, `iou`, `recall` and `precision` 0
(`precision` had 1 in version 1 of its card, [#930](https://github.com/tysirai/tysirai/issues/930)),
`specificity` 1, the share of background pixels as `accuracy`, and the image diagonal as `hd95`. When
both masks are empty, all of them have their best value.

Segmentation metrics take no prefix, clip or age groups,
and are not mixed with other metrics. HD95 needs the `seg` extra. Hand-computed cases are in
`tests/unit/test_segmentation.py`.

## 10. Verification metrics

A verification protocol scores trials: pairs of clips (or images) of the dataset, each with a
label, 1 when the two belong to the relation (two relatives) and 0 when not. The trials of each
dataset are a CSV file of the catalog with the header `left,right,label` (other columns are
kept for the reader), checked against the SHA-256 that the protocol gives; the protocol
identity holds that hash, so a changed file is a new version. A clip is written
`<key>/<role>`: the sample whose layer `key` has that value, and its media `clips[role]`
(`P0001/parent`). The evaluator feeds every clip of the trials to the model, alone or as a
list of clips of different lengths when the model takes one (`ragged`), never padded, and
scores each trial with the cosine similarity of the two embeddings (`prediction`). A model
with the outputs `left` and `right` (a trained head, `tysirai.packs.voice.kinship`) scores
its own trials instead: each clip gives its representation as the left and as the right clip
of a trial, and the node that gives `left` scores the trials with its method
`score(left, right)` (for example the negative entailment energy of a hyperbolic head). The run
records one row per trial: `left`, `right`, `label`, the score as `prediction`, the layer
`target` of the left sample as `group`, and the two sample ids as `samples`; a trial with a
clip whose embedding is not finite is counted in `failures` and not scored. `limit` keeps the
first trials (`tysirai.eval.metrics.verification`):

| Metric | Definition |
|---|---|
| `eer` | Over every score as a threshold, the point where the false acceptance rate (negatives at or above it) and the false rejection rate (positives below it) are closest; their mean there. Each positive counts once, the negatives are pooled. Reported with `eer_interval`, the 95% percentile bootstrap interval (2,000 resamples, positives and negatives resampled independently, NumPy `RandomState(0)`). |
| `eer_roc` | The same over the operating points of scikit-learn `roc_curve` (`drop_intermediate=True`), which can differ from `eer` in the third decimal. |
| `tar@far<x>` | The share of positives at or above the negative of rank `floor(x% * n)` from the top, counted from 0, as in the evaluation code it is ported from; `tar@far1` is TAR at FAR 1%. Without ties, `floor(x% * n) + 1` negatives are at or above the threshold, slightly more than `x%` (10 of 901 at 1%). |
| `tar@far0.1`, `tar@far0.01`, `tar@far0.001` | TAR at a FAR of 0.1%, 0.01% and 0.001% (1e-3, 1e-4 and 1e-5 in papers): the highest share of accepted positives while at most `floor(rate * n)` negatives are accepted. This rule is stricter than that of `tar@far1`, which accepts one more. |
| `min_dcf@0.01`, `min_dcf@0.05` | The lowest detection cost over all thresholds, for the prior of a target trial in the name and a cost of 1 for each error, divided by the prior. Lower is better; a model that refuses every trial has 1, and no model has more. |

**Low rates need long lists.** With fewer than 1,000, 10,000 and 100,000 negatives, a FAR of 0.1%,
0.01% and 0.001% cannot be measured: the value is `null`, and `undefined` in `metrics.json` gives the
number of negatives. Use ten times more for a stable value: in a simulation with a TAR of 0.72 at
0.01%, the standard deviation was 0.070 with 10,000 negatives and 0.027 with 100,000. When one of
these metrics or `min_dcf` is the primary metric, the run has its interval (`<metric>_interval`) in
place of that of the EER.

**Lists with many trials per speaker.** This interval takes the trials as independent. When a speaker
or a face is in many trials, as in the usual lists of all pairs or of 40 speakers with thousands of
trials, it is too narrow: in simulations, the 95% interval held the true EER in 57% to 76% of the
test sets (#934). Name the speaker of a clip as `cluster` in the dataset card, or in its `clusters.tsv`
([dataset cards](dataset-cards.md), Section 8). The interval then draws whole speakers: when `a` is
drawn `w_a` times, a trial between `a` and `b` counts `w_a * w_b` times and a trial inside `a` counts
`w_a` times. A resample without a positive or a negative trial is left out, and the log says how many
were. `metrics.json` has the unit and the number of speakers (`resample_unit`, `clusters`; `trial`
without a cluster).
A sample has one cluster, so a card whose samples hold clips of two speakers cannot name both. When
each speaker is in a few trials only, as in a kinship list, the first interval is close to right.

The definitions are those of the evaluation code they are ported from (`evaluate.py`,
`tar_at_far.py`, MIT, see NOTICE), so its numbers are reproduced to the last digit. Hand-computed cases are in
`tests/unit/test_verification_evaluation.py`.

## 11. Binary classification metrics

A protocol with a `binary` section scores a prediction of class 0 or 1 (for example
`cls:label`) against a target layer of class 0 or 1, 1 being the positive class (a blink).
`accuracy`, `precision`, `recall` and `specificity` are then binary metrics, not the
segmentation metrics of the same names. Every metric comes from the counts `tp`, `fp`, `tn`
and `fn`, which the run also records; a zero denominator gives 0, as scikit-learn with
`zero_division=0` (`tysirai.eval.metrics.classification`):

| Metric | Definition |
|---|---|
| `accuracy` | (TP + TN) / n |
| `precision`, `recall` | TP / (TP + FP), TP / (TP + FN) |
| `f1` | 2 TP / (2 TP + FP + FN). Reported with `f1_interval`, the 95% percentile bootstrap interval (2,000 resamples of the samples with replacement, drawn as a multinomial over the four counts, NumPy `default_rng(0)`). |
| `specificity` | TN / (TN + FP) |
| `f1_macro_by` | The mean F1 over the values of the `by` layer (needs `by`). |

With `by: eye`, the run also records every metric and count per value of the layer, under
`by`, with the names of `values` (two values may not share a name). A prediction or a label
other than 0 or 1 (0.9, for example) is refused, never rounded:

```yaml
target: label
prediction: cls:label
metrics: [f1, accuracy, precision, recall, specificity, f1_macro_by]
primary: f1
binary:
  by: eye
  values: {zuo: left, you: right}
```

A sample without a prediction is counted in `failures` and scored as the [metric cards](metrics.md) say (`missing`): as an error. `by` names a layer of the dataset card, and every scored sample needs a value of it. Leaderboards do not rank binary metrics yet: a binary protocol gives runs, not a ranked board. Hand-computed cases and
scikit-learn as the oracle are in `tests/unit/test_binary_metrics.py`.

## 12. Multi-label metrics

A protocol with a `multilabel` section scores one score per class (for example
`multilabel:probs`, `(B, K)`) against a target layer that holds one label per class, in the
order of `classes`: 1 positive, 0 negative, -1 uncertain or `null` missing. Only the labels 0
and 1 are scored (`tysirai.eval.metrics.multilabel`, scikit-learn `roc_auc_score`):

| Metric | Definition |
|---|---|
| `auroc_<class>` | The area under the ROC curve of the scores of one class, over the samples whose label of that class is 0 or 1. The name is the class in lower case, with `_` for other characters: `Pleural_Thickening` gives `auroc_pleural_thickening`. A class with one label value only has no AUROC. |
| `auroc_mean` | The mean of the defined per-class AUROCs. Reported with `auroc_mean_interval`, the 95% percentile bootstrap interval (2,000 resamples of the samples with replacement, NumPy `default_rng(0)`). |

```yaml
target: findings
prediction: multilabel:probs
metrics: [auroc_mean, auroc_atelectasis, auroc_cardiomegaly]
primary: auroc_mean
multilabel:
  classes: [Atelectasis, Cardiomegaly, Effusion]
```

A score is a probability or a logit: the AUROC depends only on the order of the scores. A sample whose scores are not all finite is counted in `failures`; the AUROC gives it the worst scores for its labels, and the calibration metrics leave it out (`missing` of the [metric cards](metrics.md)). A multi-label protocol takes no prefix. Leaderboards do not rank multi-label metrics yet. Tests: `tests/unit/test_multilabel_protocol.py`.

## 13. `voice/kinship-matched@v1` and `voice/kinship-legacy@v1`

Parent-child trials of the test split of KinshipVoice (`tysirai/KinshipVoice@v1`,
Bekhouche et al.), clips named `<pair_id>/parent` and `<pair_id>/child`.

1. `voice/kinship-matched@v1` (the primary protocol of the paper): 315 positives, each genuine
   pair once, and 901 negatives, up to 3 per positive, from other families of the split with
   the same relation type and child gender whose child shares the parent's ISO country and at
   least one ISO language. Positives whose own parent and child do not match, or that have no
   eligible negative, are left out. Primary metric `eer`.
2. `voice/kinship-legacy@v1`: one negative per positive, matched on relation type and child
   gender only (417 and 417), as earlier work on kinship from voice; a metadata-only baseline
   reaches an EER of 0.122 on these trials in the paper, so a comparison of models uses the
   matched protocol. Primary metric `eer_roc`.

The trials are those of seed 0 of the paper's code (`protocol/negatives.csv.gz`), exported from
its `PairSet.parent_child_pairs` and checked against its EERs. The speaker models of the voice
pack give the paper's zero-shot numbers ([Voice models](../packs/voice/index.md), Section 3).

## 14. Visual question answering metrics

A protocol with a `vqa` section feeds each model two inputs, the images and the questions,
and scores one answer per question (a list of strings, for example `text:answers`) against a
target layer with the answer of the dataset (`tysirai.eval.metrics.vqa`). A sample is one
question; an image may be asked several. Answers and labels are first put in the composed
Unicode form (NFC) and in lower case, with
spaces collapsed and punctuation at both ends removed (`normalize_answer`).

| Metric | Definition |
|---|---|
| `exact_match` | The share of questions whose normalized answer equals the normalized label. |
| `token_recall` | The mean over questions of the share of the label words found in the answer: partial credit for open questions, whose answers are often longer than the label. |
| `<metric>_closed`, `<metric>_open` | The same over the closed or the open questions only; `None` when there are none. |

```yaml
inputs: {images: image, questions: question}
target: answer
prediction: text:answers
metrics: [exact_match, exact_match_closed, exact_match_open, token_recall]
primary: exact_match
vqa: {}  # closed: the answer is yes or no
```

With `vqa: {kind: answer_type, values: {CLOSED: closed, OPEN: open}}`, the kind comes from the
card. Every question is scored: an empty answer is wrong. A VQA protocol takes no prefix, and
its runs have no complexity report yet (the model has two inputs). A board can rank by a VQA
metric ([leaderboards](leaderboards.md), Section 4), as the medical VQA boards rank by exact match. Tests: `tests/unit/test_vqa.py`.

The protocol `medvqa/vqa-rad@v1` scores the 451 questions of the official test split of
VQA-RAD (`tysirai/VQA-RAD@v1`). Its mirror has no answer type, so a question is closed
when its answer is yes or no (251 of the 451); the original answer type differs.

The protocol `medvqa/slake@v1` scores the 1,061 English questions of the official test split
of SLAKE (`tysirai/SLAKE@v1`, a `records` copy read by `medvqa.slake`), with the answer
type of the release (`vqa: {kind: answer_type, values: {CLOSED: closed, OPEN: open}}`): 416
closed and 645 open questions.

## 15. Single-label metrics

A protocol with a `multiclass` section scores one probability per class (for example
`cls:probs`, `(B, K)`, K >= 2) against a target layer that holds the class number, 0 to K-1,
in the order of `classes`. The predicted class is the one of the highest probability, the
first on ties (`tysirai.eval.metrics.multiclass`):

| Metric | Definition |
|---|---|
| `accuracy` | The share of samples whose predicted class is the label. |
| `balanced_accuracy` | The mean recall over the classes that are a label (scikit-learn `balanced_accuracy_score`). |
| `f1_macro` | The mean F1 over the classes that are a label or a prediction (scikit-learn `f1_score(average="macro")`). |
| `auroc` | The mean one-vs-rest AUROC of the probabilities of each class, over the classes with both label values (scikit-learn `roc_auc_score(multi_class="ovr")`); with two classes, the AUROC of the probability of class 1. |
| `quadratic_kappa` | Cohen's kappa of the predicted classes with quadratic weights over the classes in their order, for ordered classes such as a disease grade (scikit-learn `cohen_kappa_score`); undefined when the labels and the predictions hold one class only. |
| `ece`, `brier` | How far the probabilities are from the share of right answers ([metrics](metrics.md)). |
| `accuracy@cov<c>`, `coverage@err<e>`, `aurc`, `augrc` | How good the model is when it may leave out the samples it is unsure about: the accuracy on the `c`% it is most sure of, the share it can answer with at most `e`% errors, and the area under the curve ([metrics](metrics.md)). |

Only the metrics of the protocol are computed; `auroc` and `quadratic_kappa` need scikit-learn (the `report` extra).
The primary metric is reported with `<primary>_interval`, the 95% percentile bootstrap
interval (2,000 resamples of the samples with replacement, NumPy `default_rng(0)`). When the card of
the dataset names a cluster (several images of one patient), the interval of a run draws whole
clusters, as the boards do ([leaderboards](leaderboards.md), Section 4, item 12); a dataset with one
cluster gets no interval. The same holds for `auroc_mean_interval` and `f1_interval`. For `accuracy`
the interval is the exact binomial one of the boards ([leaderboards](leaderboards.md), Section 4,
item 18), without draws. An interval without width (every resample gives the same value) is not written. Beside the
interval, `metrics.json` has `resample_unit`, what a resample draws (`patient`, `slide`, or `sample`
for a card without a cluster), and `clusters`, their number (not written for `sample`). Before
TysirAI 0.1.9 a run drew single samples and wrote neither field; score such a run again
(`tysirai runs score`) for the new interval.

```yaml
target: tissue
prediction: cls:probs
metrics: [accuracy, balanced_accuracy, f1_macro]
primary: balanced_accuracy
multiclass:
  classes: [ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM]
```

The scores must be probabilities: each in [0, 1], summing to 1 per sample (within 0.001). Logits are refused, never turned into probabilities, since the one-vs-rest AUROC of logits is not the AUROC of their softmax; a model that gives logits ends with a softmax node. A sample whose scores are not all finite is counted in `failures` and scored as the [metric cards](metrics.md) say (`missing`): a wrong class, or the worst answer for `quadratic_kappa` and `auroc`. With the `multiclass` section, `accuracy` is a single-label metric, not the segmentation metric of the same name. A label of the dataset can be a class number or a name of `classes`; a sample whose label is neither stops the evaluation. After a prefix with `not_found: drop`, a sample where nothing was found is left out and counted in `no_face`. A leaderboard ranks by `accuracy`, `balanced_accuracy`, `auroc` or `quadratic_kappa` ([leaderboards](leaderboards.md), section 4, item 11). Tests: `tests/unit/test_multiclass_protocol.py`.

## 16. Metrics of generated sets

A generative model has no prediction per sample. A protocol with a `generation` section draws sets of samples from it ([Training](../guides/training.md), Section 1.9) and compares each set with the split of each dataset, the reference:

```yaml
inputs: {images: image}        # the input that the model was trained on, and its media
metrics: [frechet, mmd]
primary: frechet
generation:
  samples: 10000               # per set
  sets: 3
  first_seed: 0
  solver: euler
  steps: 50
  precision: "no"              # optional: fp16 or bf16; the quotes are needed
  features: {model: lab/encoder@v1, output: "enc:features"}   # optional
datasets:
  - {name: Depth, dataset: lab/Depth@v1, split: test, group: all}
```

1. **Number of samples.** `samples` has no default. The Fréchet distance falls as the sets grow, so values made with other counts do not compare. One board has one protocol, so other counts never share it.
2. **Spread.** Set `s` uses the seeds `first_seed + s * samples` and following. The scores are the mean over the sets, with the standard deviation (`frechet_std`). A bootstrap is not used: it repeats samples, which raises the Fréchet distance.
3. **Features.** With `features`, both sides go through an encoder at a fixed version, and the run records the hashes of its graph and weights. The features of the reference are cached. Without it, the values of the samples are compared, at most 8,192 per sample for `frechet`. The run warns when a set has no more samples than features, since the covariance is then singular.
4. **Records.** The predictions file has one row per set: its first seed, its size, its values, and the ids of the reference samples. The samples themselves are deleted after the run.
5. **Samples made before.** `tysirai evaluate MODEL --protocol P --samples FOLDER` keeps the samples in `FOLDER`. A folder of `tysirai sample` is scored as it is when its `sample.json` has the settings of the protocol (`--n` is `samples * sets`), and refused otherwise; missing parts are drawn. So several GPUs draw with `tysirai sample --shard`, then one call scores.
6. **Training data.** The leak check compares the training data of the model with the reference: a model trained on the reference split is refused.

7. **Precision.** `precision` is that of the network while it draws (`no` by default). A protocol without the field keeps the hash that it had.

The metrics are computed by torchmetrics (extra `generate`), on the given features. They are the FID and the KID only with the features of the Inception network of those papers.

## 17. Results per group of samples

One score for a whole dataset can hide a group on which the model fails, or a model that reads the
hospital in the image and not the disease. `groups_by` gives the scores of each group:

```yaml
groups_by:
  - {layer: hospital}
  - {layer: sex, values: {F: women, M: men}}
  - {layer: age, edges: [18, 40, 65]}
  - {layer: [hospital, sex]}
min_group: 100
```

`values` names the groups, and two values with one name are one group. `edges` splits a layer of
numbers: `[18, 40, 65]` gives `<18`, `18 to <40`, `40 to <65` and `>=65`. A list of layers gives a
group for each combination of their values, for example `north, F`. A value that has a comma or a
quote itself is in quotes: `"Paris, North", F`. A sample without a value is in the group `unknown`,
so every sample is counted; a value `unknown` in the data means the same and joins them.

`metrics.json` holds, for each dataset and each entry of `groups_by`:

| Field | Content |
|---|---|
| `groups` | Per group, the scores of a run on its samples alone, with the interval when the metrics have one. Also `samples` (all of them, answered or not), `small`, and `labels`: the samples of each class, or for multi-label metrics the positive samples of each class. `small` and `labels` do not count the samples that the prefix dropped (`not_found: drop`), since these are not scored. |
| `metric` | The primary metric, which the next three fields compare. |
| `worst` | The worst group and its value. |
| `gap` | The distance between the best and the worst group. |
| `mean` | The unweighted mean over the groups. |
| `left_out` | The groups that are not compared: those with fewer than `min_group` samples that count (see `small`), and those without a value of the primary metric. |

A metric that a group cannot have is `null`, never 0: a group with one class has no AUROC. When the
labels of a group cannot be scored at all, `problem` says why.

Read `mean` next to the score of the dataset. When the disease is common in one hospital and rare in
another, a model that only recognises the hospital gets a high AUROC on all the images, and a low
one inside each hospital. The gap also grows by chance with the number of groups and with small
groups, so read the intervals before you call a group worse.

An entry of a `protocols.yaml` ([dataset cards](dataset-cards.md), Section 16) and a `protocol/3`
file (Section 1.1) take the same two fields. There, a layer can also be a field that the file makes
from others, such as `age_group`; a field that a model makes is refused. In a `protocol/3` file the
two fields are at the top, for all its datasets.

Every dataset must have the layers. They are checked before the model runs. The predictions of the
run keep the values of each sample (`layers`), which can be personal data (sex, age, race): they
stay in the run store. A board publishes the scores per group, not the values of the samples.
Use a layer with sensitive personal data (the ethnicity, or the sex or age of patients) in
`groups_by` only when the dataset card marks it with `sensitive: true`. The code cannot know that an
unmarked layer is sensitive, so it does not check this.

`by_layers` (Section 4) and `binary.by` (Section 11) are unchanged.
