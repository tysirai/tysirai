# Metrics

A metric card says what a metric computes, apart from the code that computes it. The cards are
files of the package, one per metric: `src/tysirai/eval/metrics/cards/<name>.yaml`, and
`src/tysirai/packs/<pack>/metrics/<name>.yaml` for a metric that needs the data of one
benchmark.

```python
from tysirai.eval.metrics.card import card_for, metric_cards

card_for("number", "cs@5").title  # 'Cumulative score'
card_for("segmentation", "accuracy").name  # 'pixel_accuracy'
card_for("number", "mae").formula  # the equation in LaTeX, its symbols in `.symbols`
len(metric_cards())  # 40
```

The cards describe the metrics as they are computed. Version 2 of the cards whose `missing` is
`wrong` or `lowest` (decision 64, [#474](https://github.com/tysirai/tysirai/issues/474)) changes
the value of a run with samples without a prediction; version 1 left those samples out. Such a
card lists 1 in `same_when_answered`, so a run scored with version 1 that answered every sample
still counts as version 2. Version 3 of `quadratic_kappa`, `auroc`, `auroc_mean` and `auroc_class`
scores a missing answer as the worst answer for its sample
([#839](https://github.com/tysirai/tysirai/issues/839)): in version 2 a model could score higher by
not answering. It equals versions 1 and 2 when every sample is answered.
Version 2 of `pixel_precision` gives 0 to an image with an empty prediction and a label that is not
empty ([#930](https://github.com/tysirai/tysirai/issues/930)); version 1 gave 1. A run scored with
version 1 keeps its value.

They are read by:

1. the protocol, for the metric names of each kind of protocol;
2. the boards, for the direction of the ranking and for the per-sample value of the statistics;
3. the export of a row to a model card, which prints a share in percent;
4. the evaluator, which writes the card and version of each metric of the protocol in the run
   record (`metric_cards`, for example `"cs@5": "cs@1"`). The field is outside the identity of the
   run, so the run ids do not change; a run made before it has no such field.

A pack, or a package outside TysirAI, adds its cards through the entry-point group
`tysirai.metrics`, whose value is the package that holds the YAML files:

```toml
[project.entry-points."tysirai.metrics"]
age = "tysirai.packs.age.metrics"
```

A card does not compute anything. A metric of the core is scored by the code of its kind of
protocol. A metric of a pack is scored by the function that its card names in `scorer`
(Section 4).

## 1. A card describes the computation only

1. A card is independent of the domain. `mae` is one card for ages, depths or counts.
2. The unit of a metric in the unit of the target (`unit: target`) comes from the dataset card:
   years for an age.
3. Clipping, grouping and normalization come from the protocol, not from the card. `mae` by
   age group and `exact_match_closed` are the metrics of their cards over a part of the samples.
4. Two computations that differ have two cards, even under one name in the protocols:
   `accuracy` of a segmentation protocol is the card `pixel_accuracy` (pixels of each image,
   then the mean over the images), and `ap` is the card `ap_wider_face`, which is not the
   average precision of COCO (`coco_ap`, Section 3).
5. A metric that needs the data of one benchmark has its card in its pack: `epsilon_error`
   needs the votes of the annotators of ChaLearn LAP 2015 and is in the age pack.
6. A metric in a fixed physical unit names it: `unit: mm` for a distance in a scan, `dB` for a
   PSNR. Its values are shown as they are, with the symbol in the head of the column
   (`PSNR (dB)`), and never in percent. The units are a closed list (`mm`, `m`, `degrees`,
   `ms`, `dB`): a card with another one is refused. On the page of a board, the settings of the
   Space hold the title and `percent: false`.

## 2. Fields (`metric/1`)

| Field | Content |
|---|---|
| `name`, `version` | Name of the card, unique, and the version of the computation. |
| `title`, `definition` | Full name, and the computation in one or two sentences. |
| `formula`, `symbols` | Optional, and always together: the equation in LaTeX without `$`, and the meaning of each of its symbols, written as in the formula. `definition` holds what the equation leaves out: missing answers, zero denominators, bin edges. |
| `families` | The kinds of protocol that can ask for the metric: `text`, `number`, `binary`, `multiclass`, `multilabel`, `detection`, `verification`, `segmentation`, `vqa`. |
| `protocol_name` | The name in a protocol, when it is not `name`. |
| `pattern` | Regular expression of the names in a protocol, for a metric with a parameter: `cs@5`, `tar@far1`, `auroc_<class>`, `ap@<subset>`. |
| `direction` | `higher` or `lower` is better. |
| `unit`, `range` | `share` (0 to 1), `target`, `pixels`, `score`, or a physical unit: `mm`, `m`, `degrees`, `ms`, `dB`; the lowest and the highest value, `null` when there is none. |
| `paper_scale` | Factor from the value here to the value papers print: 100 for a share printed in percent. Empty when papers do not agree or it was not checked. |
| `per_sample` | The per-sample value that a board resamples, when the metric is their mean. |
| `aggregate` | `mean` of per-sample values, `pooled` counts over the samples, or a `curve` over them. |
| `missing` | What a sample without a usable prediction scores: `wrong` (an error of the metric: the other class of a binary label, a probability of 1 on the class after the label, an error above every bound of `cs@k`), `worst` (the worst answer for that sample: the class farthest from the label for `quadratic_kappa`; for AUROC, a score below all others on a class where the sample is positive and above all others where it is negative; for `aurc`, `augrc`, `accuracy@cov` and `coverage@err`, a wrong answer with the lowest confidence), `lowest` (for the verification metrics: 1 below the lowest score of the dataset), `excluded` (left out, and counted next to the metrics: MAE and the epsilon-error) or `scored` (the family has no missing prediction: an empty text, answer, mask or list of boxes is scored as it is). A run reports the samples with a prediction (`n`) and the others (`failures`, `no_face`) either way. |
| `scorer` | For a card of a pack: the function that scores it, `package.module:function` (Section 4). |
| `same_when_answered` | Earlier versions whose value equals this one when every sample of a dataset has a usable answer, because they differ only in `missing`. A run scored with such a version, or made before runs listed their cards, counts as this version on a protocol where it answered every sample; a board refuses it otherwise. |
| `built_on`, `reference` | The package that computes it, and the function or code it follows. |
| `aliases` | Other names in papers. |

## 3. The cards

| Card | Name in a protocol | Families | Direction | Unit | Per sample | Missing | Built on |
|---|---|---|---|---|---|---|---|
| `one_minus_ned` | `one_minus_ned` | text | higher | share | yes | scored | rapidfuzz |
| `word_accuracy` | `word_accuracy` | text | higher | share | yes | scored | the standard library |
| `class_accuracy` | `class_accuracy` | number | higher | share | no | wrong | numpy |
| `cs` | `cs@([1-9][0-9]?)` | number | higher | share | no | wrong | numpy |
| `epsilon_error` | `epsilon_error` | number | lower | score | no | excluded | the standard library |
| `mae` | `mae` | number | lower | target | yes | excluded | numpy |
| `one_off` | `one_off` | number | higher | share | no | wrong | numpy |
| `accuracy` | `accuracy` | binary, multiclass | higher | share | no | wrong | numpy |
| `accuracy_at_coverage` | `accuracy@cov<c>`, `c` from 1 to 100 | multiclass | higher | share | no | worst | numpy |
| `augrc` | `augrc` | multiclass | lower | share | no | worst | numpy |
| `aurc` | `aurc` | multiclass | lower | share | no | worst | numpy |
| `f1` | `f1` | binary | higher | share | no | wrong | numpy |
| `f1_macro_by` | `f1_macro_by` | binary | higher | share | no | wrong | numpy |
| `precision` | `precision` | binary | higher | share | no | wrong | numpy |
| `recall` | `recall` | binary | higher | share | no | wrong | numpy |
| `specificity` | `specificity` | binary | higher | share | no | wrong | numpy |
| `auroc` | `auroc` | multiclass | higher | share | no | worst | scikit-learn |
| `balanced_accuracy` | `balanced_accuracy` | multiclass | higher | share | no | wrong | numpy |
| `brier` | `brier` | multiclass | lower | score | no | wrong | numpy |
| `coverage_at_error` | `coverage@err<e>`, `e` from 1 to 99 | multiclass | higher | share | no | worst | numpy |
| `ece` | `ece` | multiclass | lower | share | no | wrong | numpy |
| `f1_macro` | `f1_macro` | multiclass | higher | share | no | wrong | numpy |
| `quadratic_kappa` | `quadratic_kappa` | multiclass | higher | score | no | worst | scikit-learn |
| `auroc_class` | `auroc_(?!mean$)[a-z0-9_]+` | multilabel | higher | share | no | worst | scikit-learn |
| `auroc_mean` | `auroc_mean` | multilabel | higher | share | no | worst | scikit-learn |
| `brier_class` | `brier_(?!mean$)[a-z0-9_]+` | multilabel | lower | score | no | excluded | numpy |
| `brier_mean` | `brier_mean` | multilabel | lower | score | no | excluded | numpy |
| `ece_class` | `ece_(?!mean$)[a-z0-9_]+` | multilabel | lower | share | no | excluded | numpy |
| `ece_mean` | `ece_mean` | multilabel | lower | share | no | excluded | numpy |
| `ap_wider_face` | `ap(@[a-z][a-z0-9_]*)?` | detection | higher | share | no | scored | numpy |
| `coco_ap` | `coco_ap` | detection | higher | share | no | scored | numpy |
| `coco_ap50` | `coco_ap50` | detection | higher | share | no | scored | numpy |
| `coco_ap75` | `coco_ap75` | detection | higher | share | no | scored | numpy |
| `coco_ar100` | `coco_ar100` | detection | higher | share | no | scored | numpy |
| `eer` | `eer` | verification | lower | share | no | lowest | numpy |
| `eer_roc` | `eer_roc` | verification | lower | share | no | lowest | numpy |
| `min_dcf` | `min_dcf@0\.0[15]` | verification | lower | score | no | lowest | numpy |
| `tar_at_far` | `tar@far([1-9][0-9]?)` | verification | higher | share | no | lowest | numpy |
| `tar_at_low_far` | `tar@far0\.(1\|01\|001)` | verification | higher | share | no | lowest | numpy |
| `dice` | `dice` | segmentation | higher | share | no | scored | numpy |
| `hd95` | `hd95` | segmentation | lower | pixels | no | scored | scipy |
| `iou` | `iou` | segmentation | higher | share | no | scored | numpy |
| `pixel_accuracy` | `accuracy` | segmentation | higher | share | no | scored | numpy |
| `pixel_precision` | `precision` | segmentation | higher | share | no | scored | numpy |
| `pixel_recall` | `recall` | segmentation | higher | share | no | scored | numpy |
| `pixel_specificity` | `specificity` | segmentation | higher | share | no | scored | numpy |
| `pooled_dice` | `pooled_dice` | segmentation | higher | share | no | scored | numpy |
| `pooled_iou` | `pooled_iou` | segmentation | higher | share | no | scored | numpy |
| `exact_match` | `exact_match(_closed|_open)?` | vqa | higher | share | yes | scored | the standard library |
| `token_recall` | `token_recall(_closed|_open)?` | vqa | higher | share | yes | scored | the standard library |
| `frechet` | `frechet` | generation | lower | score | no | scored | torchmetrics |
| `mmd` | `mmd` | generation | lower | score | no | scored | torchmetrics |

**Detection** (#964). `ap` and `ap@<subset>` follow the evaluation of WIDER FACE, and their values
compare with the numbers printed for that benchmark. That evaluation has two limits:

1. An image without a face is skipped. A detector that finds faces in empty images loses nothing.
   The run records `images_without_face` and `predictions_without_face`, and `tysirai evaluate`
   prints them when there are such predictions: `673 predictions on 400 images without a face are
   not in ap`.
2. The 1,000 thresholds are steps of the score between its lowest and highest value over the set.
   Two models with the same order of predictions get different values when their scores are spread
   differently, for example when most of them are close to 0 or 1.

`coco_ap`, `coco_ap50`, `coco_ap75` and `coco_ar100` follow `pycocotools` and have neither limit
(`coco_ar100` is a recall, so no false alarm lowers it). Use them for your own images, for a set
with images without a face, and to compare detectors whose scores are made differently. Use `ap`
to compare with results published on WIDER FACE. They score boxes of one class and every face:
there is no `coco_ap@<subset>`. Values are shares, and papers print them in percent.
`tysirai runs score RUN coco_ap coco_ap50` gives them for a run that is already stored.

**Calibration** (#696). `ece` and `brier` measure whether a probability of 0.8 is right 80% of
the time; they are secondary metrics, and no board ranks by them.

1. `ece`: the samples go in 15 bins of equal width by their highest probability, a value `c` in
   bin `ceil(15 c) - 1` (bins `(lo, hi]`, as Guo et al., 2017; the first bin takes 0). The ECE
   is the mean over the bins, weighted by their share of the samples, of
   `|accuracy - mean confidence|`. Off the bin edges it equals torchmetrics
   `MulticlassCalibrationError(norm="l1", n_bins=15)`, which puts a value on an edge in the
   upper bin.
2. `brier`: the mean over the samples of `sum_k (p_k - y_k)^2`, `y` the one-hot label, from 0 to
   2 (scikit-learn `brier_score_loss` with several classes).
3. Multi-label protocols score each class against its positive label: `ece_<class>` and
   `brier_<class>` over the samples whose label of that class is 0 or 1, and `ece_mean` and
   `brier_mean`, their means over the classes. A sample without a prediction is left out.
4. Only probabilities are scored: a single-label score outside [0, 1] or a row whose sum is away
   from 1, and a multi-label score outside [0, 1], are refused. A model that rescales its
   probabilities is scored on the probabilities it gives: the TorchXRayVision classifiers map
   each threshold to 0.5, which keeps their AUROC and changes their calibration.
5. `tysirai runs score RUN ece brier` scores a stored run again from its predictions, with
   metrics that its protocol does not list; the model does not run again.

**Leaving out the unsure samples** (#965). A model does not have to answer every time: a person can
look at the images that it is not sure about. These single-label metrics answer the samples from
the highest confidence (the highest probability) to the lowest:

1. `accuracy@cov80`: how good is the model on the 80% of the samples it is most sure of?
   `accuracy@cov100` is the accuracy.
2. `coverage@err5`: how many samples can it answer with at most 5% errors among them?
3. `aurc` and `augrc`: one number for the whole curve, lower is better. `aurc` is the mean error
   over all shares, and gives much weight to the few surest samples. `augrc` counts every error
   once, and is preferred by Traub et al. (2024), who print it times 1000.

Samples with the same confidence are taken together with their mean error, so the order of the
files does not count. A sample without a prediction comes last and is wrong, and `coverage@err5`
never counts it as answered. Only the order of the confidences matters: a model can have a bad
`ece` and a good `aurc`. `metrics.json` also has `error_at_coverage`, the error on the 5%, 10%, ...
100% of the samples with the highest confidence, when the protocol lists one of these metrics. The
build of a single-label board computes it for every run, and the page of the board draws it
([Leaderboards](leaderboards.md)).

`coverage@err5` finds its limit **on the test set**. It describes the model, and it is not a promise
for new images: choose the limit for real use on validation data. A stored run is scored again with
`tysirai runs score RUN aurc accuracy@cov80 coverage@err5`.

The modifiers `_closed` and `_open` of the VQA metrics, the subsets of `ap@<subset>` and the
groups of `mae` are parts of the samples chosen by the protocol ([Protocols](protocols.md)).

## 4. Adding a metric

A pack, or a package outside TysirAI, adds a metric to a family that exists without changing
the core:

1. Write the card, `<name>.yaml`, in the folder that the package registers in the entry-point
   group `tysirai.metrics`. The card has `aggregate: mean`, `missing: excluded` or `wrong`, and
   `scorer: package.module:function`.
2. Write the scorer. It takes the protocol and the records of one dataset (the dictionaries of
   the predictions file: `prediction`, `label`, and the other fields of the family) and returns
   one value per record, or `None` for a record without a usable prediction:

   ```python
   def squared(protocol, records):
       return [
           None if r["prediction"] is None else (r["prediction"] - r["label"]) ** 2 for r in records
       ]
   ```

3. Name the metric in a protocol of one of the families of the card, next to at least one
   metric of the core: `metrics: [mae, squared_error]`.

The metric is the mean of the values. A record with `None`, or a value that is not finite, is
left out with `missing: excluded` and scores the worst bound of `range` with `missing: wrong`.
The value joins the other metrics of the run under its name.

The scorer is imported only from the package that registered the card: a card of the group
`tysirai.metrics` whose `scorer` names a module outside that package is refused when it is
scored, and a protocol cannot name a function. A protocol that names a metric of no family and
no card, or a card of another family, is refused.

The boards resample the values of the scorer when the card sets `per_sample`, as for the
metrics of the core. A card without `per_sample` gets no interval on a board. With
`missing: wrong`, a record without an answer scores the worst bound and is not counted as
answered in the coverage of the board. A pack metric is not named after a field of the scores
of its family (`n`, `total`, `failures`), nor ends in `_weighted`, and as primary metric it has
no bootstrap interval of the family. The
`epsilon_error` of the age pack ([`tysirai.packs.age.metrics`](https://github.com/tysirai/tysirai/blob/main/src/tysirai/packs/age/metrics/__init__.py))
is such a metric, and its values are the values of the core function it replaced.

## 5. The formulas

The equation and the symbols of each card, written from the cards by
`scripts/metric_formulas.py`. $\mathbf{1}[\cdot]$ is 1 when the condition holds, else 0. The
`definition` of the card holds the edge cases that an equation leaves out.

<!-- formulas -->

### `accuracy`

Accuracy.

```math
\mathrm{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[\hat{y}_i = y_i]
```

- $N$: number of samples
- $\hat{y}_i$: predicted class of sample i
- $y_i$: label of sample i

### `accuracy_at_coverage`

Accuracy at a coverage.

```math
\mathrm{accuracy}@\mathrm{cov}_c = 1 - \frac{E_n}{n}, \quad n = \left\lceil \frac{c\,N}{100} \right\rceil
```

- $N$: number of samples
- $c$: share of the samples that are answered, in percent
- $n$: number of samples that are answered
- $E_n$: errors among the n samples with the highest probability of the predicted class; samples with one probability each count for the mean error of them all

### `ap_wider_face`

Average precision, as the evaluation of WIDER FACE.

```math
\mathrm{AP} = \sum_{t=1}^{1000} (r_t - r_{t-1}) \max_{u \ge t} p_u, \quad p_t = \frac{F_t}{D_t}, \quad r_t = \frac{F_t}{G}, \quad r_0 = 0
```

- $t$: index of the score threshold 1 - t / 1000
- $p_t$: precision at threshold t
- $r_t$: recall at threshold t
- $F_t$: faces of the subset found by the predictions at or above threshold t, summed over the images
- $D_t$: predictions at or above threshold t, without those matched to a face outside the subset
- $G$: number of faces of the subset

### `augrc`

Area under the generalized risk-coverage curve.

```math
\mathrm{AUGRC} = \frac{1}{N^2} \sum_{n=1}^{N} \frac{E_{n-1} + E_n}{2}
```

- $N$: number of samples
- $E_{n-1}$: the same as E_n for one sample less; 0 for none
- $E_n$: errors among the n samples with the highest probability of the predicted class; samples with one probability each count for the mean error of them all

### `aurc`

Area under the risk-coverage curve.

```math
\mathrm{AURC} = \frac{1}{N} \sum_{n=1}^{N} \frac{E_n}{n}
```

- $N$: number of samples
- $E_n$: errors among the n samples with the highest probability of the predicted class; samples with one probability each count for the mean error of them all

### `auroc`

Area under the ROC curve, one label per sample.

```math
\mathrm{AUROC} = \frac{1}{|C|} \sum_{c \in C} \frac{1}{P_c Q_c} \sum_{i:\, y_i = c} \; \sum_{j:\, y_j \ne c} \left(\mathbf{1}[p_{ic} > p_{jc}] + \tfrac{1}{2}\,\mathbf{1}[p_{ic} = p_{jc}]\right)
```

- $C$: classes with both label values; class 1 only when there are two classes
- $P_c$: number of samples of class c
- $Q_c$: number of samples of the other classes
- $p_{ic}$: score of class c for sample i
- $y_i$: label of sample i

### `auroc_class`

Area under the ROC curve of one class.

```math
\mathrm{AUROC} = \frac{1}{P Q} \sum_{i:\, y_i = 1} \; \sum_{j:\, y_j = 0} \left(\mathbf{1}[p_i > p_j] + \tfrac{1}{2}\,\mathbf{1}[p_i = p_j]\right)
```

- $P$: number of samples whose label of the class is 1
- $Q$: number of samples whose label of the class is 0
- $p_i$: score of the class for sample i
- $y_i$: label of the class for sample i

### `auroc_mean`

Mean area under the ROC curve over the classes.

```math
\mathrm{AUROC}_{\mathrm{mean}} = \frac{1}{|C|} \sum_{c \in C} \mathrm{AUROC}_c
```

- $C$: classes whose AUROC is defined
- $\mathrm{AUROC}_c$: AUROC of class c (card auroc_class)

### `balanced_accuracy`

Balanced accuracy.

```math
\mathrm{BA} = \frac{1}{|C|} \sum_{c \in C} \frac{TP_c}{TP_c + FN_c}
```

- $C$: classes that are a label
- $TP_c$: samples of class c predicted as c
- $FN_c$: samples of class c predicted as another class

### `brier`

Brier score.

```math
\mathrm{BS} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} (p_{ik} - y_{ik})^2
```

- $N$: number of samples
- $K$: number of classes
- $p_{ik}$: probability of class k for sample i
- $y_{ik}$: 1 when class k is the label of sample i, else 0

### `brier_class`

Brier score of one class.

```math
\mathrm{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2
```

- $N$: number of samples whose label of the class is 0 or 1
- $p_i$: probability of the class for sample i
- $y_i$: label of the class for sample i

### `brier_mean`

Mean Brier score over the classes.

```math
\mathrm{BS}_{\mathrm{mean}} = \frac{1}{|C|} \sum_{c \in C} \mathrm{BS}_c
```

- $C$: classes whose Brier score is defined
- $\mathrm{BS}_c$: Brier score of class c (card brier_class)

### `class_accuracy`

Accuracy over classes of a number.

```math
\mathrm{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[\hat{c}_i = c_i]
```

- $N$: number of samples
- $\hat{c}_i$: predicted class index of sample i, rounded to the nearest integer
- $c_i$: index of the class that holds the target of sample i; a target below the first edge is never right

### `coco_ap`

Average precision of COCO, mean over IoU 0.50 to 0.95.

```math
\mathrm{AP} = \frac{1}{10} \sum_{t} \frac{1}{101} \sum_{r} \max_{k:\, F_{tk} / G \ge r} \frac{F_{tk}}{k}
```

- $t$: IoU threshold: 0.50, 0.55, ..., 0.95
- $r$: recall level: 0, 0.01, ..., 1; a level that is not reached counts 0
- $k$: number of predictions, from the highest score of the set
- $F_{tk}$: boxes found by the first k predictions at threshold t
- $G$: number of boxes

### `coco_ap50`

Average precision of COCO at IoU 0.50.

```math
\mathrm{AP} = \frac{1}{101} \sum_{r} \max_{k:\, F_k / G \ge r} \frac{F_k}{k}
```

- $r$: recall level: 0, 0.01, ..., 1; a level that is not reached counts 0
- $k$: number of predictions, from the highest score of the set
- $F_k$: boxes found by the first k predictions at an IoU of at least 0.50
- $G$: number of boxes

### `coco_ap75`

Average precision of COCO at IoU 0.75.

```math
\mathrm{AP} = \frac{1}{101} \sum_{r} \max_{k:\, F_k / G \ge r} \frac{F_k}{k}
```

- $r$: recall level: 0, 0.01, ..., 1; a level that is not reached counts 0
- $k$: number of predictions, from the highest score of the set
- $F_k$: boxes found by the first k predictions at an IoU of at least 0.75
- $G$: number of boxes

### `coco_ar100`

Average recall of COCO with 100 predictions per image.

```math
\mathrm{AR} = \frac{1}{10} \sum_{t} \frac{F_t}{G}
```

- $t$: IoU threshold: 0.50, 0.55, ..., 0.95
- $F_t$: boxes found at threshold t
- $G$: number of boxes

### `coverage_at_error`

Coverage at an error.

```math
\mathrm{coverage}@\mathrm{err}_e = \frac{1}{N} \max\left\{ n \in T : \frac{E_n}{n} \le \frac{e}{100} \right\}
```

- $N$: number of samples
- $e$: largest share of errors, in percent
- $T$: numbers of samples that a limit on the highest probability can keep
- $E_n$: errors among the n samples with the highest probability of the predicted class; samples with one probability each count for the mean error of them all

### `cs`

Cumulative score.

```math
\mathrm{CS}@k = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\big[\,|\hat{y}_i - y_i| \le k\,\big]
```

- $N$: number of samples
- $\hat{y}_i$: prediction for sample i
- $y_i$: target of sample i
- $k$: largest error counted as right, in the unit of the target

### `dice`

Dice, per image.

```math
\mathrm{Dice} = \frac{1}{N} \sum_{i=1}^{N} \frac{2\,TP_i + s}{2\,TP_i + FP_i + FN_i + s}
```

- $N$: number of images
- $TP_i$: true positives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $FN_i$: false negatives among the pixels of image i
- $s$: smoothing term, 1e-7

### `ece`

Expected calibration error.

```math
\mathrm{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{N} \left|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\right|
```

- $N$: number of samples
- $B_m$: samples whose highest probability is in bin m, ((m - 1) / 15, m / 15]
- $\mathrm{acc}(B_m)$: share of the samples of the bin whose predicted class is the label
- $\mathrm{conf}(B_m)$: mean highest probability of the samples of the bin

### `ece_class`

Expected calibration error of one class.

```math
\mathrm{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{N} \left|\mathrm{pos}(B_m) - \mathrm{conf}(B_m)\right|
```

- $N$: number of samples whose label of the class is 0 or 1
- $B_m$: samples whose probability of the class is in bin m, ((m - 1) / 15, m / 15]
- $\mathrm{pos}(B_m)$: share of the samples of the bin whose label of the class is 1
- $\mathrm{conf}(B_m)$: mean probability of the class over the samples of the bin

### `ece_mean`

Mean expected calibration error over the classes.

```math
\mathrm{ECE}_{\mathrm{mean}} = \frac{1}{|C|} \sum_{c \in C} \mathrm{ECE}_c
```

- $C$: classes whose ECE is defined
- $\mathrm{ECE}_c$: ECE of class c (card ece_class)

### `eer`

Equal error rate.

```math
\mathrm{EER} = \frac{\mathrm{FAR}(t^*) + \mathrm{FRR}(t^*)}{2}, \quad t^* = \arg\min_{t \in T} |\mathrm{FAR}(t) - \mathrm{FRR}(t)|
```

- $T$: scores of the trials
- $t^*$: threshold where the two rates are closest
- $\mathrm{FAR}(t)$: share of the negative trials with a score of at least t
- $\mathrm{FRR}(t)$: share of the positive trials with a score below t

### `eer_roc`

Equal error rate over the ROC points.

```math
\mathrm{EER} = \frac{\mathrm{FAR}(t^*) + \mathrm{FRR}(t^*)}{2}, \quad t^* = \arg\min_{t \in T} |\mathrm{FAR}(t) - \mathrm{FRR}(t)|
```

- $T$: thresholds of the points of the ROC curve, collinear points dropped
- $t^*$: threshold where the two rates are closest
- $\mathrm{FAR}(t)$: share of the negative trials with a score of at least t
- $\mathrm{FRR}(t)$: share of the positive trials with a score below t

### `epsilon_error`

Epsilon-error of apparent age.

```math
\epsilon = \frac{1}{N} \sum_{i=1}^{N} \left(1 - \exp\left(-\frac{(x_i - \mu_i)^2}{2 \sigma_i^2}\right)\right)
```

- $N$: number of samples with a prediction
- $x_i$: predicted age of sample i
- $\mu_i$: mean of the votes of the annotators for sample i
- $\sigma_i$: standard deviation of these votes

### `exact_match`

Exact match of an answer.

```math
\mathrm{EM} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[\hat{a}_i = a_i]
```

- $N$: number of questions of the part (all, closed or open)
- $\hat{a}_i$: normalized answer to question i
- $a_i$: normalized label of question i

### `f1`

F1 of the positive class.

```math
F_1 = \frac{2\,TP}{2\,TP + FP + FN}
```

- $TP$: true positives of class 1
- $FP$: false positives of class 1
- $FN$: false negatives of class 1

### `f1_macro`

Macro F1.

```math
F_1^{\mathrm{macro}} = \frac{1}{|C|} \sum_{c \in C} \frac{2\,TP_c}{2\,TP_c + FP_c + FN_c}
```

- $C$: classes that are a label or a prediction
- $TP_c$: samples of class c predicted as c
- $FP_c$: samples of another class predicted as c
- $FN_c$: samples of class c predicted as another class

### `f1_macro_by`

Macro F1 over the values of a layer.

```math
F_1^{\mathrm{by}} = \frac{1}{|V|} \sum_{v \in V} \frac{2\,TP_v}{2\,TP_v + FP_v + FN_v}
```

- $V$: values of the layer; the F1 of a value is 0 for a zero denominator
- $TP_v$: true positives of class 1 among the samples of value v
- $FP_v$: false positives of class 1 among the samples of value v
- $FN_v$: false negatives of class 1 among the samples of value v

### `frechet`

Fréchet distance.

```math
\mathrm{FD} = \lVert \mu_g - \mu_r \rVert^2 + \operatorname{Tr}\!\left(\Sigma_g + \Sigma_r - 2\,(\Sigma_g \Sigma_r)^{1/2}\right)
```

- $\mu_g$: mean of the features of the generated samples
- $\mu_r$: mean of the features of the reference samples
- $\Sigma_g$: covariance of the features of the generated samples
- $\Sigma_r$: covariance of the features of the reference samples

### `hd95`

95th percentile Hausdorff distance.

```math
\mathrm{HD95} = \frac{1}{N} \sum_{i=1}^{N} P_{95}\!\left(\{d(a, \partial Y_i) : a \in \partial \hat{Y}_i\} \uplus \{d(b, \partial \hat{Y}_i) : b \in \partial Y_i\}\right)
```

- $N$: number of images
- $P_{95}$: 95th percentile of the distances of both sets pooled
- $\partial \hat{Y}_i$: border pixels of the predicted mask of image i
- $\partial Y_i$: border pixels of the label mask of image i
- $d$: Euclidean distance from a pixel to the nearest pixel of a border

### `iou`

Intersection over union, per image.

```math
\mathrm{IoU} = \frac{1}{N} \sum_{i=1}^{N} \frac{TP_i + s}{TP_i + FP_i + FN_i + s}
```

- $N$: number of images
- $TP_i$: true positives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $FN_i$: false negatives among the pixels of image i
- $s$: smoothing term, 1e-7

### `mae`

Mean absolute error.

```math
\mathrm{MAE} = \frac{1}{N} \sum_{i=1}^{N} |\hat{y}_i - y_i|
```

- $N$: number of samples with a prediction
- $\hat{y}_i$: prediction for sample i
- $y_i$: target of sample i

### `min_dcf`

Minimum detection cost.

```math
\mathrm{minDCF}@p = \min_{t} \frac{p \, \mathrm{FRR}(t) + (1 - p) \, \mathrm{FAR}(t)}{\min(p, 1 - p)}
```

- $p$: prior of a target trial
- $t$: threshold
- $\mathrm{FAR}(t)$: share of the negative trials with a score of at least t
- $\mathrm{FRR}(t)$: share of the positive trials with a score below t

### `mmd`

Maximum mean discrepancy.

```math
\mathrm{MMD}^2 = \frac{1}{m(m-1)} \sum_{i \neq j} \left(k(x_i, x_j) + k(y_i, y_j)\right) - \frac{2}{m^2} \sum_{i,j} k(x_i, y_j), \quad k(a, b) = \left(\frac{a^\top b}{D} + 1\right)^3
```

- $m$: samples in a subset
- $x_i$: features of a generated sample
- $y_i$: features of a reference sample
- $D$: number of features
- $k$: polynomial kernel

### `one_minus_ned`

1 - normalized edit distance.

```math
1 - \mathrm{NED} = \frac{1}{N} \sum_{i=1}^{N} \left(1 - \frac{d(\hat{t}_i, t_i)}{\max(|\hat{t}_i|, |t_i|)}\right)
```

- $N$: number of samples
- $\hat{t}_i$: normalized prediction for sample i
- $t_i$: normalized label of sample i
- $d$: Levenshtein distance

### `one_off`

One-off accuracy.

```math
\mathrm{Accuracy}_{\pm 1} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\big[\,|\hat{c}_i - c_i| \le 1\,\big]
```

- $N$: number of samples
- $\hat{c}_i$: predicted class index of sample i, rounded to the nearest integer
- $c_i$: index of the class that holds the target of sample i; a target below the first edge is never right

### `pixel_accuracy`

Pixel accuracy, per image.

```math
\mathrm{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \frac{TP_i + TN_i + s}{TP_i + TN_i + FP_i + FN_i + s}
```

- $N$: number of images
- $TP_i$: true positives among the pixels of image i
- $TN_i$: true negatives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $FN_i$: false negatives among the pixels of image i
- $s$: smoothing term, 1e-7

### `pixel_precision`

Pixel precision, per image.

```math
\mathrm{Precision} = \frac{1}{N} \sum_{i=1}^{N} \frac{TP_i + s}{TP_i + FP_i + s}
```

- $N$: number of images
- $TP_i$: true positives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $s$: smoothing term, 1e-7

### `pixel_recall`

Pixel recall, per image.

```math
\mathrm{Recall} = \frac{1}{N} \sum_{i=1}^{N} \frac{TP_i + s}{TP_i + FN_i + s}
```

- $N$: number of images
- $TP_i$: true positives among the pixels of image i
- $FN_i$: false negatives among the pixels of image i
- $s$: smoothing term, 1e-7

### `pixel_specificity`

Pixel specificity, per image.

```math
\mathrm{Specificity} = \frac{1}{N} \sum_{i=1}^{N} \frac{TN_i + s}{TN_i + FP_i + s}
```

- $N$: number of images
- $TN_i$: true negatives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $s$: smoothing term, 1e-7

### `pooled_dice`

Dice, pooled over the images.

```math
\mathrm{Dice}_{\mathrm{pooled}} = \frac{2 \sum_i TP_i + s}{2 \sum_i TP_i + \sum_i FP_i + \sum_i FN_i + s}
```

- $TP_i$: true positives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $FN_i$: false negatives among the pixels of image i
- $s$: smoothing term, 1e-7

### `pooled_iou`

Intersection over union, pooled over the images.

```math
\mathrm{IoU}_{\mathrm{pooled}} = \frac{\sum_i TP_i + s}{\sum_i TP_i + \sum_i FP_i + \sum_i FN_i + s}
```

- $TP_i$: true positives among the pixels of image i
- $FP_i$: false positives among the pixels of image i
- $FN_i$: false negatives among the pixels of image i
- $s$: smoothing term, 1e-7

### `precision`

Precision.

```math
\mathrm{Precision} = \frac{TP}{TP + FP}
```

- $TP$: true positives of class 1
- $FP$: false positives of class 1

### `quadratic_kappa`

Cohen's kappa with quadratic weights.

```math
\kappa = 1 - \frac{\sum_{i,j} (i - j)^2 \, O_{ij}}{\sum_{i,j} (i - j)^2 \, E_{ij}}, \quad E_{ij} = \frac{1}{N} \sum_{k} O_{ik} \sum_{k} O_{kj}
```

- $N$: number of samples
- $O_{ij}$: number of samples of class i predicted as class j
- $E_{ij}$: number expected by chance from the labels and the predictions

### `recall`

Recall.

```math
\mathrm{Recall} = \frac{TP}{TP + FN}
```

- $TP$: true positives of class 1
- $FN$: false negatives of class 1

### `specificity`

Specificity.

```math
\mathrm{Specificity} = \frac{TN}{TN + FP}
```

- $TN$: true negatives of class 1
- $FP$: false positives of class 1

### `tar_at_far`

True acceptance rate at a false acceptance rate.

```math
\mathrm{TAR}@x = \frac{1}{P} \sum_{i=1}^{P} \mathbf{1}[s_i \ge \tau], \quad \tau = n_{(r)}, \quad r = \lfloor x Q / 100 \rfloor
```

- $x$: false acceptance rate in percent
- $P$: number of positive trials
- $Q$: number of negative trials
- $s_i$: score of positive trial i
- $\tau$: threshold
- $n_{(r)}$: score of rank r among the negative trials, from the highest, the rank counted from 0

### `tar_at_low_far`

True acceptance rate at a false acceptance rate below 1%.

```math
\mathrm{TAR}@x = \max_{t} \frac{1}{P} \sum_{i=1}^{P} \mathbf{1}[s_i \ge t] \quad \text{with} \quad \sum_{j=1}^{Q} \mathbf{1}[n_j \ge t] \le \lfloor x Q / 100 \rfloor
```

- $x$: false acceptance rate in percent
- $P$: number of positive trials
- $Q$: number of negative trials
- $s_i$: score of positive trial i
- $n_j$: score of negative trial j
- $t$: threshold

### `token_recall`

Token recall of an answer.

```math
\mathrm{TR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{|W_i|} \sum_{w \in W_i} \mathbf{1}[w \in A_i]
```

- $N$: number of questions of the part (all, closed or open)
- $W_i$: words of the normalized label of question i, repeated words counted each time; for a label without words the value is 1 when the answer has none either, else 0
- $A_i$: set of the words of the normalized answer to question i

### `word_accuracy`

Word accuracy.

```math
\mathrm{WA} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[\hat{t}_i = t_i]
```

- $N$: number of samples
- $\hat{t}_i$: normalized prediction for sample i
- $t_i$: normalized label of sample i

<!-- /formulas -->
