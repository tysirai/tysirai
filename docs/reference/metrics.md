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
   average precision of COCO.
5. A metric that needs the data of one benchmark has its card in its pack: `epsilon_error`
   needs the votes of the annotators of ChaLearn LAP 2015 and is in the age pack.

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
| `unit`, `range` | `share` (0 to 1), `target`, `pixels` or `score`; the lowest and the highest value, `null` when there is none. |
| `paper_scale` | Factor from the value here to the value papers print: 100 for a share printed in percent. Empty when papers do not agree or it was not checked. |
| `per_sample` | The per-sample value that a board resamples, when the metric is their mean. |
| `aggregate` | `mean` of per-sample values, `pooled` counts over the samples, or a `curve` over them. |
| `missing` | What a sample without a usable prediction scores: `wrong` (an error of the metric: the other class of a binary label, a probability of 1 on the class after the label, an error above every bound of `cs@k`), `worst` (the worst answer for that sample: the class farthest from the label for `quadratic_kappa`; for AUROC, a score below all others on a class where the sample is positive and above all others where it is negative), `lowest` (for the verification metrics: 1 below the lowest score of the dataset), `excluded` (left out, and counted next to the metrics: MAE and the epsilon-error) or `scored` (the family has no missing prediction: an empty text, answer, mask or list of boxes is scored as it is). A run reports the samples with a prediction (`n`) and the others (`failures`, `no_face`) either way. |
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
| `f1` | `f1` | binary | higher | share | no | wrong | numpy |
| `f1_macro_by` | `f1_macro_by` | binary | higher | share | no | wrong | numpy |
| `precision` | `precision` | binary | higher | share | no | wrong | numpy |
| `recall` | `recall` | binary | higher | share | no | wrong | numpy |
| `specificity` | `specificity` | binary | higher | share | no | wrong | numpy |
| `auroc` | `auroc` | multiclass | higher | share | no | worst | scikit-learn |
| `balanced_accuracy` | `balanced_accuracy` | multiclass | higher | share | no | wrong | numpy |
| `brier` | `brier` | multiclass | lower | score | no | wrong | numpy |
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
| `eer` | `eer` | verification | lower | share | no | lowest | numpy |
| `eer_roc` | `eer_roc` | verification | lower | share | no | lowest | numpy |
| `tar_at_far` | `tar@far([1-9][0-9]?)` | verification | higher | share | no | lowest | numpy |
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
