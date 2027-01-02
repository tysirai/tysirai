# Leaderboards

A board is built from runs by a versioned specification; it is never edited. Every row is a
published model at a pinned version, evaluated by TysirAI on the board's protocol (see
[Evaluation and runs](../guides/evaluation.md)).

```bash
tysirai leaderboard build str --out board/
tysirai leaderboard build str --out board/ --runs /path/to/runs --runs /other/runs
```

## 1. Specification

```yaml
board: board/1
name: str
title: Scene text recognition
protocol: str/benchmark@v1
primary:
  metric: word_accuracy
  aggregate: mean_over_datasets
statistics:                 # optional; these are the defaults
  confidence: 0.95
  resamples: 1000
  seed: 0
models:
  - tysirai/CRNN-STR@v1
  - tysirai/DAN-STR@v1
```

| Field | Content |
|---|---|
| `board` | Schema version, `board/1`. |
| `name`, `title` | Short name (lowercase letters, digits, `-`, `_`) and title. |
| `protocol` | The protocol with its version. |
| `protocols` | In place of `protocol`, for a board on several protocols: a list of `{ref, average}`, in table order. `average: false` shows the datasets of a protocol without counting them in the primary value (default `true`). |
| `primary` | The metric that ranks the rows, and its aggregation. `mean_over_datasets`: the unweighted mean over the datasets of the averaged groups of the averaged protocols. `mean_over_protocols`: the unweighted mean over the averaged protocols of the mean over their averaged datasets, so a protocol with five test sets weighs as one with one. The rows are ranked highest first, or lowest first for an error metric (`mae`, `epsilon_error`), as the metric card says (`direction`); a metric without a card is refused. |
| `data_variant` | Optional: only runs that read every dataset from this variant of its card make rows (for example `release`, the official images). |
| `sample_ids` | Optional: `sha256` publishes each prediction with the SHA-256 (hex) of `<card name>/<sample id>` in place of the sample id, for datasets whose file names hold labels (`UTKFace/part1/10_0_0_20170104013211746.jpg`). The run store keeps the file names; anyone with the release computes the same ids (`python -m tysirai.packs.age.ids <card> <root>` for the age cards, which prints each path as a JSON string). |
| `statistics` | The bootstrap of the intervals and rank groups (Section 4): confidence level (above 0.5, below 1), number of resamples (100 to 100,000) and seed. |
| `models` | Published models, each pinned to a version tag (`org/name@v1`), without repeats (ignoring case). On a board with `protocols`, an entry can also be a mapping from each protocol to a model: a row of several models (below). |
| `outside` | Optional: models of `transformers` or `timm`, each pinned to its full commit (`org/name@<commit>`), one row per model. Such a row has `outside: true` and its `source` (repository, commit, files, library and version), the board page marks it, and its training data and test overlap are unknown. A copy of such a model in `models` is refused, unless it has a training record of TysirAI. A model in a local folder is on no board, since nobody else can load it. |
| `regimes` | Optional: what the rows were trained on, as `synthetic`, `real` (real data, alone or with synthetic data) and `zero-shot` (not trained for the task of the board), each with the names of its rows. A row that no list names is `unknown`. Each row of `results.jsonl` has the value in `regime` (`null` when unknown), and the board page has a filter for it. The rank does not change. |

The STR board is [catalog/boards/str.yaml](https://github.com/tysirai/catalog/blob/main/boards/str.yaml): the 22 STR models (3 of them trained by TysirAI, see [Training](../guides/training.md)) and the 8 VLMs on
`str/benchmark@v1`, ranked by the mean word accuracy over the 17 averaged datasets
(`incomplete-ori` is reported but not averaged).

A row of several models is one method that is trained again for each test set, such as the five
probes of a cross-validation, each scored on the fold it was not trained on:

```yaml
protocols:
  - ref: brain/figshare@v1          # the test set is fold 1
  - ref: brain/figshare-fold2@v1
primary: {metric: balanced_accuracy, aggregate: mean_over_protocols}
models:
  - brain/figshare@v1: tysirai/BiomedCLIP-Figshare@v1
    brain/figshare-fold2@v1: tysirai/BiomedCLIP-Figshare-fold2@v1
  - tysirai/BiomedCLIP-ZeroShot-Brain@v1      # one model on every fold
```

1. The mapping names a model for every protocol of the board. The models of a row have the same
   `config.json`: only their weights differ.
2. The row has the name of the model of the first protocol, and lists all of them in `models`.
3. The training data and the overlap of each model are taken on its own protocol only, since the
   probe of fold 2 is trained on fold 1.
4. The intervals cover the choice of the test samples, not the variation between trainings: the
   training sets of the folds share samples, so the values of the folds are not independent.

A dataset name that several protocols use gets its split on the board (`Figshare-fold2`).

## 2. Which run makes a row

For each model, the build reads the run stores (`--runs`, repeatable; default: the run store,
`TYSIRAI_RUNS`) and takes a run that:

1. was made with that model version: the run records the name and the SHA-256 of every file of
   the model, which must be the files the host publishes for that version;
2. ran the published weights: `tysirai.load` records the hash of the weights it loaded, and the
   hash of the weights that ran (`identity.model.weights`) must equal it, so a model changed in
   memory after loading (new weights, fine-tuning) makes no row. Runs made before TysirAI 0.1.6
   record no such hash and keep the check of item 1 only;
3. follows the board's protocol: the same name, version and content (hash);
4. covers every sample (no `--limit`), and is complete (its files match its record);
5. when the board names a `data_variant`, read every dataset from that variant of its card.

On a board with `protocols`, every row needs such a run on each protocol. All the runs of a
board read the same data (card, variant and files, as their records list them), for every kind
of protocol, since their rows are ranked against each other; set `data_variant` when copies of
several variants exist. A run made before its card got a cluster (`samples.cluster`), or before
the dataset was renamed, has read the same card: only the statistics of the board use the
cluster, and they take it from the card of today. Any other change of the card is refused, and
the message names what differs.

The runs of a protocol are also scored with the same [metric cards](metrics.md), name and
version, as their records list them (`metric_cards`); a run made before the record listed
them counts as version 1 of each card. A version listed in `same_when_answered` of the
installed card counts as the installed one when the run answered every sample of the protocol,
since both give the same value then. A board with runs of two versions of a card is refused:
evaluate again, so that one version scores every row.

When several runs qualify, the run made with the newest TysirAI version is taken, then the one
finished last (a run found in several stores is compared copy by copy; the run id and its files
break ties, so the choice does not depend on the order of `--runs`). When a model has no such
run, the build fails and lists, for every model, why (no run, runs of other protocols, limited
runs, runs of other files). A run folder that cannot
be read, or whose `run.json` has a field of another type than the build reads (for example a
`metric_cards` value that is not a text), is reported and skipped, with the field; when the
build fails, the skipped runs are listed with the reasons.

## 3. Output

```
<out>/board.json                                    the specification, the protocol and
                                                    its hash, the averaged datasets, the
                                                    datasets with the details of their
                                                    cards, and the statistics settings
<out>/results.jsonl                                 one row per model, ranked
<out>/predictions/<org>/<name>/<version>/<dataset>.jsonl   sample_id, prediction (null: not scored, e.g. no face found)
<out>/samples.json                                  per-sample views, VQA and single-label
                                                    boards only
```

`board.json` has the schema `board-results/2` (version 1 had no statistics). A row of
`results.jsonl` holds: `ranked`, `rank`, `rank_group`, `ci` (Section 4; `rank` and `rank_group`
are null for a row that is not ranked, items 15 and 16), `not_ranked` (only for such a row: the reasons), `model`, `version`, `models` (only for a row of several models: the model of each protocol), `run` (the run id; on a board with `protocols`, the run id of each protocol), `tysirai` (the
version that made the run), `made_with` (what the runs were made with, below), `revision` (the host revision of the model), `primary`, `average`
(each metric over the averaged datasets, with the weights of the aggregation), `groups` (the group averages of the protocol; on a board with `protocols`, per protocol name the mean of its averaged datasets),
`datasets` (per dataset: `n`, each metric, and the groups the run scored: `mae_by_group`, `mae_by_layer`, `groups_by`), `coverage` (per averaged dataset, `[answered, total]`: the samples with a value of the primary metric, or with a prediction for AP, AUROC and the single-label metrics, and all samples; for the `_closed` and `_open` VQA parts the questions of the other part count as without a value), `complexity` (parameters, bytes of the weights,
FLOPs and the counter that measured them), and from the model card: `task`, `type` (the model
type facet of the card, for example `specialized` or `vlm`), `paper`, `arxiv`,
`year`, `code` and `licenses`. `arxiv` and `year` are read from the free-text `paper` of the
card (`null` when absent). A row of a model of another library (`outside`) has no card: its
`version` is the commit, `task` is that of the protocol, and the license of the weights is the one that its
repository states. `training` lists the training datasets of the card (`null` when the
card says `undisclosed`), and `test_overlap` is `true` when one of them is a test dataset of
the board and the card names no benchmark part of that version for it: the model may have been
trained on test images (for example on a random split of all the images). It is `false` only
when every training dataset is a declared part, such as the `train` part of the official
benchmark, which the evaluator keeps apart by sample ids. It is `null` (unknown) otherwise: the
card is undisclosed, a training dataset has another name and may hold the test images, or the
`leak_check` of a run is `unknown` ([evaluation](../guides/evaluation.md), section 1).
`seeds` lists the seeds that TysirAI trained the model with, read from the `training.json` beside
the model ([training](../guides/training.md), Section 5); it is `null` for a model that TysirAI did
not train. The board page writes "one seed" in the "Training data" column of a row with a single
one: the interval of such a row holds the noise of the test samples, not that of the training.
`input` says what the encoder sees of an image, read from its graph: `{"pixels": 224, "view":
"center crop"}`. A row has it when its graph has one of the preprocessing nodes that the build
knows (`_INPUTS`). The page of the retina boards shows it as a column (`showInput` in `config.js`).

`answer_mass` is only in the row of a VLM scored without generation (`multilabel` and `multiclass`
protocols): per dataset, how much probability its counted answers hold together at the first token
([VLMs](../guides/vlm.md), item 9), or `null` when the run did not record it. The board page shows
the median in the column "Counted answers (%)" and marks a row with a median below 50% with a
double dagger. The row keeps its place and its rank.

`made_with` lists what changes predictions and is not in the run id: `device` (the type, for
example `cuda`), `torch`, `precision` (the dtype of the weights, and the `torch.autocast` if there
was one) and `tysirai`, and the git `commit` of the code. Each is a list, since a run made in
shards or in several attempts can have several values; `null` means that a run does not record
it (an installed package has no commit, and runs up to v0.1.7 have no precision).
`made_with` of `board.json` lists the values of `tysirai`, `torch`, `device` and `precision` that
are not the same in all the rows, and is empty when they are. The Space shows the values of a
row in its last column, and the differences above the table. Boards built before v0.1.8 have
neither.

`board.json` lists in `datasets` every dataset of the protocol, in table order, with the
details of its dataset card: `name` (the column), `card` (the pinned card, for example
`tysirai/IIIT5K-STR@v1`), `split`, `group`, `averaged`, and from the card `title`, `samples`
(the size of the split), `paper`, `arxiv`, `year`, `source`, `license`, `redistribution` and
`commercial` (`allowed`, `forbidden` or `unstated`), and `resample_unit`, the unit the bootstrap
draws (`sample`, or the `cluster` unit of the card, such as `patient`; Section 4, item 12;
`null` for a dataset that is not averaged, since it is not resampled). The build looks the cards up in the
catalogs; a dataset without a card stops the build. Boards built before this list have none,
and the Space then shows no dataset details.

The predictions have no label: the labels belong to the datasets, and no STR dataset clearly
allows their redistribution (see [STR dataset licenses](../packs/str/dataset-licenses.md)). Anyone with
a local copy can score them against its labels.

`samples.json` holds the per-sample views of the Samples tab of a Space (#423), over the ranked
rows. It is written for a VQA or a single-label board; for a text board
`scripts/sample_views.py` writes it from a local copy of the labels. Per dataset it has `n`,
`right` (how many samples each number of models answers right), `hardest` (at most 50 samples
that no model answers right, by sample id, with the answer of each model) and, on a single-label
board, `confusion` (per model, a row per label: the count of each predicted class, then the
samples without an answer). `errors` counts the wrong answers of each model by type (`types`
names them). A sample is listed in `hardest` only when its answers cannot give the label away:
on a VQA board only open questions; on a single-label board only when the wrong classes shown
leave more than one class open, so a two-class board lists none. Sample ids are hashed as in the
predictions when `sample_ids` is `sha256`. No `samples.json` is written for number, multi-label,
detection and text boards: per-sample errors with the published predictions would give the age
labels away, and the other families have no single right answer per sample.

The files hold no time, path or machine name, and are written in a fixed order: building
twice from the same runs gives the same files. `--out` must be a new folder, an empty one, or
an earlier build, which is replaced under a lock (the earlier build is kept until the new one
is in place); any other folder is left as it is.

## 4. Confidence intervals and rank groups

The statistics are computed from the per-sample scores of the
predictions (`tysirai.eval.stats`, built on `scipy.stats.bootstrap`):

1. **Interval.** `ci` is the percentile bootstrap interval of the primary value: the samples of
   each averaged dataset are resampled with replacement, separately, and the primary value is
   computed again, `resamples` times: the unweighted mean over the datasets
   (`mean_over_datasets`), or, for `mean_over_protocols`, the mean with each dataset weighted
   by 1 over the number of averaged datasets of its protocol, so that every protocol has the
   same weight (the five UTKFace splits count as much as FG-NET). Item 18 has the exception.
2. **Rank groups.** Rows are taken in rank order. A row joins the group of the row before it
   when it does not differ significantly from the first row of that group (item 13); otherwise it
   starts a new group. Comparing with the first row of the group, not with the row just above,
   keeps a group from chaining rows that differ.
3. **Same files.** The resamples come from a generator seeded by `seed`: the same runs, settings
   and library versions give the same intervals and groups.
4. **Check.** The per-sample scores are recomputed from the predictions; when their mean differs
   from the run's score, the build fails.

5. **Paired by sample.** The per-sample scores of every row are put in sample id order, and the
   build fails when two rows do not hold the same samples of a dataset.
6. **Fixed datasets.** A dataset whose per-sample scores are all equal (one sample, for example)
   has the same mean in every resample; it enters the mean as a fixed value.
7. **Errors.** For MAE the per-sample value is the absolute error of the clipped prediction. A
   sample without a prediction (no face found by the prefix, or no number in the answer) has
   none: it is left out of its row and of the paired differences with it, so two rows are
   compared on the samples both score. With `mean_over_protocols` each dataset enters the mean
   with its weight.
8. **Detection metrics.** AP (`ap`, `ap@<subset>`) is not a mean of per-sample values: it sums
   counts over the images (`tysirai.eval.metrics.detection`). For these metrics the images of
   each averaged dataset are resampled with replacement and AP is computed again from the
   counts of the drawn images, `resamples` times, with the scores normalized once over the full
   set. The COCO metrics (`coco_ap`, ...) are resampled in the same way: the predictions are matched
   and sorted once, and each counts as many times as its image is drawn.
   `ci` is the percentile interval of these values, and the rank groups use the rule of
   item 2 on the differences over the same resamples. `board.json` names this method in
   `statistics.method`.
9. **Multi-label metrics.** AUROC (`auroc_mean`, `auroc_<class>`) is not a mean of per-sample
   values either. The images are resampled in the same way, with the same draws for every row,
   and the AUROCs are computed again on each resample (a drawn image counts as many times as it
   is drawn). An image without a prediction from a model takes the worst scores for its labels (item 15), so
   every row is resampled on the same images. With several protocols the metric is computed
   again on each dataset, and the means are weighted as the primary value. The ECE and the Brier
   score (`ece_mean`, `brier_<class>`) take the same path; they leave an image without a
   prediction out.
10. **VQA metrics.** `exact_match` and `token_recall` are means over the questions: the
   per-sample value is the score of each question (1 or 0 for `exact_match`). For the `_closed`
   and `_open` parts, a question of the other part has no value and is left out, as a sample
   without a prediction is for MAE. The question kinds come from the predictions (`kind`) when
   the protocol maps a layer of the card, otherwise from the labels (`yes` or `no` is closed).
   Rows are paired by sample id, label and kind. When the primary metric is a VQA metric,
   every run must have read the same data (card, variant and files, as its record lists them),
   so the rows pair the same questions; set `data_variant` when copies of several variants
   exist.
11. **Single-label metrics.** On a protocol with a `multiclass` section, a board ranks by
   `accuracy`, `balanced_accuracy`, `f1_macro`, `auroc`, `quadratic_kappa`, `ece`,
   `brier`, `aurc`, `augrc`, `accuracy@cov<N>` or `coverage@err<N>`. Most of them are not means of per-sample values (kappa takes the draws as sample weights), so the samples are resampled as the images of item 9, with the same draws
   for every row, and the metric is computed again on each resample; accuracy and the Brier score
   take the same path. A class without a drawn sample has no recall, as a class that is not a label of the
   dataset, and a class that is neither a drawn label nor an answer has no F1. A sample that the
   prefix dropped (`not_found: drop`) is not scored, drawn or counted in `coverage`, as in the run. A sample without a prediction is filled as item 15 says (a wrong class, or the
   worst answer for AUROC and kappa), so every row is resampled on the same samples. With more than
   two classes, the AUROC of a resample is the mean over the classes it can score (a class
   without a drawn sample, or with only its own samples, has none); with two classes it is the
   AUROC of class 1. A resample that leaves the metric undefined (no class scored, or no class 1
   AUROC with two classes) stops the build, as for AP and multi-label AUROC: the dataset is too
   small for the bootstrap. As for VQA, every run
   must have read the same data (card, variant and files), since the sample ids of a parquet
   variant are row positions. A single-label board has one protocol.
12. **Clusters.** When the card of an averaged dataset names a `cluster` (several images of one
   patient, several questions of one image), or a `clusters.tsv` beside it lists one
   ([dataset cards](dataset-cards.md), Section 8), the bootstrap draws whole clusters of that dataset
   instead of single samples, for the intervals, the rank groups and the resampled metrics of
   items 8, 9 and 11; the mean of a dataset in a resample is over the samples of the drawn
   clusters. Samples of one cluster are not independent, so the intervals of a sample bootstrap
   are too narrow there (on the NIH ChestX-ray14 test set, about 1.4 times, #473). Without a
   cluster the samples are drawn one by one, as before. Averaged datasets that read the same split
   of one card (folders 3 and 4 of the age splits) share one draw of its samples or clusters. `board.json` gives the unit of each
   dataset in `resample_unit`, and `statistics.method` says so.
13. **All pairs at once.** The first row of a group is chosen by the same scores that are then
   tested, so the test must hold for any choice. All pairs of ranked rows are tested together, at
   the family-wise level `1 - confidence` of `statistics` (0.05 by default), with the step-down
   max-T bootstrap (Romano and Wolf, 2005):
    1. every row is resampled on the same samples, and the paired difference of each pair is divided
       by its bootstrap standard error;
    2. in each resample, the largest deviation from the observed difference over all pairs is
       kept; two rows differ when their own value is above the `confidence` quantile of these;
    3. the quantile is taken again over the pairs not yet found different, until nothing changes.

    In simulations of 30 equal models, about 5% of the boards get more than one group with 1,800
    samples in all, and about 8% with 600: the level is a little above the stated one on small test
    sets, and more resamples do not change it. The price is power: a single model that is truly better
    by 5 points stands alone in group 1 in 73% of the boards of 10 models, and in 25% of those of 30
    models (three test sets of 600 samples). `statistics.method` names the rule
    ([#756](https://github.com/tysirai/tysirai/issues/756)). Boards built up to v0.1.7 compare each
    row with the first row of its group only, with Holm's correction: their groups split equal models
    too often (29% in the same simulation). A published snapshot keeps its groups.

14. **No common sample.** When two ranked rows score no common sample on a
   dataset (every sample lacks a value in one of them), there is no paired difference and the
   build stops, naming the two rows and the dataset.
15. **Missing answers and coverage.** A sample without a usable answer is scored as the card of
   the metric says (`missing`, [Metrics](metrics.md)): wrong for the accuracy-type metrics, the
   worst answer for its label for AUROC and the quadratic kappa, left out for MAE. A row that answers less than 95% of the samples of
   an averaged dataset (`coverage`) is shown with its value and interval, and is not ranked (a
   metric whose card scores every sample, such as the VQA and text metrics, has no missing
   answer, so the rule does not apply there):
   `ranked` is false, `rank` and `rank_group` are null, and `results.jsonl`, the command line and
   the Spaces put it after the ranked rows.
16. **Test samples in the training or the choice.** A row with `test_overlap: true` (Section 3) is shown with its value and
   interval, and is not ranked, like a row of item 15: a model that may have been trained on the
   test images is not compared with the others. A row whose overlap is unknown (`null`) stays
   ranked, since most vision-language models do not say what they were trained on; its training
   data are shown as undisclosed or listed. Two more cases are not ranked, on the averaged datasets:
   a model that was chosen on the scored split (`selected` in the leak check), and a model whose
   training data share samples with the test by a reviewed overlap report. `not_ranked` of a row
   gives the reasons: `test_overlap`, `coverage` (item 15), `selected_on_test`, `shared_samples`.
   A ranked row does not have the field. Snapshots built before one of these rules ranked such rows; `statistics.method` of `board.json` says
   which rule a snapshot used.
17. **Cards of the build.** The build scores the predictions again with the installed metric
   cards and shows the stored values of the other metrics, so a run scored with another version
   of the card of any metric of the board (a run without `metric_cards` counts as version 1) is
   refused: a new version of a card is a new edition. A version that differs only in the
   treatment of missing answers (`same_when_answered`) is accepted when the run answered every
   sample; the refusal names the datasets with a sample without an answer.
18. **Right or wrong answers.** The bootstrap interval is too narrow near 0 and 1, above all with few
   samples or patients, and it has no width for a model without an error (#923). When every sample
   is right or wrong (`accuracy`, `word_accuracy`, `exact_match`) and the board averages one dataset,
   `ci` is therefore the exact binomial interval (Clopper-Pearson). With clusters (item 12) the
   number of samples is replaced by the effective number of Korn and Graubard (1998), as
   `svyciprop(method = "beta")` of the R package `survey` does; without any error the images of one
   patient count as one. `statistics.method` says when a board has this interval. The rank
   groups stay those of item 2. All other metrics, and a mean over several datasets, keep the
   bootstrap, so read their intervals with care near 0 and 1. When every resample gives the same
   value, `ci` is null: the interval is not known, and the Space says "no error seen" for a
   perfect score. In simulations with 45 patients the exact interval still holds the true
   value in 90% to 94% of the test sets, not 95%.

Building needs the extra `report` (`pip install "tysirai[report]"`: `scipy`, and `rapidfuzz` and
`scikit-learn` to score the predictions again). An earlier build in `--out`, of schema `board-results/1` or 2, is
replaced.

## 5. Publication and the Space

The built STR board is published as the dataset
[tysirai/STR-Leaderboard-results](https://huggingface.co/datasets/tysirai/STR-Leaderboard-results)
(CC BY 4.0). Its main branch is the live board; a snapshot is a tag (`2026.1`, `2026.2`, ...)
and is what should be cited.

The Space [tysirai/STR-Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard) shows
it. It is a static Space (Gradio and Docker Spaces of an organization need a paid plan; static
ones do not): the browser reads the published results, and no model or server code runs. The
code shared by the board Spaces is in [boards/spaces/common/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/common):
`board.js` shapes the results (tested with Node from the test suite), `app.js` draws the page,
`style.css` holds the layout. Each Space has its own folder, [boards/spaces/str/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/str)
here, with its card (`README.md`), its page (`index.html`) and its settings (`config.js`: the
results dataset, the metric, the column titles, the ranking text, and where the dataset cards
are). Every value from the results is written as text, and no script comes from another
host. Column headers sort the tables. When a page opens, it lists the live board and every
snapshot tag, so a new snapshot appears without a change of code. Its tabs:

1. **Leaderboard**: the ranked rows, with the rank group and the 95% interval of the average
   (boards built with `board-results/2`), the model type (with a selector that shows one type
   in every tab, when the board has more than one), the group averages, 1 - NED, parameters, FLOPs, size,
   year, paper, license and what the runs were made with; "Show every test set" adds one column per dataset, whose header
   links to the dataset card.
2. **Per dataset**: the models ranked on one test set, with the sample count, the board rank
   and a link to the dataset card. On the age board, also the MAE by group of the test set,
   with a selector: the age groups (`mae_by_group` of the row) and each layer of
   `mae_by_layer` (gender, race), each cell with the images scored in the group. The view is
   hidden when no row of the test set has groups. On a single-label board (brain,
   histopathology, retina), also a chart of the error on the 5%, 10%, ... 100% of the samples that
   each model is surest of (`error_at_coverage` of the row), with a table of the values. The build
   computes them from the stored predictions, so no model runs again; the chart is hidden for an
   edition built before them. The first eight models of the board have a color each, the others
   are grey.
3. **Datasets**: the test sets of the protocol from `datasets` of `board.json`: name (a link
   to the card on Hugging Face), title, group, split, samples, whether it is averaged, paper,
   year, source, license, and whether the terms allow redistribution and commercial use.
4. **Analysis**: accuracy against parameters, FLOPs, size or year.
5. **About**: how the board is made, and how to request a model.

The Space is published from the repository with `python scripts/publish_space.py` (the token
is read from `HF_TOKEN`): the files of `--shared` (`boards/spaces/common` by default) and of
`--folder`, where a file of the folder replaces the shared file of the same name. Both
folders must be in one git repository, and every local file the page loads must be published.
`--space` defaults to `tysirai/STR-Leaderboard` only for the STR folder; another folder must
name its Space. A new Space is
created public. Files of the Space that are not in the
folder stop the publication; `--prune` deletes them, and `--dry-run` lists what would be
uploaded and deleted. Only files tracked by git are uploaded, as they are in the last commit,
and a file that differs from that commit stops the publication. To restore an earlier version of
the page, check out the commit of the repository that held it and run the script again (a
static Space needs no other tooling). A version from before `config.js` (the STR page before
the face Space) has no such file, so that run lists `config.js` as a file to delete and needs
`--prune`. New models are requested with the issue
template "Request a model"; we port, check, publish and evaluate them ourselves.

The face detection board has its own Space,
[tysirai/Face-Detection-Leaderboard](https://huggingface.co/spaces/tysirai/Face-Detection-Leaderboard),
from [boards/spaces/face-detection/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/face-detection), with the results in
[tysirai/Face-Detection-Leaderboard-results](https://huggingface.co/datasets/tysirai/Face-Detection-Leaderboard-results):

```bash
python scripts/publish_space.py --folder boards/spaces/face-detection --space tysirai/Face-Detection-Leaderboard
```

Its board has one dataset and one group, so the group columns and "Show every test set" are
hidden; the dataset name links to the card in the catalog, since WIDER FACE is not mirrored on
the Hub. The detectors run in OpenCV, where parameters and FLOPs are not counted: the board
writes an uncounted value (0) as unknown, and the page leaves the cell empty.

The facial age estimation board, [catalog/boards/age.yaml](https://github.com/tysirai/catalog/blob/main/boards/age.yaml),
is a board on four protocols: `age/fg-net@v1`, `age/utkface@v2` and `age/cacd@v1` (real age)
rank the rows by their mean MAE (`mean_over_protocols`, lowest first), and
`age/appa-real@v2` (apparent age) is shown but not averaged. The v2 protocols add the MAE by
gender and race (`by_layers`); the cards of FG-NET and CACD name the subject as `cluster`, so
their intervals resample whole subjects; and the published predictions name each sample by a
hash (`sample_ids: sha256`). Snapshot 2026.1 was made with the v1 protocols and file names. It takes only runs on the official
releases (`data_variant: release`). The `release` variants of the age cards, with their manifests,
are kept in a private catalog ([#195](https://github.com/tysirai/tysirai/issues/195)): the public cards host no data and have no variant, so
the runs of this board are made with that catalog added (`catalogs` in the configuration). Its
Space is
[tysirai/Facial-Age-Estimation-Leaderboard](https://huggingface.co/spaces/tysirai/Facial-Age-Estimation-Leaderboard),
built from [boards/spaces/age/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/age),
with the results in
[tysirai/Facial-Age-Estimation-Leaderboard-results](https://huggingface.co/datasets/tysirai/Facial-Age-Estimation-Leaderboard-results)
(CC BY 4.0; first snapshot `2026.1`: MiVOLO v2 and five VLMs; `2026.2` has the same models on the
`@v2` protocols of UTKFace and APPA-REAL, with hashed sample ids; `2026.3` adds two classical models; `2026.4` has the
new dataset names, the training regimes and the seeds, with the same models and ranks; `2026.5` changes only the prediction files: `null` for the images without a face, which the earlier files give a number). It is published with:

```bash
python scripts/publish_space.py --folder boards/spaces/age --space tysirai/Facial-Age-Estimation-Leaderboard
```

Its settings show the errors in years (`percent: false`), CS@5 in percent, the per-dataset tab
lowest first (`lowerIsBetter`), and one group column per protocol. The predictions are
published without labels, as for the other boards.

The chest X-ray board ranks multi-label classifiers on `cxr/nih14@v1`, the official test split
of NIH ChestX-ray14, by the mean AUROC over its 14 findings (Section 4, item 9). Its Space,
from [boards/spaces/cxr/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/cxr), shows
the AUROC of each finding next to the mean, and a "Training data" column from `training`; a
row with `test_overlap` has a dagger after the model name. The Space is
[tysirai/Chest-X-ray-Leaderboard](https://huggingface.co/spaces/tysirai/Chest-X-ray-Leaderboard),
with the results in
[tysirai/Chest-X-ray-Leaderboard-results](https://huggingface.co/datasets/tysirai/Chest-X-ray-Leaderboard-results)
(CC BY 4.0; first snapshot `2026.1`: six models; `2026.2` adds `RAD-DINO-NIH-CXR@v2`, a
linear probe on RAD-DINO, with `test_overlap`; from `2026.3` the intervals resample whole
patients, the `cluster` of the NIH ChestX-ray14 card; `2026.4` adds three linear probes fitted
on the official train_val split, and the rows with `test_overlap` are not ranked). It is
published with:

```bash
python scripts/publish_space.py --folder boards/spaces/cxr --space tysirai/Chest-X-ray-Leaderboard
```

A Space can show several boards. Its `config.js` then sets `globalThis.SPACES`, a list of
settings with a `title` each, and `globalThis.SPACE` to the first; the page shows a "Board"
selector that swaps the settings and loads the editions of the chosen board. The address of
the page names the board and the edition shown (`#board=<title>&edition=<name>`, the live
edition is the default), so a view can be linked; the link works on the address of the Space
page itself (`https://<space>.static.hf.space/`). The histopathology
Space, from [boards/spaces/histo/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/histo),
shows the two single-label boards (Section 4, item 11): `histo-crc` on `histo/crc@v1`
(CRC-VAL-HE-7K, ranked by balanced accuracy) and `histo-pcam` on `histo/pcam@v1`
(PatchCamelyon, ranked by accuracy). The Space is
[tysirai/Histopathology-Leaderboard](https://huggingface.co/spaces/tysirai/Histopathology-Leaderboard),
with the results in
[tysirai/Histopathology-CRC-Leaderboard-results](https://huggingface.co/datasets/tysirai/Histopathology-CRC-Leaderboard-results)
and
[tysirai/Histopathology-PCam-Leaderboard-results](https://huggingface.co/datasets/tysirai/Histopathology-PCam-Leaderboard-results)
(CC BY 4.0; first snapshot `2026.1`: four models on each board; `2026.2` adds the probes of
the five gated encoders; from `2026.3` of the PCam board the intervals resample whole slides). It is published with:

```bash
python scripts/publish_space.py --folder boards/spaces/histo --space tysirai/Histopathology-Leaderboard
```

The retina Space, from [boards/spaces/retina/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/retina),
shows four single-protocol boards of the linear probes of the retina pack: `retina-idrid` on
`retina/idrid-dr@v1` and `retina-idrid-dme` on `retina/idrid-dme@v1` (IDRiD, ranked by quadratic
weighted kappa), `retina-rfmid` on `retina/rfmid@v1` (RFMiD, 28 labels, ranked by the mean AUROC)
and `retina-rfmid-risk` on `retina/rfmid-risk@v1` (ranked by AUROC). A probe answers one protocol,
so each target has its own board. The Space is published as `tysirai/Retina-Leaderboard` (first snapshot `2026.1`; from `2026.2` the RFMiD
boards show FLAIR and UrFound without a rank, since they were pretrained on RFMiD; the newest one
of each board, `2026.3` or `2026.2` for `retina-idrid-dme`, has the input size of each encoder),
with the results in `tysirai/Retina-IDRiD-DR-Leaderboard-results`,
`tysirai/Retina-IDRiD-DME-Leaderboard-results`, `tysirai/Retina-RFMiD-Leaderboard-results` and
`tysirai/Retina-RFMiD-Risk-Leaderboard-results`, with:

```bash
python scripts/publish_space.py --folder boards/spaces/retina --space tysirai/Retina-Leaderboard
```

The brain Space, from [boards/spaces/brain/](https://github.com/tysirai/tysirai/tree/main/boards/spaces/brain),
shows the board `brain-figshare` on `brain/figshare@v1` (the tumor type of fold 1 of Figshare,
ranked by balanced accuracy; the intervals resample whole patients). It is published as
`tysirai/Brain-Leaderboard`, with the results in `tysirai/Brain-Figshare-Leaderboard-results`.
It also shows `brain-figshare-5fold`, the mean over the five folds with one model per fold
(Section 1; results in `tysirai/Brain-Figshare-5fold-Leaderboard-results`), and the external test
`brain-bdneuro`:

```bash
python scripts/publish_space.py --folder boards/spaces/brain --space tysirai/Brain-Leaderboard
```

## 6. Release check

Before a release, the board is built again with the new version, from the same runs, and
compared with the published board:

```bash
python scripts/release_check.py catalog/boards/str.yaml --runs RUNS [--revision main | --published DIR]
```

For every model, the run, the primary value, the averages, the group averages and the scores of
every dataset must be the same, and so must the interval and the rank group, which every row has unless
the published board is of schema `board-results/1`. The groups of a board published with an earlier
rule (Section 4, item 13) are not compared, and a note says so. The script lists
every difference and exits with 1 when there is one. The published board is read from its
results dataset (`--revision`, default `main`) or from a folder (`--published`).

## 7. Results on the model cards

After a snapshot is published, the scores of its rows are written into the `model-index` of
the model cards on Hugging Face, so that the model pages show them:

```bash
python scripts/board_cards.py tysirai/STR-Leaderboard-results --snapshot 2026.2 [--apply]
```

The board is read from the results dataset at the snapshot tag. Each model gets one result per
dataset and metric (2 decimals: an error metric such as MAE in its unit, any other metric in
percent) and the board average, citing the snapshot and the run; a board on several protocols
gives the results of every protocol, each citing its own run, and an average named after the
board. The values come from `results.jsonl`, never from hand. Without `--apply` the script lists
the READMEs that would change; every changed README passes the Hub's metadata check first. Only
the README at the head of the model repository changes, in a commit whose parent is the head
the script read: the tags, and so the published versions, stay the same, and a concurrent
commit makes the upload fail. A model is skipped when its head is not the version on the
board, when the manifest of its head differs from the one of the version tag, when that tag is
not the revision the runs of its row read (`revision`), or when a file at the head does not
have the SHA-256 its manifest records. A board built from another host, a
filesystem mirror for example, records no revision; its results are written only after the
board is built from Hugging Face.
