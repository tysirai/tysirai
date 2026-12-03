# Leaderboards

A board is built from runs by a versioned specification; it is never edited. Every row is a
published model at a pinned version, evaluated by TysirAI on the board's protocol (see
[Evaluation and runs](evaluation.md)).

```bash
tysirai leaderboard build boards/str.yaml --out board/
tysirai leaderboard build boards/str.yaml --out board/ --runs /path/to/runs --runs /other/runs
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
models:
  - tysirai/CRNN-STR@v1
  - tysirai/DAN-STR@v1
```

| Field | Content |
|---|---|
| `board` | Schema version, `board/1`. |
| `name`, `title` | Short name (lowercase letters, digits, `-`, `_`) and title. |
| `protocol` | The protocol with its version. |
| `primary` | The metric that ranks the rows, and its aggregation. `mean_over_datasets`: the unweighted mean over the datasets of the averaged groups of the protocol. |
| `models` | Published models, each pinned to a version tag (`org/name@v1`), without repeats (ignoring case). |

The STR board is [boards/str.yaml](../boards/str.yaml): the 10 STR models on
`str/benchmark@v1`, ranked by the mean word accuracy over the 17 averaged datasets
(`incomplete-ori` is reported but not averaged).

## 2. Which run makes a row

For each model, the build reads the run stores (`--runs`, repeatable; default: the run store,
`TYSIRAI_RUNS`) and takes a run that:

1. was made with that model version: the run records the name and the SHA-256 of every file of
   the model, which must be the files the host publishes for that version;
2. follows the board's protocol: the same name, version and content (hash);
3. covers every sample (no `--limit`), and is complete (its files match its record).

When several runs qualify, the run made with the newest TysirAI version is taken, then the one
finished last (a run found in several stores is compared copy by copy; the run id and its files
break ties, so the choice does not depend on the order of `--runs`). When a model has no such
run, the build fails and lists, for every model, why (no run, runs of other protocols, limited
runs, runs of other files). A run folder that cannot
be read is reported and skipped.

## 3. Output

```
<out>/board.json                                    the specification, the protocol and
                                                    its hash, the averaged datasets
<out>/results.jsonl                                 one row per model, ranked
<out>/predictions/<org>/<name>/<version>/<dataset>.jsonl   sample_id, prediction
```

A row of `results.jsonl` holds: `rank`, `model`, `version`, `run` (the run id), `tysirai` (the
version that made the run), `revision` (the host revision of the model), `primary`, `average`
(each metric over the averaged datasets), `groups` (the group averages of the protocol),
`datasets` (per dataset: `n` and each metric), `complexity` (parameters, bytes of the weights,
FLOPs and the counter that measured them), and from the model card: `task`, `paper`, `arxiv`,
`year`, `code` and `licenses`. `arxiv` and `year` are read from the free-text `paper` of the
card (`null` when absent).

The predictions have no label: the labels belong to the datasets, and no STR dataset clearly
allows their redistribution (see [STR dataset licenses](str-dataset-licenses.md)). Anyone with
a local copy can score them against its labels.

The files hold no time, path or machine name, and are written in a fixed order: building
twice from the same runs gives the same files. `--out` must be a new folder, an empty one, or
an earlier build, which is replaced under a lock (the earlier build is kept until the new one
is in place); any other folder is left as it is.
