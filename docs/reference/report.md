# Paper tables

`tysirai report` writes the LaTeX tables of a paper from its runs, by a specification that is kept with the paper. The same runs and specification give the same files.

```bash
tysirai report paper/tables.yaml --out paper/tables/
tysirai report paper/tables.yaml --out paper/tables/ --runs /path/to/runs --runs /other/runs
```

## 1. Specification

```yaml
report: report/1
protocol: str/benchmark@v1
published:
  dataset: tysirai/STR-Leaderboard-results
  revision: 0123456789abcdef0123456789abcdef01234567
tables:
  - name: str-main
    metric: word_accuracy
    digits: 2
    columns: [IIIT5K, SVT, {name: classic, label: Classic}, mean]
    models:
      - {name: tysirai/CRNN-STR@v1, label: 'CRNN~\cite{crnn}'}
      - {name: tysirai/Qwen3-VL-8B-STR@v2, label: Qwen3-VL-8B, published: true}
```

| Field | Content |
|---|---|
| `report` | Schema version, `report/1`. |
| `protocol` | The protocol of all tables, with its version. |
| `published` | Only for models with `published: true`: the results of a board on the Hub, at a full commit SHA. |
| `tables[].name` | The file name, without `.tex`. |
| `tables[].metric` | A metric of the protocol. A share is printed in percent. |
| `tables[].digits` | Decimals, 0 to 6 (default 2). |
| `tables[].columns` | A dataset of the protocol, a group (the mean over its datasets), or `mean` (the mean over the datasets of the averaged groups). |
| `tables[].models` | Published models, each pinned to a version, in table order. |

A row or a column is a name, or a mapping with `name` and `label`. A label is LaTeX and is written as it is.

[`docs/packs/str/paper-tables.yaml`](https://github.com/tysirai/tysirai/blob/main/docs/packs/str/paper-tables.yaml) is the specification of the STR study.

## 2. Output

Each file is one `tabular` (package `booktabs`), without caption. Its first lines are comments that name the protocol and the run of each model. In each column the best value is bold and the second best is underlined; the direction comes from the metric card, and values that print the same number get the same mark.

The command replaces its own files. It stops when a file of the same name was not written by it.

## 3. Which numbers enter

1. The run of a model is chosen and checked as for a board ([leaderboards](leaderboards.md)): it must follow the protocol, cover every sample, and use the published model without changed settings.
2. A model without such a run is an error, and nothing is written.
3. A model with `published: true` has no run. Its predictions are read from the board and scored again, with the labels in the runs of the other models, so the report needs at least one model with a run. A missing, repeated or unknown sample id is an error, and so is a score that differs from the one on the board. This works for text predictions only and needs the `report` extra.
4. The files hold no labels.
