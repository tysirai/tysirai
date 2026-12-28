# GitHub Action

The repository is also a GitHub Action: a workflow can evaluate a model on a TysirAI protocol with the code of a pinned TysirAI version, and get the metrics as outputs and as a table in the summary of the job. Model authors can use it to check a port before asking for it ([request a model](https://github.com/tysirai/tysirai/issues/new?template=request-model.yml)). It runs on the runners of GitHub, free for public repositories.

```yaml
jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: tysirai/tysirai@v0.1.8
        id: tysirai
        with:
          model: file://./my-model        # or a published model, tysirai/CRNN-STR@v1
          protocol: str/benchmark@v1
          data: ./copies                  # your copies of the datasets of the protocol
          datasets: IIIT5K,SVT
      - run: cat "${{ steps.tysirai.outputs.results }}"
```

## 1. Inputs

| Input | Default | Meaning |
|---|---|---|
| `model` | (required) | a model name (`tysirai/CRNN-STR@v1`) or a model folder (`file://path`) |
| `protocol` | (required) | a protocol name, for example `str/benchmark@v1` |
| `data` | none | folders that hold copies of the datasets, one per line; each is scanned (`tysirai data scan`) before the run |
| `datasets` | all | only these datasets of the protocol, comma-separated |
| `limit` | all | only the first N samples of each dataset, for a quick check |
| `set` | none | node arguments to change, `NODE.ARG=VALUE`, one per line |
| `extras` | `data,vision,text` | extras of the `tysirai` package to install |
| `device` | `cpu` | `cpu`, `cuda`, ...; on `cpu` the CPU wheels of torch are installed, else those of PyPI (CUDA on Linux) |
| `batch-size` | `64` | samples per batch |
| `trust-code` | `false` | allow code named by the graph |
| `python-version` | `3.12` | the Python version of the run |

## 2. Outputs

1. `run-id`: the id of the run.
2. `results`: the path of the JSON file of `tysirai evaluate --json` (the metrics of each dataset and their averages).

The summary of the job also shows the averages as a table.

## 3. Notes

1. TysirAI does not host datasets: the workflow brings its own copies (downloaded in a step, or from a cache) and the scan checks them against the dataset cards.
2. The action installs TysirAI from the version it is pinned to (`@v0.1.8`), not from PyPI, so the code is the one of that tag.
3. The inputs reach the scripts of the action only through environment variables, never as shell text.
4. Boards are not filled by this action: every row of a TysirAI board is run by the project ([leaderboards](../reference/leaderboards.md)).
