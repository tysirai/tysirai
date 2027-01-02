# Command line

`tysirai --help` lists the commands, and `tysirai <command> --help` gives the options of one
command. Exit codes: 0 success, 1 invalid graph or model, 2 usage error.

## 1. Graphs and models

| Command | What it does | Page |
|---|---|---|
| `tysirai validate GRAPH` | Validate a graph file, or a stack of components, without loading any weights; `--shape NAME=3x32x100` also tries each node of a graph on inputs of these sizes. | [Quickstart](../start/quickstart.md) |
| `tysirai describe PATH` | List the public inputs, outputs and parameters of a saved model folder or a graph file. | [Quickstart](../start/quickstart.md) |
| `tysirai render GRAPH` | Render a graph as Graphviz DOT, Mermaid, or an image (needs Graphviz). | [Quickstart](../start/quickstart.md) |
| `tysirai run PIPELINE` | Run a pipeline file: its video source, its graph and its sinks (log, video, window); `--stream` for live mode; `--place NAME=DEVICE`; `--do "COMMAND"` before the start. | [Pipelines](../guides/pipelines.md) |
| `tysirai doctor [STACK]` | Check the machine and a stack before a run (device, packages, weights, a dry run with the time per node, input and output); print a fix for each problem. Without a stack, the machine and the versions only, for a bug report. | [Pipelines](../guides/pipelines.md) |
| `tysirai models get NAME` | Download a model into the local cache; print its folder and resolved version (the commit, for a model of another library). | [Using a published model](../start/using-models.md) |
| `tysirai models save NAME FOLDER` | Save a model as a TysirAI folder; for a model of `transformers` or `timm`, with a draft card. `--full` puts the weights into the folder, `--task`. | [Using a published model](../start/using-models.md) |
| `tysirai models check NAME` | Run a model on its fidelity set; exit with 1 and list the outputs that differ. | [Fidelity sets](fidelity.md) |
| `tysirai export NAME` | Export the network of a model to ONNX or TensorFlow Lite (`--to tflite`) and check it on the fidelity set; `--precision fp16` or `int8` for a smaller ONNX file (needs the `onnx` or `tflite` extra). `--to layers` writes the [list of every operation](layers.md), `--blocks` also the outputs after each block. | [Exporting a model](../guides/export.md) |
| `tysirai models rebuild NAME --original FILE` | Make the weights of a rebuild model from its original files. | [Rebuild repositories](../guides/rebuild.md) |

## 2. Data, evaluation and training

| Command | What it does | Page |
|---|---|---|
| `tysirai search WORDS` | Find models, datasets, protocols and boards in the catalogs; `--kind`, `--license`. | [Datasets](../guides/data.md) |
| `tysirai literature [TOPIC]` | Show the results that papers report on a topic, not run here; without a topic, the list of topics. `--dataset`, `--metric`, `--year`, `--status`, `--query`, `--limit`. The tables are a fixed version, named in the output, downloaded once and checked; `TYSIRAI_LITERATURE=tysirai/literature` reads the latest. | [Literature tables](https://tysirai.com/literature/) |
| `tysirai data scan FOLDERS` | Recognize local copies of the catalog datasets, check their files, record them; `--verify` hashes every file again, and `--protocol age@v2` checks only the files that a protocol of a `dataset-card/3` card needs. | [Datasets](../guides/data.md) |
| `tysirai data overlap A:SPLIT B:SPLIT --out FILE` | Search the images of one split in another by content and write the pairs found; `--control`, `--max-distance`. | [Datasets](../guides/data.md) |
| `tysirai data audit NAME` | Report what can make a result on a dataset wrong: identical images in train and test, or with other labels or persons, persons in several splits, missing labels. `--with OTHER` also searches the images in another dataset. Changes nothing. | [Datasets](../guides/data.md) |
| `tysirai data download NAME --to FOLDER` | Show the archives of a dataset that are missing, their size and the license; `--yes` downloads them and checks them against the card. `--alternative` takes data that the card names from somebody other than the authors, `--only 'wiki*'` only the archives of this name. A second call continues after a stop. NAME can be a card folder (`file://PATH`). | [Dataset cards](dataset-cards.md) |
| `tysirai data extract NAME --from DOWNLOAD` | Show what the archives give in the folder tree of the card (`files.yaml`); `--yes` writes it, into `--to FOLDER` or beside the archives. `--alternative` takes the archives of an alternative, `--only` those of one name. No file is replaced or deleted. | [Dataset cards](dataset-cards.md) |
| `tysirai data make NAME --from DOWNLOAD --out FOLDER` | Write a dataset from its official files, when its card has a maker, check the result and record it. | [Dataset cards](dataset-cards.md) |
| `tysirai data init PATH --name ORG/NAME` | Make a dataset from a folder or file of images, audio or tables: parquet files and a draft card. PATH can be `hf://datasets/user/name`, and `--subset` one of its configurations. `--inputs`, `--task`, `--version`, `--to FOLDER`. | [Open, divide and share](../guides/your-dataset.md) |
| `tysirai data folds NAME --name FOLDS` | Divide a dataset by a rule (`--kind kfold`, `holdout`, `leave_one_out`) and save the folds for protocols; `--folds`, `--test`, `--repeats`, `--group`, `--stratify`, `--val`, `--seed`, `--split`. | [Open, divide and share](../guides/your-dataset.md) |
| `tysirai data publish NAME` | Publish the card of a dataset, its protocols and its folds to Hugging Face, private unless `--public`; `--files` adds the data, `--to FOLDER` is a folder in place of Hugging Face. | [Open, divide and share](../guides/your-dataset.md) |
| `tysirai data list` | List the datasets of the catalogs, their terms, and the splits available locally. | [Datasets](../guides/data.md) |
| `tysirai data prepare NAME --field FIELD` | Make a field that the `protocols.yaml` of the dataset makes from another one, such as `face`, for every sample, and keep it in the cache folder. A second call makes only what is missing. | [Dataset cards](dataset-cards.md) |
| `tysirai protocol check NAME` | Show what a protocol gives, `my.yaml` or `org/dataset/age@v2`: the fields of a sample, the sets with their sizes, and what an evaluation still needs. `--trust-code` allows the functions of Python files that it names. | [Dataset cards](dataset-cards.md) |
| `tysirai protocol export NAME --out FILE.zip [--yes]` | Write a protocol of a `protocols.yaml`, its card, its benchmark and its lists into one zip file, without data and code. Without `--yes`, only show what would be in it. | [Dataset cards](dataset-cards.md) |
| `tysirai protocol import FILE.zip` | Read such a file into `<TYSIRAI_HOME>/protocols/`. No catalog is changed. | [Dataset cards](dataset-cards.md) |
| `tysirai data show NAME` | Show one dataset: its fields, splits and protocols, what the last scan found on this computer, and how to get what is missing. Reads no file of the data. | [Datasets](../guides/data.md) |
| `tysirai catalog status` | Show the catalog setting, the version in use and the latest version. | [Datasets](../guides/data.md) |
| `tysirai catalog refresh` | Fetch the latest version of the catalog (or the pinned one) and use it. | [Datasets](../guides/data.md) |
| `tysirai evaluate MODEL --protocol P` | Evaluate a model on a protocol; the run is written to the run store, or reused. `--shard I/N` makes one shard of the run, for one GPU each. `--check` only checks that the evaluation can run. `--samples FOLDER` scores the samples of `tysirai sample` on a generation protocol. A protocol file whose target has several labels gives one run per label. `--task` is for a model of `transformers` or `timm` that can do more than one thing, and `--classes FILE.yaml` or `--classes same-order` for one whose classes have other names than those of the protocol, or none. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai sample MODEL --n N --out FOLDER` | Draw N samples from a generative model, one seed per sample; `--first-seed`, `--solver`, `--steps`, `--condition y=7`, `--guidance`, `--resume`, `--shard I/N`; `--backend` is the build of a model with several. | [Training](../guides/training.md) |
| `tysirai benchmark-latency MODEL` | Time a model on a text or image classification protocol, `--batch-size` images per call; print its latency, throughput and peak memory as JSON. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai runs list` | List the runs of the run store; `--dataset`, `--model` and `--protocol` keep those that used a name, with or without its version, and `--outdated` those with a dataset card that changed since. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai runs score RUN METRIC...` | Score a stored run again from its predictions with other metrics of its protocol family, such as `ece` and `brier`, and print JSON; the model does not run. | [Metrics](metrics.md) |
| `tysirai compare RUN RUN...` | Compare runs of one protocol by pairs: the difference, its paired bootstrap interval, the p-value with Holm's correction and, for right or wrong metrics, McNemar's test; the versions and settings that differ between the runs; JSON, and a LaTeX table with `--latex`. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai score FILE --protocol P` | Score a prediction file made outside TysirAI on a single-label or text protocol, with the labels of the local copies; the run never ranks on a board. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai runs combine RUN RUN...` | Combine runs of one protocol into an ensemble: the mean of their probabilities or numbers per sample, scored as a run of its own and compared with its best member; `--weights 1,1,2`, `--name`, `--missing others`, `--json`. The run never ranks on a board. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai runs folds RUN RUN...` | Join the runs of a cross-validation where each fold has its own model: the mean and the standard deviation over the folds, or the pooled score. Every fold is needed. | [Open, divide and share](../guides/your-dataset.md) |
| `tysirai runs merge STORE` | Copy the complete runs of another store into this one, and the finished shard files of its runs in shards; report conflicts. | [Evaluation and runs](../guides/evaluation.md) |
| `tysirai runs show RUN` | Open the samples of a run, with labels, predictions and per-sample values, in the FiftyOne app; `--compare RUN2`, `--remote`. | [Prediction explorer](../guides/explorer.md) |
| `tysirai train RECIPE --out DIR` | Train the model of a recipe (needs the `train` extra). `--track mlflow` also logs the curves to MLflow (the `mlflow` extra); `--set FIELD=VALUE` changes a field of a `recipe/1` recipe for this run; `--workers N` reads the images in N processes; `--check` only checks that the training can run; `--overfit N` and `--detect-anomaly` test a recipe and write no model. | [Training](../guides/training.md) |
| `tysirai evaluate-suite MODEL SUITE` | Evaluate a model on every protocol of a suite and average the scores; `--device`, `--batch-size`, `--limit`. | [Open, divide and share](../guides/your-dataset.md) |
| `tysirai evaluate-checkpoints RUN --protocol P` | Evaluate the checkpoints of a training folder on a validation split, one row per checkpoint; a second call evaluates only the new ones. `--every N`, `--allow-test`. | [Training](../guides/training.md), Section 3.4 |
| `tysirai sweep FILE --out DIR` | Train every combination of values of a sweep file (`sweep/1`), or a random sample of them, one process per configuration; complete ones are skipped, `--device` (repeatable) runs one per device. With `select`, the configurations are ranked; `--out DIR --show`, without the file, prints the last result again. | [Training](../guides/training.md), Section 3.3 |
| `tysirai leaderboard build SPEC --out DIR` | Build a board: check one run per model, write the results and the predictions. | [Leaderboards](leaderboards.md) |
| `tysirai report SPEC --out DIR` | Write the LaTeX tables of a paper from its runs. | [Paper tables](report.md) |

## 3. Agents

| Command | What it does | Page |
|---|---|---|
| `tysirai mcp --root DIR` | Start the MCP server: catalogs, models and literature as tools (needs the `mcp` extra). | [MCP server](../guides/mcp.md) |
| `tysirai api` | Serve the HTTP API of the service functions; every call needs the token of `<home>/api-PORT.token` (needs the `api` extra). `--port`, `--host`. | [Page and HTTP API](../guides/ui.md) |
| `tysirai ui` | Open the page of the catalogs, boards, runs, datasets and literature in the browser; starts the API when it does not run. `--port`, `--remote`. | [Page and HTTP API](../guides/ui.md) |
