# Environment variables

TysirAI reads eight environment variables. Each one replaces a default or a setting of
`config.yaml`; none is needed for a normal use.

| Variable | What it sets | Default | Page |
|---|---|---|---|
| `TYSIRAI_HOME` | The TysirAI folder: `config.yaml`, the run store and the other local state. | `~/.tysirai` | [Datasets](../guides/data.md) |
| `TYSIRAI_CACHE` | The folder for fetched items: models, datasets, cached prefixes and features. | The user cache folder of the platform | [Using a published model](../start/using-models.md) |
| `TYSIRAI_RUNS` | The run store. | `<TYSIRAI_HOME>/runs` | [Evaluation](../guides/evaluation.md) |
| `TYSIRAI_CATALOG` | The catalog in use; it replaces `catalog` of `config.yaml`. A Hub repository (`tysirai/catalog@v4`) or a local folder (`file:///path/to/catalog`). | `tysirai/catalog` at the version the release was built for (`tysirai catalog status` shows it) | [Datasets](../guides/data.md) |
| `TYSIRAI_PUBLISHERS` | The organizations that `hf://` addresses and models of other libraries may come from, separated by commas (`tysirai,my-lab`); it replaces `publishers` of `config.yaml`. | any organization | [Datasets](../guides/data.md) |
| `TYSIRAI_WEIGHTS` | Folders with copies of weights that a graph reads from another repository, separated as in `PATH`; it replaces `weights` of `config.yaml`. | none | [Datasets](../guides/data.md) |
| `TYSIRAI_LITERATURE` | The version of the literature tables (`tysirai/literature` for the latest), or an address that is read at each call and has no version: the site (`https://tysirai.com/literature`) or a local build (`file:///path/to/build`). | the version of the release, `tysirai/literature@v3` | [MCP server](../guides/mcp.md) |
| `TYSIRAI_MLFLOW_EXPERIMENT` | The MLflow experiment of training runs. | `tysirai` | [Training](../guides/training.md) |

The variables of the libraries below TysirAI keep their meaning, for example `HF_TOKEN`,
`HF_HOME` and `HF_HUB_OFFLINE` for the Hugging Face Hub, and `MLFLOW_TRACKING_URI` for MLflow.
Public models and the catalog are read without a token, but the Hub limits requests without one
and can then answer as if the repository did not exist. A token raises that limit (`HF_TOKEN`, a
read token is enough).
