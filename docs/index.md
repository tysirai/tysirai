# TysirAI documentation

TysirAI is a research framework organized in domain packs. One model graph is trained,
evaluated, composed into end-to-end stacks and compared on leaderboards. The packs cover scene
text recognition (STR), age estimation and face detection.

## Getting started

- [Installation](start/installation.md): pip, the extras, GPU, from source, where the files are kept.
- [Quickstart](start/quickstart.md): write a graph, validate, run, save and load it.
- [Using a published model](start/using-models.md): load a model by name, run it, evaluate it.

## Guides

- [Datasets: local copies, scan and load](guides/data.md): `tysirai data scan`, `tysirai data list`, `tysirai.load_dataset`.
- [Evaluation and runs](guides/evaluation.md): `tysirai evaluate`, run ids, run folders, `tysirai runs merge`.
- [Training](guides/training.md): `tysirai train`, recipes, the CTC and cross-entropy losses, checkpoints and exact resume.
- [Adding a model](guides/adding-a-model.md): port a model from its original code, with a worked example.
- [Converting checkpoints](guides/converting-checkpoints.md): reading pickle checkpoints safely, conversion to `safetensors`.
- [Rebuild repositories](guides/rebuild.md): weight maps that produce the weights of a model locally from its original checkpoint.
- [DTR configurations](guides/dtr.md): converting DTR `PipelineConfig` files and weights to TysirAI.
- [VLMs](guides/vlm.md): vision-language models as graphs: chat and question prompts, generation through `transformers`, and the parsers of the STR, age and medical VQA packs.
- [MCP server](guides/mcp.md): `tysirai mcp`, models and catalogs as tools for agent frameworks.

## Reference

- [Command line](reference/cli.md): every command, with the page that explains it.
- [The graph format](reference/graph-format.md): every field, input types, node kinds, ports, versions, stacks.
- [Model cards](reference/model-cards.md): `tysirai_card.yaml`, its fields and its checks.
- [Dataset cards](reference/dataset-cards.md): `card.yaml` of a dataset, its fields and its checks; the STR catalog.
- [Protocols](reference/protocols.md): `protocol/2`, prefix graphs, the text and numeric metrics, `str/benchmark@v1` and the age protocols.
- [Taxonomy](reference/taxonomy.md): `taxonomy.yaml` of a pack, node declarations and the taxonomy record of a model.
- [Leaderboards](reference/leaderboards.md): board specifications, `tysirai leaderboard build`, and the files of a built board.
- [Fidelity sets](reference/fidelity.md): published inputs and expected outputs, and `tysirai models check`.
- [Stability](reference/stability.md): the public API from v0.1.0, frozen node types, the zoo test, deprecation and the release checks.
- JSON Schema of [graph/1](schema/graph-1.json) and of [model-card/3](schema/model-card-3.json).

## Models and nodes

- [STR nodes](packs/str/index.md): the `str.*` node types, their ports, arguments, sources and licenses.
- [Face nodes](packs/face/index.md): YuNet detection and 5-point alignment, the prefix of the age protocols.
- [Age models](packs/age/index.md): MiVOLO v2 as an age node, with its weights loaded from their own repository.

## Results

- [STR results](packs/str/results.md): the STR models and the VLMs on `str/benchmark@v1`, complexity, and the differences with DTR.
- [Age results](packs/age/results.md): MiVOLO v2, five VLMs and the FairFace age-group model on the age protocols, with published values for comparison.
- [Face detection results](packs/face/results.md): four face detectors on WIDER FACE val, with the published values and the test settings.

## Dataset licenses

- [STR dataset licenses](packs/str/dataset-licenses.md): the terms of the 13 STR datasets, from their official sources.
- [Age dataset licenses](packs/age/dataset-licenses.md): the terms of the age datasets, from their official sources.

The [examples](https://github.com/tysirai/tysirai/tree/main/examples) folder has graphs that the
test suite validates and runs.
