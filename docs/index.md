# TysirAI documentation

- [Quickstart](quickstart.md): install, write a graph, validate, run, save and load.
- [The graph format](graph-format.md): every field, input types, node kinds, ports, versions.
- [Model cards](model-cards.md): `tysirai_card.yaml`, its fields and its checks.
- [Dataset cards](dataset-cards.md): `card.yaml` of a dataset, its fields and its checks; the STR catalog.
- [Datasets: local copies, scan and load](data.md): `tysirai data scan`, `tysirai data list`, `tysirai.load_dataset`.
- [Protocols](protocols.md): `protocol/1`, the text metrics, and `str/benchmark@v1`.
- [Evaluation and runs](evaluation.md): `tysirai evaluate`, run ids, run folders, `tysirai runs merge`.
- [STR models: measured results](str-results.md): the 16 STR models and the 7 VLMs on `str/benchmark@v1`, complexity, and the differences with DTR.
- [Leaderboards](leaderboards.md): board specifications, `tysirai leaderboard build`, and the files of a built board.
- [STR dataset licenses](str-dataset-licenses.md): the terms of the 13 STR datasets, from their official sources.
- [Fidelity sets](fidelity.md): published inputs and expected outputs, and `tysirai models check`.
- [Rebuild repositories](rebuild.md): weight maps that produce the weights of a model locally from its original checkpoint.
- [DTR configurations](dtr.md): converting DTR `PipelineConfig` files and weights to TysirAI.
- [VLMs](vlm.md): vision-language models as graphs: chat prompt, generation through `transformers`, and the STR word parser.
- [STR nodes](str-nodes.md): the `str.*` node types ported from DTR, their ports, arguments, sources and licenses.
- [Converting checkpoints](converting-checkpoints.md): reading pickle checkpoints safely, conversion to `safetensors`.
- [JSON Schema of graph/1](schema/graph-1.json).
- [Examples](../examples): graphs that are validated and run by the test suite.
