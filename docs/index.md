# TysirAI documentation

TysirAI is a research framework organized in domain packs. One model graph is trained,
evaluated, composed into end-to-end stacks and compared on leaderboards. The packs cover scene
text recognition (STR), age estimation, face detection, chest X-ray, medical visual question
answering, histopathology, retina and brain MRI, with voice, skin lesion segmentation and blink parked;
[Stability](reference/stability.md), Section 5, gives the status of each pack.

## Getting started

- [Installation](start/installation.md): pip, the extras, GPU, from source, where the files are kept.
- [Quickstart](start/quickstart.md): write a graph, validate, run, save and load it.
- [Using a published model](start/using-models.md): load a model by name, run it, evaluate it.

## Guides

- [Datasets: local copies, scan and load](guides/data.md): `tysirai data scan`, `tysirai data list`, `tysirai.load_dataset`.
- [Open, divide and share a dataset](guides/your-dataset.md): `tysirai.open_dataset`, folds, protocols, your own data, Hugging Face, suites.
- [Evaluation and runs](guides/evaluation.md): `tysirai evaluate`, run ids, run folders, `tysirai runs merge`.
- [Prediction explorer](guides/explorer.md): `tysirai runs show`, the samples of a run with labels, predictions and per-sample values in the FiftyOne app.
- [Page and HTTP API](guides/ui.md): `tysirai ui` and `tysirai api`, the catalogs, boards with your local runs, runs, datasets and literature in the browser.
- [Training](guides/training.md): `tysirai train`, recipes, the CTC and cross-entropy losses, checkpoints and exact resume.
- [Image classification](guides/image-classification.md): CIFAR-10 and a timm ResNet-18, from evaluation to training and back.
- [Adding a model](guides/adding-a-model.md): port a model from its original code, with a worked example.
- [Converting checkpoints](guides/converting-checkpoints.md): reading pickle checkpoints safely, conversion to `safetensors`.
- [Rebuild repositories](guides/rebuild.md): weight maps that produce the weights of a model locally from its original checkpoint.
- [DTR configurations](guides/dtr.md): converting DTR `PipelineConfig` files and weights to TysirAI.
- [VLMs](guides/vlm.md): vision-language models as graphs: chat and question prompts, generation through `transformers`, and the parsers of the STR, age and medical VQA packs.
- [MCP server](guides/mcp.md): `tysirai mcp`, models and catalogs as tools for agent frameworks.
- [Pipelines](guides/pipelines.md): `tysirai run`, one graph file with a video source, the models and the sinks.
- [Video nodes](guides/video.md): clips of a dataset for a video backbone, and their classification.
- [Exporting a model](guides/export.md): `tysirai export` to ONNX or TensorFlow Lite, checked on the fidelity set.
- [The list of layers](reference/layers.md): `layers.json`, every operation of a network, to build it again in another framework.
- [Your own host](guides/own-host.md): load models from another kind of host, which a package adds.
- [GitHub Action](guides/github-action.md): evaluate a model on a protocol in a GitHub workflow.

## Reference

- [Command line](reference/cli.md): every command, with the page that explains it.
- [The graph format](reference/graph-format.md): every field, input types, node kinds, ports, versions, stacks.
- [Model cards](reference/model-cards.md): `tysirai_card.yaml`, its fields and its checks.
- [Dataset cards](reference/dataset-cards.md): `card.yaml` of a dataset, its fields and its checks; the STR catalog.
- [Benchmarks](reference/benchmarks.md): named, versioned and cited ways of splitting one dataset.
- [Metrics](reference/metrics.md): the metric cards, what each metric computes.
- [Protocols](reference/protocols.md): `protocol/2`, prefix graphs, the text and numeric metrics, `str/benchmark@v1` and the age protocols.
- [Taxonomy](reference/taxonomy.md): `taxonomy.yaml` of a pack, node declarations and the taxonomy record of a model.
- [Leaderboards](reference/leaderboards.md): board specifications, `tysirai leaderboard build`, and the files of a built board.
- [Paper tables](reference/report.md): `tysirai report`, the LaTeX tables of a paper from its runs.
- [Fidelity sets](reference/fidelity.md): published inputs and expected outputs, and `tysirai models check`.
- [Stability](reference/stability.md): the public API from v0.1.0, frozen node types, the zoo test, deprecation and the release checks.
- [Environment variables](reference/environment.md): the `TYSIRAI_*` variables and the library variables that TysirAI reads.
- [Dependencies](reference/dependencies.md): the packages that `pyproject.toml` names and their licenses.
- JSON Schema of [graph/1](schema/graph-1.json) and of the model card, [model-card/3](schema/model-card-3.json) and [model-card/4](schema/model-card-4.json).

## Models and nodes

- [Scene text recognition: guide](packs/str/guide.md): the task, the datasets, using and evaluating a model, an example of results, and training.
- [STR nodes](packs/str/index.md): the `str.*` node types, their ports, arguments, sources and licenses.
- [Face nodes](packs/face/index.md): YuNet detection and 5-point alignment, the prefix of the age protocols.
- [Facial age estimation: guide](packs/age/guide.md): the task, the datasets, using and evaluating a model, an example of results, and the state of training.
- [Age models](packs/age/index.md): MiVOLO v2 as an age node, with its weights loaded from their own repository.
- [Voice](packs/voice/index.md): the `audio` input, speaker embeddings and the kinship heads.
- [Chest X-ray](packs/cxr/index.md): the NIH ChestX-ray14 classifiers, the zero-shot models and RAD-DINO with a linear probe.
- [Medical VQA](packs/medvqa/index.md): vision-language models on VQA-RAD and SLAKE.
- [Histopathology](packs/histo/index.md): Midnight-12k, TIAToolbox, QuiltNet and the probes of the gated pathology encoders.
- [Retina](packs/retina/index.md): FLAIR, RETFound and UrFound as encoders; the IDRiD and RFMiD protocols.
- [Brain MRI](packs/brain/index.md): tumor type on 2D MRI slices; the Figshare brain tumor dataset by patient.
- [Skin lesion segmentation](packs/seg/index.md): binary masks of skin lesions on the ISIC releases of 2016, 2017 and 2018.
- [Eye blink detection](packs/blink/index.md): short video clips of one eye classified as blink or no blink.

## Results

- [STR results](packs/str/results.md): the STR models and the VLMs on `str/benchmark@v1`, complexity, and the differences with DTR.
- [Age results](packs/age/results.md): MiVOLO v2, five VLMs, two classical models and the FairFace age-group model on the age protocols, with published values for comparison.
- [Face detection results](packs/face/results.md): four face detectors on WIDER FACE val, with the published values and the test settings.
- [Chest X-ray results](packs/cxr/results.md): the chest X-ray models on the NIH ChestX-ray14 board, snapshot `2026.4`.
- [Medical VQA results](packs/medvqa/results.md): five VLMs zero-shot on VQA-RAD and SLAKE, snapshot `2026.2`.
- [Histopathology results](packs/histo/results.md): the histopathology models on the CRC (`2026.2`) and PCam (`2026.3`) boards.

## Dataset licenses

- [STR dataset licenses](packs/str/dataset-licenses.md): the terms of the 13 STR datasets, from their official sources.
- [Age dataset licenses](packs/age/dataset-licenses.md): the terms of the age datasets, from their official sources.
- [Chest X-ray dataset licenses](packs/cxr/dataset-licenses.md): the terms of the chest x-ray datasets, from their catalog cards.
- [Medical VQA dataset licenses](packs/medvqa/dataset-licenses.md): the terms of the medical vqa datasets, from their catalog cards.
- [Histopathology dataset licenses](packs/histo/dataset-licenses.md): the terms of the histopathology datasets, from their catalog cards.
- [Retina dataset licenses](packs/retina/dataset-licenses.md): the terms of the retina datasets, from their catalog cards.
- [Brain MRI dataset licenses](packs/brain/dataset-licenses.md): the terms of the brain MRI datasets, from their catalog cards.
- [Skin lesion segmentation dataset licenses](packs/seg/dataset-licenses.md): the terms of the skin lesion segmentation datasets, from their catalog cards.
- [Eye blink dataset licenses](packs/blink/dataset-licenses.md): the terms of the eye blink datasets, from their catalog cards.

The [examples](https://github.com/tysirai/tysirai/tree/main/examples) folder has graphs that the
test suite validates and runs.
