# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [0.0.2] - 2026-12-03

Hosts, model cards and the first published models: 10 scene text recognition (STR) models load by name from Hugging Face.

### Added

- Hosts: `Store` and `Publisher` interfaces, logical names (`org/name@v1`, `@latest`), frozen versions, and a `manifest.json` with the SHA-256 of every file of a version.
- Filesystem host and Hugging Face host; on Hugging Face a version is a git tag, and offline mode (`HF_HUB_OFFLINE=1`) uses the versions already in the cache.
- `tysirai.load` and `tysirai.fetch` by name, through the hosts of `~/.tysirai/config.yaml` (by default a local store, then `huggingface.co/tysirai`), or by address (`hf://org/repo@v1`, `file:///path`). A name without a version gives a warning. `model.provenance` records the host, the revision and the SHA-256 of every file.
- Published graphs may use only registered node types and plain `torch.nn` classes, unless `trust_code=True`.
- Model cards (`tysirai_card.yaml`, `model-card/1`): task, interface generated from the graph, lineage, licenses, files, fidelity set, rebuild section and notes. The Hugging Face `README.md` is generated from the card, with a short usage example.
- Safe reading of pickle checkpoints: scan with `picklescan`, then `torch.load(weights_only=True)` (needs PyTorch 2.6 or newer), with a size limit; conversion to `safetensors`.
- Weight maps (`weight-map/1`: drop, rename, transpose, split, concat, cast) and rebuild repositories, which produce the weights of a model locally from its original checkpoints.
- Fidelity sets: published inputs and expected outputs, checked within the tolerances of the card.
- Command line: `tysirai models get` and `tysirai models check`.
- DTR configuration loader: `from_dtr` converts a DTR `PipelineConfig` to a graph and gives the weight map of its checkpoint.
- STR pack: 26 `str.*` node types ported from DTR (processing, tokenizers, transformations, backbones, sequence models and predictions, including ASTER, DAN, MORAN, SRN and LMIM parts), with outputs equal to DTR.
- Extra `vision`: `torchvision`, `pillow` and `timm`, needed by the STR nodes.
- 10 STR models published on [huggingface.co/tysirai](https://huggingface.co/collections/tysirai/tysirai-str-models-6b109b8f57307b60fc08e4b9), each with its card, license notices and a fidelity set of 16 samples: CRNN, VGG-CTC, VGG-BiLSTM-CTC, ResNet-CTC, TPS-ResNet-BiLSTM-CTC, TPS-ResNet-BiLSTM-Attn, TPS-ResNet-BiLSTM-Attn-CS, MORAN, DAN and ResNet-TEncoder-SRN.
- Documentation: model cards, fidelity sets, rebuild repositories, DTR configurations, STR nodes, converting checkpoints.

### Changed

- Text files of a saved model are written with LF line ends, so their checksums are the same on every system.
- Node types in the `torch` namespace cannot be registered.

## [0.0.1] - 2026-12-02

First installable release.

### Added

- Graph format `graph/1`: `pydantic` models, strict validation with one message per problem, JSON and YAML loading (values must be representable in JSON), JSON Schema in `docs/schema/graph-1.json`.
- Schema migrations applied on load, without rewriting files.
- Port types `Tensor`, `Text` and `Chat` with symbolic shapes, dtypes, semantic tags and units of work.
- `Node` base class and a registry of versioned node types (`cls.LinearHead@1`), with plugins through the `tysirai.nodes` entry point group and plain `torch.nn.Module`s by dotted path.
- Graph binding and validation without weights: ports, types, sizes, units (inherited through nodes that declare none), cycles, tagged outputs; deterministic execution order; rendering to Graphviz DOT, Mermaid and images.
- Reference executor for `module` nodes; only the nodes needed for the outputs are built, and optional outputs are computed only when consumed.
- `GraphModel` with local `save_pretrained` and `from_pretrained`: `config.json` (with resolved node versions), `model.safetensors`, and `tysirai.json` with the SHA-256 of both files, checked before loading; pickle files are never read.
- Command line: `tysirai validate` (`--migrate`, `--json`), `describe`, `render`, `--version`; `describe` builds no node and reads no weight.
- Built-in node `cls.LinearHead@1`.
- Documentation: quickstart and graph format reference; examples in `examples/`.
- CI on Linux and Windows with Python 3.11 and 3.13; release to PyPI with trusted publishing.
