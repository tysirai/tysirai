# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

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
