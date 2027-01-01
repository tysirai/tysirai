# Stability

What users of TysirAI can rely on from v0.1.0, and how it may change.

## 1. Public API

The public API is what this section lists. Everything else (other modules, functions whose name starts with `_`, the layout of run folders beyond their documented files) is internal and can change in any release.

1. Python: `tysirai.load`, `tysirai.fetch`, `tysirai.evaluate`, `tysirai.load_dataset`, `tysirai.__version__`, and `tysirai.api.rebuild_model`, with their documented arguments; since 0.1.6, the functions of `tysirai.service` (one per command) with their documented arguments, and `ServiceError`, `UsageError`, `NotFoundError`.
2. Command line: the commands and options of `tysirai --help` (including `--version`) and of its groups (`models`, `data`, `runs`, `catalog`, `leaderboard`).
3. HTTP API, since 0.1.6: the endpoints of `tysirai api` under `/api/`, their arguments and the fields of their answers ([Page and HTTP API](../guides/ui.md)).
4. Files: the graph format `graph/1`, the model card `model-card/3` and `model-card/4`, the dataset card, `protocol/2`, and the board specification, each with its JSON Schema or its documentation.

`tests/unit/stability.json` lists the Python names and the service functions with their arguments, the commands with their options, and the HTTP endpoints with their arguments. `tests/unit/test_stability.py` compares them with the installed package, so a removal or a rename fails CI. Additions do not; they are written into the file with `TYSIRAI_STABILITY_UPDATE=1 pytest tests/unit/test_stability.py`.

## 2. Published models

1. **A released node type is frozen.** `str.CTCTokenizer@1` gives the same outputs in every release; a change of behavior is a new version (`@2`), and the old version stays.
2. **A file format change comes with a migration.** An old graph file is migrated when it is read, and `tysirai validate --migrate` prints the migrated document; an old model card is migrated when it is loaded (`ModelCard.load`).
3. **Every published model keeps its outputs.** CI loads each model of the zoo on every pull request and compares its outputs with its fidelity set ([fidelity sets](fidelity.md)). A pull request that changes an output beyond the tolerance of the card is not merged. Two kinds are left out of CI: VLMs, whose weights take several gigabytes and whose fidelity sets were made on a GPU, are checked on the lab GPU server by the release test (Section 4); a `rebuild` model is checked by its users, as its weights are not hosted ([rebuild](../guides/rebuild.md)).
4. **Adapters are outside this contract.** A model loaded through a foreign library (a `transformers` VLM, a `timm` backbone) depends on the version of that library; its outputs are checked against its fidelity set like any other model, but a new version of the library can change them.

## 3. Deprecation

1. A public name, argument, command or option that is to be removed is first deprecated: it keeps working and gives a `DeprecationWarning` (Python) or a warning on standard error (command line) that names its replacement.
2. It is removed at the earliest one minor release later (deprecated in 0.1.x, removed in 0.2.0 or later).
3. Both steps are listed in `CHANGELOG.md`.

Before v0.1.0, releases 0.0.x made no such promise.

## 4. Before a release

1. The unit tests and the zoo test pass on the release commit.
2. The release test: the lab server evaluates every board model again on its reference datasets and compares the metrics with its card and with the current board snapshot. Board numbers come from CUDA runs.
3. `CHANGELOG.md` lists every deprecation and removal of the release.
4. The documentation site is built from the release commit (`uv run --group docs zensical build`) and published at [tysirai.com/docs](https://tysirai.com/docs/) by the pull request that updates the website for the release.

## 5. Packs

Every pack has a status. A **maintained** pack is checked again after every breaking change of the framework. An **archived** pack is frozen at its last version: it stays installable and gets no fixes. A **parked** pack waits on someone outside the project; its code on `main` is tested like the rest, and its missing parts (models, results, board) come when the blocker is cleared.

| Pack | Status | Blocker |
|---|---|---|
| `str` | maintained | |
| `age` | maintained | |
| `face` | maintained | |
| `cxr` | maintained | |
| `medvqa` | maintained | |
| `histo` | maintained | |
| `retina` | maintained | |
| `brain` | maintained | |
| `voice` | parked | the kinship results wait for the paper |
| `seg` | parked | the ISIC segmentation models wait for their authors |
| `blink` | parked | the dataset terms: HUST-LBEW is gated and for research only, Epan-EyeBlink2 is CC BY-NC 4.0 (#373) |

A pack is archived only by a decision of the maintainer, listed in `CHANGELOG.md`.

## 6. Training on several GPUs and machines

1. Supported in 0.1.x: data parallel training (DDP) on the GPUs of one machine, and FSDP2 sharding on them, under `accelerate launch` ([training](../guides/training.md), Section 3.1). The checkpoints and the model have the same format whatever the launch.
2. Checked, not supported: several machines. The only check runs two accelerate nodes on one machine, which gave the same steps as two processes on one machine; runs on separate hosts are untested.
3. Not supported: a resume on separate hosts without a run folder shared by all of them, a resume of a DDP run under FSDP2 or the reverse, FSDP2 on CPUs, and DeepSpeed, tensor or pipeline parallelism.

## 7. Version 1.0

Version 1.0 freezes four contracts, under the rules of Sections 2 and 3:

1. the graph format `graph/1`;
2. the dataset card and the model card;
3. the protocol and the run folder, so that the results of old runs stay comparable;
4. the public API of Section 1, extended to `tysirai.build` and `tysirai.train`, and the command line.

Packs, published models and boards have versions of their own and are not part of this promise. Neither are the deployment features (`tysirai export`, the `stream` and `serve` modes), which can change in any minor release until they have users who depend on them.
