# Agents

Read [CONTRIBUTING.md](CONTRIBUTING.md) first: its workflow, setup, checks and rules apply to
agents too. This file adds what is easy to miss.

## Layout

1. `src/tysirai/core/`: graph schema, node registry, executor. It imports nothing else from
   `tysirai`.
2. `src/tysirai/nodes/`, `data/`, `eval/`, `train/`, `runtime/`, `models/`, `catalog/`,
   `hosts/`, `runs/`, `vlm/`: built on the core.
3. `src/tysirai/packs/<pack>/`: one folder per domain pack.
4. `catalog/`: a submodule ([tysirai/catalog](https://github.com/tysirai/catalog)). Cards,
   protocols and boards change there, not here.
5. `tests/unit/`: fast tests without datasets. A few download a small pinned model from the Hub
   and skip when there is no network. Tests marked `network` need `TYSIRAI_HF_TEST=1` and a
   Hugging Face token; `.github/workflows/network.yml` runs the read-only ones each week.

## Before a pull request

With the GPU setup of CONTRIBUTING.md, use `uv run --no-sync` (or set `UV_NO_SYNC=1`), or
`uv run` puts the CPU wheels of torch back. The docs build runs in its own environment
(`--isolated`) and leaves `.venv` as it is; it runs without `UV_NO_SYNC`, which would stop
uv from installing the docs tools there.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest tests/unit
env -u UV_NO_SYNC uv run --isolated --only-group docs zensical build --strict   # docs/
```

## Rules that are easy to miss

1. A released node type (`name@1`) or file format never changes behavior. A change is
   `name@2`, with a migration for files.
2. Prefer a maintained package over our own code. A pull request that adds our own
   implementation says why no package does the job.
3. Fixtures are synthetic. Never add real dataset samples, faces or recordings to the
   repository.
4. Never write local paths, host names or credentials into code, tests, logs or docs.
5. Do not edit `CHANGELOG.md` in a feature pull request: the release pull request writes it.
6. Stage files by name. The `catalog` submodule pointer must not be committed by accident.
7. Keep the [TysirAI roadmap](https://github.com/orgs/tysirai/projects/1) project aligned with
   the issues (maintainers and their agents; the project is edited with an org account). Every
   issue of this repository is an item of the project, added when it is opened. Its Status
   follows the work: Todo, In progress (a branch or a running job), In review (a pull request
   is open), On hold (`needs a user`, or parked), Done (closed); when several apply, the later
   one in this list wins. Change the Status in the step that changes the work, for example
   `gh project item-add 1 --owner tysirai --url ISSUE_URL` when opening an issue. Before a
   status report or a release, compare the project with the issues and their pull requests,
   and fix what differs: issues opened by others that are missing, and stale statuses.
