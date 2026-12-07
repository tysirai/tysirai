# Contributing

## Workflow

1. Every change starts from an issue. Pick one, or open one with the issue forms.
2. Create a branch named `<issue>-<short-name>`, for example `6-graph-schema`.
3. One pull request closes one issue (`Closes #<issue>` in the description) and contains nothing unrelated.
4. `main` accepts pull requests only. A pull request is merged when CI is green and every review thread is resolved.
5. Every pull request is reviewed by CodeRabbit against [REVIEW.md](REVIEW.md) and by the code owner.

## Setup

```bash
git submodule update --init   # catalog/, if the clone was made without --recurse-submodules
uv sync --extra dev --extra vision
uv run pre-commit install
```

`uv sync` installs the CPU wheels of torch and torchvision (`[tool.uv.sources]` in
`pyproject.toml`), as CI does. On a Linux machine with an NVIDIA GPU, replace them with the
PyPI wheels, which are built with CUDA on Linux, and do not let uv sync the environment again:

```bash
uv sync --extra dev --extra vision
uv pip install --no-sources --reinstall-package torch --reinstall-package torchvision -e ".[dev,vision]"
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Give the same extras as to `uv sync`. Then use `uv run --no-sync` (or set `UV_NO_SYNC=1`), or
the programs in `.venv/bin`: `uv run` without it puts the CPU wheels back, and so does
`uv sync`, even with `UV_NO_SYNC=1`; after a `uv sync`, run the `uv pip install` line again. On
Windows, the PyPI wheels of torch are CPU builds: install torch and torchvision alone from the
CUDA index given by the install selector of pytorch.org, with `uv pip install
--reinstall-package torch --reinstall-package torchvision torch torchvision --index-url <index>`.

`catalog/` is a submodule: the core catalog, [tysirai/catalog](https://github.com/tysirai/catalog),
at a pinned commit. The tests read it. A change of a card, protocol, board or model configuration
is a pull request to that repository; a pull request here then moves the submodule to the new
commit (`git -C catalog pull origin main`, then commit `catalog`).

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

CI runs `pytest` on Linux and Windows with Python 3.11 and 3.13, and runs `ruff`, `mypy` and the pre-commit hooks once, on Linux with Python 3.13.

## Rules

1. **Existing libraries first.** Our code is a thin adapter over a maintained package whenever one exists. A pull request that adds our own implementation says why no package does the job.
2. **Tests.** New behavior comes with tests. Tests that need datasets or GPUs are marked and do not run in public CI.
3. **Versions are frozen.** A released node type (`cls.LinearHead@1`) or file format never changes behavior; a change is a new version, with a migration for files.
4. **Documents.** Plain and short, no em dashes, no invented facts or citations.
5. **Commits.** Short imperative subject line. No `Co-Authored-By` or "Generated with" lines.

## Labels

| Label | Use |
|---|---|
| `type: feature`, `type: bug`, `type: chore`, `type: docs`, `type: release` | what kind of change an issue is |
| `area: core`, `area: cli`, `area: ci`, `area: packaging` | which part of the code it touches |
| `good first issue` | small and well defined |

Every issue has one `type:` label and at least one `area:` label when it touches code. Issues of a release belong to its milestone.
