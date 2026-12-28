# Contributing

## Workflow

1. Every change starts from an issue. Pick one, or open one with the issue forms.
2. Create a branch named `<issue>-<short-name>`, for example `6-graph-schema`.
3. One pull request closes one issue (`Closes #<issue>` in the description) and contains nothing unrelated.
4. `main` accepts pull requests only. A pull request is merged when CI is green and every review thread is resolved.
5. Every pull request is reviewed by CodeRabbit and by the code owner.
6. Every commit is signed off (`git commit -s`), see [Sign-off](#sign-off).
7. To add a model, follow [Adding a model](docs/guides/adding-a-model.md); to add a dataset, write its card as [Dataset cards](docs/reference/dataset-cards.md) describes, in the [catalog](https://github.com/tysirai/catalog) repository.

## Sign-off

Contributions are made under the [Developer Certificate of Origin](https://developercertificate.org/) (DCO), version 1.1. By adding the line

```
Signed-off-by: Your Name <your.email@example.com>
```

to a commit, which `git commit -s` does with the name and email of your git configuration, you certify that you wrote the change or have the right to submit it under the license of the project (Apache-2.0). CI fails when a commit of a pull request, merge commits included, has no such line with a name and an email. Pull requests opened by Dependabot are not checked. Bring a branch up to date by rebasing it on `main`, or by merging `main` into it with `git merge --signoff main`. To sign off the commits of a branch afterwards, run `git rebase --signoff main` and push again with `--force-with-lease`; this drops merge commits, so for a branch with merge commits, squash it into one signed commit instead: `git reset --soft $(git merge-base main HEAD)` then `git commit -s`.

## Code owners

`.github/CODEOWNERS` names who reviews which files. The maintainer owns `src/tysirai/core/`, the schemas and everything without another owner. A pack can get its own owner: a contributor who maintains it is given write access to the repository and a line `/src/tysirai/packs/<pack>/ @<user> @Bekhouche` in `CODEOWNERS`, and reviews the pull requests of that pack. The maintainer stays on every pack line, so a pull request by the pack owner is still reviewed by someone else.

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

## Canvas

The Design tab of `tysirai ui` is built from `ui/` (React Flow) into `src/tysirai/ui/design.*`, and the built files are committed, so using or testing TysirAI needs no Node. After a change in `ui/`, or of `examples/stacks/face_age.json`, which the tab holds:

```bash
cd ui
npm ci --ignore-scripts
npm test
npm run build      # commit src/tysirai/ui/design.* with the change
```

CI builds it again and fails if the result differs.

## Rules

1. **Existing libraries first.** Our code is a thin adapter over a maintained package whenever one exists. A pull request that adds our own implementation says why no package does the job.
2. **Tests.** New behavior comes with tests. Tests that need datasets or GPUs are marked and do not run in public CI.
3. **Versions are frozen.** A released node type (`cls.LinearHead@1`) or file format never changes behavior; a change is a new version, with a migration for files.
4. **Commits.** Short imperative subject line.
5. **Changelog.** A feature pull request does not edit `CHANGELOG.md`; its summary is the source of the entry, which the release pull request writes. This avoids conflicts between parallel pull requests.

Coding agents also read [AGENTS.md](AGENTS.md).

## Labels

| Label | Use |
|---|---|
| `type: feature`, `type: bug`, `type: chore`, `type: docs`, `type: release` | what kind of change an issue is |
| `area: core`, `area: cli`, `area: ci`, `area: packaging` | which part of the code it touches |
| `good first issue` | small and well defined |
| `needs a user` | waits until a pack or a paper needs it |

Every issue has one `type:` label and at least one `area:` label when it touches code. Issues of a release belong to its milestone.

## Releasing

Each step is done once per release, in this order.

1. In one pull request: set `version` in `pyproject.toml` (without `.dev0`; then run `uv lock`), in `server.json` (`version` and `packages[0].version`) in `CITATION.cff` (with `date-released`, the date of the release) and in the pins of the GitHub Action and of the wheel in the docs (`action.yml`, `docs/guides/github-action.md`, `docs/start/installation.md`; tests check that they agree), write the section of the version in `CHANGELOG.md` from the pull requests merged since the last tag (`git log v<last>..main` gives one subject line per pull request) and move into it the entries left under `[Unreleased]`, which stays empty, and update the status line of `README.md`.
2. At a new minor version during 0.x (0.1 to 0.2) or a new major version after 1.0, move the sections of the previous series from `CHANGELOG.md`, unchanged, into `docs/changelog/<series>.md` (for example `0.0.md`), add the page to the `Changelog` section of `zensical.toml`, and list it under "Older versions" in `CHANGELOG.md`. The section of the version being released stays in `CHANGELOG.md`: the release workflow reads it.
3. Before the merge, check what users will read with the new version:
   1. The catalog: if the `catalog/` submodule moved since the last release, publish its commit as the next `tysirai/catalog` version, set `DEFAULT_CATALOG` in `src/tysirai/catalog/source.py` to that version (the default of this release), then run `python scripts/catalog_check.py`, which checks the pinned version and must print "same files as the submodule".
   2. The literature tables: run the Pages workflow of [tysirai/literature](https://github.com/tysirai/literature) with the next version if the tables changed, and set `LITERATURE` in `src/tysirai/service.py` to it.
   3. The boards: for every board whose runs are at hand, `python scripts/release_check.py catalog/boards/<board>.yaml --runs <runs>` must report no difference.
4. After the merge, wait for CI on `main` to pass on the merge commit, then push the tag `v<version>`. `.github/workflows/release.yml` builds the package, installs the wheel in a clean environment and runs two commands, checks that CI passed on the tagged commit, then publishes it to PyPI and to the MCP Registry and makes the GitHub release with the section of the version as its notes. Check that Zenodo lists the new version under the concept DOI of the README. Run the workflow by hand first to publish to TestPyPI only.
5. Set `version` in `pyproject.toml` to the development version of the next release (`0.1.9.dev0` after `0.1.8`), run `uv lock` and merge this in a pull request of its own, before any other. The version is part of the identity of a run, so a run made with `main` never has the version of a release (#763). The other files keep the version of the last release.
6. Update the website (`tysirai.github.io`) in a pull request of its own.
7. Once the release is on PyPI, move the pins of [tysirai/examples](https://github.com/tysirai/examples) to it in a pull request of that repository. In a clone of it, with GNU sed (Linux, Git Bash):

   ```bash
   V=0.1.6   # the version just released
   git grep -lzE 'tysirai(\[[a-z,]+\])?==[0-9]' \
     | xargs -0 sed -i -E "s/(tysirai(\[[a-z,]+\])?)==[0-9][0-9.]*/\1==$V/g" --
   ```

   Its CI runs every notebook with the new pin.
8. A broken release is never deleted or replaced: yank it on PyPI, and publish the fix as the next patch version.
