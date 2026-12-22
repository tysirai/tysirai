"""Write docs/reference/dependencies.md: the dependencies of pyproject.toml and their licenses.

    uv run --with pip-licenses python scripts/dependency_licenses.py [--check] [--python PATH]...

The licenses are read by pip-licenses from the metadata of the installed packages, so every
dependency must be installed in the environment of one `--python` (default: this
interpreter). uv cannot install the extras `face` and `ui` together (pyproject.toml,
`conflicts`), so with uv two environments are given; .github/workflows/licenses.yml has the
commands.
`--check` exits with 1 when the page differs; the `licenses` job of CI runs it on Linux with
uv.lock. The page has no versions, so it changes only when a dependency is added or removed,
or when a package changes its license.
"""

from __future__ import annotations

import argparse
import difflib
import html
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "reference" / "dependencies.md"

INTRO = """\
# Dependencies and their licenses

The packages that `pyproject.toml` names, with the license that each package declares in its
metadata, as [pip-licenses](https://github.com/raimon49/pip-licenses) reads it. "core" is
installed with `pip install tysirai`; the other names are the extras (`pip install
"tysirai[vision]"`). The packages that these packages install in turn are not listed:
`pip-licenses` lists them in any environment. Code ported into TysirAI is in the `NOTICE`
file, and the terms of models and datasets are in their cards.

This page is written by `scripts/dependency_licenses.py` and checked in CI.
"""


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def declared() -> dict[str, list[str]]:
    """Normalized package name -> where pyproject.toml asks for it (core, extras)."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    groups = {
        "core": project["project"]["dependencies"],
        **project["project"].get("optional-dependencies", {}),
    }
    users: dict[str, list[str]] = {}
    for group, requirements in groups.items():
        for requirement in requirements:
            match = re.match(r"[A-Za-z0-9._-]+", requirement)
            assert match is not None, requirement
            where = users.setdefault(norm(match.group()), [])
            if group not in where:
                where.append(group)
    return users


def cell(value: str) -> str:
    """Package metadata as plain text in a table cell: no HTML, no column break."""
    return html.escape(value, quote=False).replace("|", "\\|")


def render(pythons: list[str]) -> str:
    users = declared()
    found: dict[str, dict[str, str]] = {}
    for python in pythons:  # the first environment that has a package gives its row
        # a list of arguments and no shell: the names come from pyproject.toml
        command = [sys.executable, "-m", "piplicenses", "--python", python, "--format=json"]
        out = subprocess.run(  # nosemgrep
            [*command, "--with-urls", "--packages", *users],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for row in json.loads(out):
            found.setdefault(norm(row["Name"]), row)
    missing = sorted(set(users) - set(found))
    if missing:
        raise SystemExit(f"not installed in {', '.join(pythons)}: {', '.join(missing)}")
    rows = []
    for name in sorted(users):
        row = found[name]
        terms = row["License"]
        if "\n" in terms:  # the whole license text is in the field: keep the classifier before it
            terms = terms.splitlines()[0].split("; ")[0]
        url = row["URL"]
        title = cell(row["Name"])
        linked = f"[{title}]({url})" if re.fullmatch(r"https://[^\s()<>\"]+", url) else title
        rows.append(f"| {linked} | {cell(terms)} | {', '.join(users[name])} |")
    return "\n".join([INTRO, "| Package | License | Installed by |", "|---|---|---|", *rows, ""])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--python", action="append", help="repeat for several environments")
    args = parser.parse_args()
    page = render(args.python or [sys.executable])
    if not args.check:
        temporary = PAGE.with_suffix(".tmp")  # replaced at once: no half-written page
        temporary.write_text(page, encoding="utf-8", newline="\n")
        os.replace(temporary, PAGE)
        return 0
    current = PAGE.read_text("utf-8") if PAGE.exists() else ""
    if current != page:
        print("out of date (run scripts/dependency_licenses.py): docs/reference/dependencies.md")
        sys.stdout.writelines(
            difflib.unified_diff(current.splitlines(True), page.splitlines(True), "page", "now")
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
