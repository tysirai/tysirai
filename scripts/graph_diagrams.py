"""Write the Mermaid diagrams of graph files into the docs pages that name them.

    python scripts/graph_diagrams.py [--check]

A page asks for a diagram with two markers; the lines between them are replaced by the Mermaid
output of `tysirai render FILE --format mermaid`, FILE relative to the repository:

    <!-- graph: examples/classifier.json -->
    <!-- /graph -->

`--check` exits with 1 when a diagram differs from its graph file;
tests/unit/test_graph_diagrams.py runs it in CI. Every page is rendered before any is written,
and each is written through a temporary file. Only graph files are drawn: a stack is drawn
once its components are inlined, which fetches them, so stacks are left out (#423).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tysirai.core.graph import Graph  # noqa: E402

BLOCK = re.compile(r"(<!-- graph: (?P<file>[^ ]+) -->\n)(?P<body>.*?)(<!-- /graph -->)", re.S)


def render(page: str) -> str:
    """The page with each diagram written from its graph file."""

    def diagram(match: re.Match[str]) -> str:
        file = (ROOT / match["file"]).resolve()
        if ROOT not in file.parents or not file.is_file():
            raise SystemExit(f"graph: {match['file']} is not a file of the repository")
        text = Graph.build(file).to_mermaid()
        return f"{match[1]}```mermaid\n{text.rstrip()}\n```\n{match[4]}"

    # an opening marker without its closing one (or a path with a space) would be left as it is
    if page.count("<!-- graph: ") != len(BLOCK.findall(page)):
        raise SystemExit("graph: a marker is not closed by <!-- /graph --> or its path has a space")
    return BLOCK.sub(diagram, page)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Exit with 1 on a difference.")
    args = parser.parse_args()
    pages = {}
    for path in sorted((ROOT / "docs").rglob("*.md")):
        old = path.read_text(encoding="utf-8")
        if "<!-- graph: " in old:
            pages[path] = (old, render(old))
    changed = [path for path, (old, new) in pages.items() if old != new]
    if args.check:
        for path in changed:
            print(f"{path.relative_to(ROOT)}: run scripts/graph_diagrams.py", file=sys.stderr)
        return 1 if changed else 0
    for path in changed:
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(pages[path][1], encoding="utf-8", newline="\n")
        os.replace(tmp, path)
        print(f"written: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
