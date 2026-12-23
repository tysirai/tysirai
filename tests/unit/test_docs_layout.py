"""Every page of docs/ is in the site navigation, and every link to a page of docs/ resolves."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
if not (ROOT / "zensical.toml").is_file():  # the source archive has tests/ but not docs/
    pytest.skip("needs the repository checkout (docs/, zensical.toml)", allow_module_level=True)
CONFIG = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]
LINK = re.compile(r"\]\((?!https?:|mailto:|#)([^)\s]+)\)")
# docs/<path>.md, a GitHub address .../tysirai/tysirai/blob/<ref>/docs/<path>.md,
# or a site address https://tysirai.com/docs/<path>/
REFERENCE = re.compile(
    r"(?:(?<![\w/.-])|github\.com/tysirai/tysirai/(?:blob|tree)/[^/\s]+/)docs/([\w./-]+?\.md)\b"
    r"|tysirai\.com/docs/([\w/-]+)/"
)


def _nav_pages(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        return [page for item in node for page in _nav_pages(item)]
    return [page for value in node.values() for page in _nav_pages(value)]


def test_every_page_is_in_the_navigation() -> None:
    pages = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")}
    nav = set(_nav_pages(CONFIG["nav"]))
    assert nav <= pages, f"in the navigation but not in docs/: {sorted(nav - pages)}"
    assert pages <= nav, f"in docs/ but not in the navigation: {sorted(pages - nav)}"


def test_redirects_lead_to_pages() -> None:
    redirects = CONFIG["plugins"]["redirects"]["redirect_maps"]
    for old, new in redirects.items():
        assert not (DOCS / old).exists(), f"{old} is both a page and a redirect"
        assert (DOCS / new).is_file(), f"the redirect of {old} leads to a missing page {new}"


def test_links_between_pages_resolve() -> None:
    broken = []
    for page in DOCS.rglob("*.md"):
        for target in LINK.findall(page.read_text(encoding="utf-8")):
            path = target.split("#", 1)[0]
            if path and not (page.parent / path).exists():
                broken.append(f"{page.relative_to(ROOT).as_posix()}: {target}")
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_reference_pattern() -> None:
    text = (
        "see docs/guides/training.md and"
        " https://github.com/tysirai/tysirai/blob/main/docs/reference/stability.md and"
        " https://tysirai.com/docs/packs/age/ but not other/docs/x.md"
    )
    assert REFERENCE.findall(text) == [
        ("guides/training.md", ""),
        ("reference/stability.md", ""),
        ("", "packs/age"),
    ]


def test_references_to_docs_resolve() -> None:
    if not (ROOT / ".git").exists():  # a source archive: no git ls-files
        pytest.skip("needs a git checkout")
    files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    redirects = CONFIG["plugins"]["redirects"]["redirect_maps"]
    broken = []
    for name in files:
        path = ROOT / name
        if name.startswith(("catalog", "docs/changelog/")) or not path.is_file():
            continue
        if path.suffix not in {".md", ".py", ".yaml", ".yml", ".json", ".toml", ".sh"}:
            continue
        for page, address in REFERENCE.findall(path.read_text(encoding="utf-8")):
            if page and not (DOCS / page).is_file():
                broken.append(f"{name}: docs/{page}")
            if address:
                found = [f"{address}.md", f"{address}/index.md"]
                if not any((DOCS / f).is_file() or f in redirects for f in found):
                    broken.append(f"{name}: tysirai.com/docs/{address}/")
    assert not broken, "references to missing pages:\n" + "\n".join(broken)


def test_the_installation_page_lists_every_extra() -> None:
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    page = (ROOT / "docs" / "start" / "installation.md").read_text(encoding="utf-8")
    missing = [n for n, packages in extras.items() if packages and f"| `{n}` |" not in page]
    assert not missing, f"add a row to the extras table of docs/start/installation.md: {missing}"
