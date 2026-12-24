"""Release test of the catalog: the pinned default version must hold the files of the submodule.

    python scripts/catalog_check.py [--catalog catalog] [--repo tysirai/catalog@v10]

A release ships with the catalog of its `catalog/` submodule, and users read the version that
`DEFAULT_CATALOG` of `tysirai.catalog.source` pins (the default setting). Before a release, the
files of that version must be the files of the submodule, with the same SHA-256: else the
pinned catalog is not the catalog of the code. The files that are not published (`.github/`,
and `.gitattributes`, which the Hub manages) are left out of the submodule side; a published
`.github/` file shows as extra.
A missing, extra or changed file is printed and the script exits with 1.

Built on: tysirai.hosts (the Hugging Face store), tysirai.hosts.integrity.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from tysirai.catalog.source import DEFAULT_CATALOG
from tysirai.hosts.huggingface import GITATTRIBUTES, HuggingFaceHost
from tysirai.hosts.integrity import sha256_file
from tysirai.hosts.names import parse_ref

UNPUBLISHED = ".github/"
"""Folder of the catalog repository that is not published (a published copy shows as extra)."""


def local_files(catalog: Path) -> dict[str, str]:
    """SHA-256 of the files that git tracks in `catalog`, except the unpublished ones."""
    names = subprocess.run(
        ["git", "-C", str(catalog), "ls-files", "-z"], check=True, capture_output=True, text=True
    ).stdout.split("\0")
    return {
        n: sha256_file(catalog / n)
        for n in names
        if n and n != GITATTRIBUTES and not n.startswith(UNPUBLISHED)
    }


def compare(local: dict[str, str], published: dict[str, str]) -> list[str]:
    """One line for each file that is missing, extra or different."""
    out = [f"not published: {n}" for n in sorted(local.keys() - published.keys())]
    out += [f"published only: {n}" for n in sorted(published.keys() - local.keys())]
    out += [
        f"differs: {n}" for n in sorted(local.keys() & published.keys()) if local[n] != published[n]
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", type=Path, default=Path("catalog"), help="catalog submodule")
    parser.add_argument("--repo", default=DEFAULT_CATALOG, help="published catalog")
    args = parser.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        print("HF_HUB_OFFLINE is set: the latest published version cannot be checked")
        return 1
    ref = parse_ref(args.repo)
    assert ref.org is not None
    resolved = HuggingFaceHost("hf", ref.org).resolve(ref.repo, ref.version)
    published = {n: h for n, h in resolved.files.items() if n != GITATTRIBUTES}
    problems = compare(local_files(args.catalog), published)
    for line in problems:
        print(line)
    verdict = "differs" if problems else "same files as the submodule"
    print(f"{ref.repo}@{resolved.version}: {verdict}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
