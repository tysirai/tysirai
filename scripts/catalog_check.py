"""Release test of the catalog: the latest published version must hold the files of the submodule.

    python scripts/catalog_check.py [--catalog catalog] [--repo tysirai/catalog]

A release ships with the catalog of its `catalog/` submodule, and users read the latest version
published on the hosts (the default setting). Before a release, the files of that version must
be the files of the submodule, with the same SHA-256: else the published catalog lags behind the
code. The files that are never published (`.github/`, `.gitattributes`, which the Hub manages)
are left out. A missing, extra or changed file is printed and the script exits with 1.

Built on: tysirai.hosts (the Hugging Face store), tysirai.hosts.integrity.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tysirai.hosts.huggingface import GITATTRIBUTES, HuggingFaceHost
from tysirai.hosts.integrity import sha256_file

UNPUBLISHED = (".github/", GITATTRIBUTES)
"""Files of the catalog repository that are not part of a published version."""


def local_files(catalog: Path) -> dict[str, str]:
    """SHA-256 of the files that git tracks in `catalog`, except the unpublished ones."""
    names = subprocess.run(
        ["git", "-C", str(catalog), "ls-files"], check=True, capture_output=True, text=True
    ).stdout.split()
    return {n: sha256_file(catalog / n) for n in names if not n.startswith(UNPUBLISHED)}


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
    parser.add_argument("--repo", default="tysirai/catalog", help="published catalog")
    args = parser.parse_args(argv)
    org = args.repo.split("/")[0]
    resolved = HuggingFaceHost("hf", org).resolve(args.repo)
    published = {n: h for n, h in resolved.files.items() if not n.startswith(UNPUBLISHED)}
    problems = compare(local_files(args.catalog), published)
    for line in problems:
        print(line)
    verdict = "differs" if problems else "same files as the submodule"
    print(f"{args.repo}@{resolved.version}: {verdict}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
