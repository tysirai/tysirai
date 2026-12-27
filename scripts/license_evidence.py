"""Save the text of a license that was read, and check the saved ones again (#739).

    python scripts/license_evidence.py save SOURCE --to FOLDER --of data --kind web_page
    python scripts/license_evidence.py verify [--catalog catalog]

`save` reads SOURCE (an address or a file), writes the copy to FOLDER under its SHA-256 and
prints the entry for `evidence.yaml`. The copy is private: FOLDER must be outside every git
repository. A person reads the text and decides the license; the script never names one.

`verify` downloads the addresses of every `evidence.yaml` again and prints one line for each:

1. `same`: the content did not change;
2. `changed`: read the page again. Many pages change at each visit without a change of their
   terms, so this is an error only for a license file at a full commit SHA;
3. `missing`: the server says that the page is not there (404 or 410);
4. `not reached`: any other failure, such as no network or a server that refuses scripts.

It exits with 1 when a file at a fixed commit changed.

Built on: urllib, tysirai.catalog.evidence.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from tysirai.catalog.evidence import Evidence, load_evidence

MAX_BYTES = 50 * 2**20


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "license-evidence"})
    with urllib.request.urlopen(request, timeout=60) as response:  # http(s) only: see Evidence
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES} bytes")
    return data


def save(source: str, folder: Path, of: str, kind: str, url: str | None) -> Evidence:
    """Write the copy of `source` to `folder`; give its entry."""
    folder = folder.resolve()
    if any((p / ".git").exists() for p in (folder, *folder.parents)):
        raise ValueError(f"{folder} is in a git repository; the copies are private")
    remote = source.startswith(("http://", "https://"))
    entry = {"of": of, "kind": kind, "url": source if remote else url, "checked": dt.date.today()}
    Evidence.model_validate({**entry, "sha256": "0" * 64})  # before any download
    data = download(source) if remote else Path(source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / digest).write_bytes(data)
    return Evidence.model_validate({**entry, "sha256": digest})


def state(entry: Evidence) -> str:
    """How the address of `entry` compares with the copy that was read."""
    assert entry.url is not None
    try:
        data = download(entry.url)
    except urllib.error.HTTPError as exc:
        return "missing" if exc.code in (404, 410) else f"not reached (HTTP {exc.code})"
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return f"not reached ({type(exc).__name__})"
    return "same" if hashlib.sha256(data).hexdigest() == entry.sha256 else "changed"


def verify(catalog: Path) -> int:
    code = 0
    for file in load_evidence(catalog).values():
        for entry in file.licenses:
            if entry.url is None:
                print(f"no address: {file.card} {entry.of} ({entry.kind})")
                continue
            found = state(entry)
            wrong = found == "changed" and entry.fixed
            print(f"{'ERROR ' if wrong else ''}{found}: {file.card} {entry.of} {entry.url}")
            code = max(code, int(wrong))
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("save", help="save a copy and print its entry")
    one.add_argument("source", help="an http(s) address, or a file")
    one.add_argument("--to", type=Path, required=True, help="private folder of the copies")
    one.add_argument("--of", required=True, help="data, code, weights or training_data")
    one.add_argument("--kind", required=True, help="license_file, web_page, agreement or email")
    one.add_argument("--url", help="the public address of a SOURCE that is a file")
    again = commands.add_parser("verify", help="download the addresses again")
    again.add_argument("--catalog", type=Path, default=Path("catalog"))
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            return verify(args.catalog)
        entry = save(args.source, args.to, args.of, args.kind, args.url)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(yaml.safe_dump([entry.model_dump(exclude_none=True)], sort_keys=False), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
