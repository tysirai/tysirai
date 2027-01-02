"""Board results on the model cards: the `model-index` of every model of a board snapshot.

    python scripts/board_cards.py ORG/NAME-Leaderboard-results [...] --snapshot 2026.2 [--apply]

The board is read from its results dataset at the snapshot tag (`board.json`,
`results.jsonl`), so the results cite exactly what was published. For every row, the Hugging
Face README of the model is generated again from its card with the scores of the row
(`board_results`): one result per dataset and metric and the board average, citing the
snapshot and the run. The values are never typed by hand.

Several results datasets at the same snapshot tag can be given: a model on several boards (the
medical VQA models on VQA-RAD and SLAKE) gets the results of all of them in one README, since
each run of the script writes the whole README. Its rows must have the same version and
revision on every board, or the model is skipped. Name every board of a model in one run: the
README is generated again from the boards of that run only.

Every model is read at one commit, the head of its repository: the version of that commit
(its `manifest.json`), the card and the current README. A model is skipped when its head is
not the board's version (the head README describes the head version, and a publish commits
the head before it tags the version, so the tags alone could be late), unless the head is a later
version whose default build has the same files, each with the same SHA-256: then every result
says with which version it was measured. A model is also skipped when its head manifest
(the hashes of its files) differs from the one at the version tag, when that tag is not the
revision the row's runs read (`revision`), or when a file at the head does not have the
SHA-256 its manifest records (the Hub's hash of a large file, the hash of the downloaded bytes
of a small one). A board built from another host, a filesystem
mirror for example, records no revision: its rows are skipped with that reason, and the board
must be built from Hugging Face to write them. The new README is committed with
that head as parent, so a commit made in between makes the upload fail instead of being
replaced. The tags, and so the published versions, do not change: the README is host
metadata, outside the manifest. Publishing a new version regenerates the README without
results; run this script again after the next board snapshot.

Without `--apply` the script only says which READMEs would change. Every changed README is
first sent to the Hub's metadata check, also without `--apply`; an invalid `model-index` stops
the script before anything is written for that model.

The results dataset and the model READMEs exist only on Hugging Face, so this maintainer
script calls huggingface_hub directly, as `release_check.py` and `publish_space.py` do.

Built on: tysirai.hosts.exporters.huggingface, huggingface_hub.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

try:  # the HTTP library of huggingface_hub: httpx2 in recent versions, httpx before
    import httpx2 as _http
except ImportError:  # pragma: no cover - depends on the huggingface_hub version
    import httpx as _http
from huggingface_hub import HfApi, RepoFile, hf_hub_download
from huggingface_hub import ModelCard as HubCard
from huggingface_hub.utils import EntryNotFoundError, RevisionNotFoundError

from tysirai.eval.protocol import load_protocol
from tysirai.hosts.exporters.huggingface import (
    README_NAME,
    TRAINING_NAME,
    board_results,
    export_readme,
    keep_output,
)
from tysirai.hosts.integrity import HOST_MANIFEST, sha256_file
from tysirai.models.cards import CARD_NAME, ModelCard, build_prefix
from tysirai.runs.store import canonical_hash


def _text(repo: str, filename: str, revision: str, repo_type: str | None = None) -> str | None:
    try:
        path = hf_hub_download(repo, filename, revision=revision, repo_type=repo_type)
    except (EntryNotFoundError, RevisionNotFoundError):
        return None
    return Path(path).read_text(encoding="utf-8")


def _tagged_matches(
    model: str, tagged: str | None, record: dict[str, Any], evaluated: str | None
) -> bool:
    """Whether the version tag is at `evaluated`, the host revision the board's runs read (so
    the board evaluated this host's files), and the manifest at the tag is `record`, the head
    manifest (so the head holds those files). A missing tag or manifest, one that is not UTF-8
    JSON, or a tag at another revision does not match."""
    if tagged is None or tagged != evaluated:
        return False
    try:
        text = _text(model, HOST_MANIFEST, tagged)
        return text is not None and json.loads(text) == record
    except ValueError:  # UnicodeDecodeError and JSONDecodeError
        return False


def _same_build(
    model: str, tagged: str | None, row: dict[str, Any], card: ModelCard, record: dict[str, Any]
) -> bool:
    """Whether the default build of `card`, a later version with the manifest `record`, has the
    files that the board evaluated: those of the default build at the tag `tagged`, which must be
    the revision of the row. The license and the fidelity set may differ."""
    if tagged is None or tagged != row.get("revision"):
        return False
    try:
        was = json.loads(_text(model, HOST_MANIFEST, tagged) or "{}")
        old = ModelCard.parse(yaml.safe_load(_text(model, CARD_NAME, tagged) or ""), source=model)
    except (ValueError, yaml.YAMLError):
        return False
    shared = card.files if card.backends else {}

    def files(of: ModelCard, manifest: dict[str, Any]) -> dict[str, Any]:
        found, prefix = manifest.get("files", {}), build_prefix(of)
        return {r: found.get(f"{prefix}{r}") for r in of.build().files if r not in shared}

    before, now = files(old, was), files(card, record)
    return (
        (old.version, was.get("version")) == (row["version"], row["version"])
        and bool(now)
        and None not in now.values()
        and before == now
    )


def _head_holds(api: HfApi, model: str, head: str, files: dict[str, str]) -> bool:
    """Whether every file of the manifest is at `head` with its SHA-256: the hash the Hub
    stores for a large (LFS) file, and the hash of the downloaded bytes for a small one."""
    if not files:
        return False
    found = {f.path: f for f in api.get_paths_info(model, list(files), revision=head, expand=True)}
    for path, digest in files.items():
        info = found.get(path)
        if not isinstance(info, RepoFile):
            return False
        if info.lfs is not None:
            actual = info.lfs.sha256
        else:
            actual = sha256_file(hf_hub_download(model, path, revision=head))
        if actual != digest:
            return False
    return True


def _board(repo: str, snapshot: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    board = _text(repo, "board.json", snapshot, "dataset")
    results = _text(repo, "results.jsonl", snapshot, "dataset")
    if board is None or results is None:
        sys.exit(f"{repo}@{snapshot} is not a built board")
    rows = [json.loads(line) for line in results.splitlines() if line.strip()]
    return json.loads(board), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "repo", nargs="+", help="results dataset, e.g. tysirai/STR-Leaderboard-results"
    )
    parser.add_argument("--snapshot", required=True, help="tag of the published board")
    parser.add_argument("--apply", action="store_true", help="commit the changed READMEs")
    args = parser.parse_args()

    api = HfApi()
    boards = []  # (repo, name, built protocols, loaded protocols) of each results dataset
    by_model: dict[str, list[tuple[int, dict[str, Any]]]] = {}  # model: (board index, row)
    for repo in dict.fromkeys(args.repo):  # a dataset given twice counts once
        tags = {t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags}
        if args.snapshot not in tags:
            sys.exit(f"{repo} has no tag {args.snapshot!r}; publish the snapshot first")
        board, board_rows = _board(repo, args.snapshot)
        built = board["protocols"] if board.get("protocols") else [board["protocol"]]
        protocols = [load_protocol(p["ref"]) for p in built]
        for protocol, p in zip(protocols, built, strict=True):
            if canonical_hash(protocol.identity()) != p["sha256"]:
                sys.exit(f"the board was built with another {protocol.ref} than the installed one")
        for row in (r for r in board_rows if not r.get("outside")):  # their cards are not ours
            by_model.setdefault(row["model"], []).append((len(boards), row))
        boards.append((repo, board["spec"]["name"], built, protocols))
    names = " and ".join(b[1] for b in boards)

    def one(model: str, entries: list[tuple[int, dict[str, Any]]]) -> str:
        """Check and write the README of one model; return skipped, same or changed."""
        row = entries[0][1]
        if any(
            (r["version"], r.get("revision")) != (row["version"], row.get("revision"))
            for _, r in entries
        ):
            print(f"skip {model}: the boards evaluated other versions or revisions of it")
            return "skipped"
        if not row.get("revision"):
            print(f"skip {model}: the row has no host revision; build the board from Hugging Face")
            return "skipped"
        head = str(api.model_info(model).sha)
        record = json.loads(_text(model, HOST_MANIFEST, head) or "{}")
        version = record.get("version")
        later = version != row["version"]
        tags = {t.name: t.target_commit for t in api.list_repo_refs(model).tags}
        evaluated = tags.get(version) if later else row.get("revision")
        if not _tagged_matches(model, tags.get(version), record, evaluated):
            # the files at the head must be those of the version tag, which the board evaluated
            print(f"skip {model}: the tag {version} is not the evaluated files at the head")
            return "skipped"
        if not _head_holds(api, model, head, record.get("files", {})):
            print(f"skip {model}: a file at the head differs from its manifest")
            return "skipped"
        card_text = _text(model, CARD_NAME, head)
        if card_text is None:
            sys.exit(f"{model}: no {CARD_NAME} at {head}")
        card = ModelCard.parse(yaml.safe_load(card_text), source=f"{model}@{head}")
        if (card.name, card.version) != (model, version):
            sys.exit(f"{model}: the card at {head} is {card.name}@{card.version}")
        if later and not _same_build(model, tags.get(row["version"]), row, card, record):
            print(
                f"skip {model}: the board has {row['version']}, the head is {version} with other "
                "files"
            )
            return "skipped"
        results = []
        for index, entry in entries:
            repo, name, built, protocols = boards[index]
            averaged = [p["ref"] for p in built if p.get("average", True)]
            results += board_results(
                entry, protocols, board=name, repo=repo, snapshot=args.snapshot, averaged=averaged,
                measured=row["version"] if later else None,
            )  # fmt: skip
        try:  # kept: the record of a trained model; a bad one skips this model only
            owned = TRAINING_NAME in record.get("files", {})  # a file of the version, not a record
            training_text = None if owned else _text(model, TRAINING_NAME, head)
            training = None if training_text is None else json.loads(training_text)
            if training_text is not None and not isinstance(training, dict):  # e.g. null
                raise ValueError(f"{TRAINING_NAME} is not a training record")
            old = _text(model, README_NAME, head)
            readme = keep_output(export_readme(card, results, training), old)
        except (ValueError, RecursionError, OverflowError) as exc:  # a record that is not valid
            print(f"skip {model}: {exc}")
            return "skipped"
        if old == readme:
            print(f"same {model}")
            return "same"
        HubCard(readme).validate()  # the Hub's own check of the metadata, before any write
        print(f"{'write' if args.apply else 'would write'} {model}: {len(results)} results")
        if args.apply:
            api.upload_file(
                path_or_fileobj=readme.encode("utf-8"),
                path_in_repo=README_NAME,
                repo_id=model,
                commit_message=f"Results of the {names} board{'s' if len(boards) > 1 else ''} "
                f"{args.snapshot}",
                parent_commit=head,  # fails if the head moved since it was read
            )
        return "changed"

    counts = {"skipped": 0, "same": 0, "changed": 0, "failed": 0}
    for model, entries in by_model.items():
        try:
            counts[one(model, entries)] += 1
        except (OSError, _http.HTTPError) as exc:  # a Hub or network error stops only its model
            print(f"failed {model}: {exc}")
            counts["failed"] += 1
    changed, skipped, failed = counts["changed"], counts["skipped"], counts["failed"]
    print(f"{len(by_model)} models: {changed} changed, {skipped} skipped, {failed} failed")
    if failed:
        sys.exit(f"{failed} models failed; run the script again for them")


if __name__ == "__main__":
    main()
