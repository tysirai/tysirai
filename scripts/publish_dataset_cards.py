"""Publish the dataset cards of the catalog as card-only dataset repositories.

    python scripts/publish_dataset_cards.py [catalog/datasets] [--apply]

Every card of the catalog (`<folder>/<name>/card.yaml`, named `org/name` at `version`) goes to
the public dataset repository `org/name`, with the README generated from it
(`export_dataset_readme`). The repository holds these two files and never the data. The commit
is tagged with the version of the card, so `org/name@v1` names that card on the Hub as it does
in TysirAI (for example in the `model-index` of the model cards).

Every card file is read once, before any network call; the card, its README and the uploaded
bytes all come from that read.

Versions are frozen: when the tag exists, the card at the tag must be the catalog's card byte
for byte, or the script stops (a changed card needs a new version). Only the README on the main
branch is written again when the generated text changed (it is host metadata, outside the card),
and only when the card on main is this card too, so an older catalog never replaces the README
of a newer version. Main is read at one commit, and the README is committed with that commit as
parent: if main moved in between, the upload fails instead of replacing the newer files.

A repository is published only when it is new, or public and holding nothing but the files of a
card (`card.yaml`, `README.md`, `.gitattributes`): an interrupted earlier run. Any other existing
repository stops the script, so it never tags a private repository or one with other files.

Without `--apply` the script only says what it would do. The dataset repositories exist only on
Hugging Face, so this maintainer script calls huggingface_hub directly, as `board_cards.py` and
`publish_space.py` do.

Built on: tysirai.catalog, tysirai.hosts.exporters.huggingface, huggingface_hub.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub import DatasetCard as HubCard
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

from tysirai.catalog.cards import DatasetCard, load_catalog
from tysirai.hosts.exporters.huggingface import README_NAME, export_dataset_readme

CARD_FILE = "card.yaml"
CARD_ONLY = frozenset({CARD_FILE, README_NAME, ".gitattributes"})
"""Files of a card repository; `.gitattributes` is added by the Hub on creation."""
DEFAULT = Path(__file__).parents[1] / "catalog" / "datasets"


def _remote(repo: str, filename: str, revision: str) -> bytes | None:
    try:
        path = hf_hub_download(repo, filename, revision=revision, repo_type="dataset")
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    return Path(path).read_bytes()


def _tags(api: HfApi, repo: str) -> set[str] | None:
    """The tags of `repo`, or None when the repository does not exist."""
    try:
        return {t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags}
    except RepositoryNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT, help="dataset catalog")
    parser.add_argument("--apply", action="store_true", help="create, upload and tag")
    args = parser.parse_args()

    raw = {p.parent.name: p.read_bytes() for p in sorted(args.folder.glob(f"*/{CARD_FILE}"))}
    catalog = load_catalog(args.folder)  # the checks of the whole catalog (names, folders)
    cards: dict[str, tuple[DatasetCard, bytes]] = {}
    for name, checked in catalog.items():
        card_bytes = raw[name.split("/", 1)[1]]
        card = DatasetCard.parse(yaml.safe_load(card_bytes), source=name)
        if card != checked:
            sys.exit(f"{name}: the card changed while it was read; run the script again")
        cards[name] = (card, card_bytes)

    api = HfApi()
    for name, (card, card_bytes) in sorted(cards.items()):
        readme = export_dataset_readme(card)
        HubCard(readme).validate(repo_type="dataset")  # the Hub's own check, before any write
        tags = _tags(api, name)
        if tags is not None and card.version in tags:
            if _remote(name, CARD_FILE, card.version) != card_bytes:
                sys.exit(f"{name}@{card.version} is published with another card; bump the version")
            head = str(api.dataset_info(name).sha)  # main, read once: card and README at it
            if _remote(name, CARD_FILE, head) != card_bytes:
                sys.exit(f"{name}: main holds another card than {card.version}; not written")
            if _remote(name, README_NAME, head) == readme.encode("utf-8"):
                print(f"same {name}@{card.version}")
                continue
            print(f"{'write' if args.apply else 'would write'} the README of {name}")
            if args.apply:
                api.upload_file(
                    path_or_fileobj=readme.encode("utf-8"),
                    path_in_repo=README_NAME,
                    repo_id=name,
                    repo_type="dataset",
                    commit_message=f"README of {name}@{card.version}",
                    parent_commit=head,  # fails if main moved since it was read
                )
            continue
        if tags is not None:  # exists without this version: only a public card-only repository
            info = api.dataset_info(name, files_metadata=False)
            extra = sorted({s.rfilename for s in info.siblings or []} - CARD_ONLY)
            if info.private or extra:
                why = "private" if info.private else f"holds other files {extra}"
                sys.exit(f"{name} exists and is {why}; not published")
        print(f"{'publish' if args.apply else 'would publish'} {name}@{card.version}")
        if not args.apply:
            continue
        api.create_repo(name, repo_type="dataset", private=False, exist_ok=True)
        commit = api.create_commit(
            name,
            repo_type="dataset",
            operations=[
                CommitOperationAdd(CARD_FILE, card_bytes),
                CommitOperationAdd(README_NAME, readme.encode("utf-8")),
            ],
            commit_message=f"Dataset card {name}@{card.version}",
        )
        api.create_tag(name, tag=card.version, revision=commit.oid, repo_type="dataset")


if __name__ == "__main__":
    main()
