"""Publish the dataset cards of the catalog as card-only dataset repositories.

    python scripts/publish_dataset_cards.py [catalog/datasets] [--apply]

Every card of the catalog (`<folder>/<name>/card.yaml`, named `org/name` at `version`) goes to
the public dataset repository `org/name`, with the README generated from it
(`export_dataset_readme`). The repository holds these two files and never the data. The commit
is tagged with the version of the card, so `org/name@v1` names that card on the Hub as it does
in TysirAI (for example in the `model-index` of the model cards).

Every card file is read once, before any network call; the card, its README and the uploaded
bytes all come from that read. The manifests of a card (`dataset-card/2`), or its `files.yaml` and
its lists (`dataset-card/3`), are published with it, next to `card.yaml`; their bytes are checked
against the SHA-256 the card holds.

Versions are frozen: when the tag exists, the card at the tag must be the catalog's card byte
for byte, or the script stops (a changed card needs a new version). Only the README on the main
branch is written again when the generated text changed (it is host metadata, outside the card),
and only when the card on main is this card too, so an older catalog never replaces the README
of a newer version. Main is read at one commit, and the README is committed with that commit as
parent: if main moved in between, the upload fails instead of replacing the newer files.

A repository is published only when it is new, or public and holding nothing but the files of a
card (`card.yaml`, its manifests, `README.md`, `.gitattributes`): an interrupted earlier run, or
an earlier version. A file named as a manifest must hold the manifest's bytes; a manifest of the
earlier card counts as one only with the bytes that card lists. Paths are compared as the Hub
names them (`./m.tsv` is `m.tsv`). The manifests of the earlier card that the new card no longer
lists are removed from main, and only when the tag of the earlier version holds the same card
and the same bytes of them.
A repository that was renamed on the Hub holds the card under the old name of the dataset
(`names.yaml`). Its tag moves once: the old card stays under `<version>-old-name`, and the version
then names the card with the new name.

Any other existing repository stops the script, so it never tags a private repository or one
with other files.

Without `--apply` the script only says what it would do. The dataset repositories exist only on
Hugging Face, so this maintainer script calls huggingface_hub directly, as `board_cards.py` and
`publish_space.py` do.

Built on: tysirai.catalog, tysirai.hosts.exporters.huggingface, huggingface_hub.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
from huggingface_hub import DatasetCard as HubCard
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

from tysirai.catalog.cards import DatasetCard, load_catalog
from tysirai.catalog.names import Names, load_names
from tysirai.catalog.protocols import dataset_entries, read_protocols
from tysirai.catalog.tiers import Found
from tysirai.eval.protocol import Protocol, dataset_protocols
from tysirai.hosts.exporters.huggingface import README_NAME, export_dataset_readme

CARD_FILE = "card.yaml"
CARD_ONLY = frozenset({CARD_FILE, README_NAME, ".gitattributes"})
"""Files of a card repository; `.gitattributes` is added by the Hub on creation."""
COPIES = "copies.tsv.gz"
"""The groups of identical files: outside the hash of the card, so the page links it."""
CATALOG_URL = "https://github.com/tysirai/catalog/blob/main/datasets"
DEFAULT = Path(__file__).parents[1] / "catalog" / "datasets"


def _remote(repo: str, filename: str, revision: str) -> bytes | None:
    try:
        path = hf_hub_download(repo, filename, revision=revision, repo_type="dataset")
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    return Path(path).read_bytes()


def _earlier_card(card_bytes: bytes | None) -> tuple[str | None, dict[str, str]]:
    """The version of a published `card.yaml` and its manifests (canonical path to SHA-256);
    nothing when there is no card. For a card of the format 3: the files that it names."""
    data = yaml.safe_load(card_bytes) if card_bytes else None
    if not isinstance(data, dict):
        return None, {}
    version = data.get("version") if isinstance(data.get("version"), str) else None
    variants = data.get("variants")
    manifests = {}
    for v in variants.values() if isinstance(variants, dict) else []:
        m = v.get("manifest") if isinstance(v, dict) else None
        if (
            isinstance(m, dict)
            and isinstance(m.get("path"), str)
            and isinstance(m.get("sha256"), str)
        ):
            manifests[Path(m["path"]).as_posix()] = m["sha256"]
    if data.get("card") == "dataset-card/3":
        card = DatasetCard.model_validate(data)
        manifests = {Path(f).as_posix(): digest for f, digest in _listed_files(card).items()}
    return version, manifests


def _listed_files(card: DatasetCard) -> dict[str, str]:
    """The files beside a card of the format 3 whose SHA-256 it holds: `files.yaml`, its list and
    the lists of its alternatives. The others, such as `protocols.yaml`, can change under the same
    version, so they stay in the catalog."""
    lists = [a.files for a in card.alternatives.values() if a.files is not None]
    return {**card.sha256, **{f.list: f.sha256 for f in lists}}


def _own_protocols(card: DatasetCard, catalog: Path) -> list[dict[str, Any]]:
    """The protocols of the `protocols.yaml` beside a card, without the drafts, in the form of
    `dataset_protocols`; not those that a user imported."""
    found = Found(card, catalog, True)
    entries, _ = dataset_entries(found)
    rows = []
    for key in read_protocols(found)[0]:
        entry = entries[key]
        if entry.get("status") == "draft":
            continue
        used = entry["data"].get("split") or entry["data"]["benchmark"]
        rows.append(
            {
                "name": f"{card.name}/{key}",
                "task": entry.get("task") or card.tasks[0],
                "label": entry["target"],
                "splits": used if isinstance(used, list) else [used],
            }
        )
    return rows


def _tags(api: HfApi, repo: str) -> set[str] | None:
    """The tags of `repo`, or None when the repository does not exist."""
    try:
        return {t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags}
    except RepositoryNotFoundError:
        return None


def _free_tag_of_old_name(
    api: HfApi, name: str, version: str, names: Names, *, apply: bool
) -> bool:
    """Free the tag `version` when it holds the card of `name` under an old name (`names.yaml`);
    that card stays under the tag `<version>-old-name`. Return whether the tag was (or, without
    `apply`, would be) freed."""
    tagged = _remote(name, CARD_FILE, version)
    data = yaml.safe_load(tagged) if tagged else None
    old = data.get("name") if isinstance(data, dict) else None
    if not isinstance(old, str) or old == name or names.current(old) != name:
        return False
    keep = f"{version}-old-name"
    print(f"{'move' if apply else 'would move'} the card of {old}@{version} to the tag {keep}")
    if apply:
        api.create_tag(name, tag=keep, revision=version, repo_type="dataset", exist_ok=True)
        if _remote(name, CARD_FILE, keep) != tagged:  # an earlier tag of another card
            sys.exit(f"{name}: the tag {keep} holds another card; {version} is not moved")
        api.delete_tag(name, tag=version, repo_type="dataset")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT, help="dataset catalog")
    parser.add_argument("--apply", action="store_true", help="create, upload and tag")
    args = parser.parse_args()

    raw = {p.parent.name: p.read_bytes() for p in sorted(args.folder.glob(f"*/{CARD_FILE}"))}
    catalog = load_catalog(args.folder)  # the checks of the whole catalog (names, folders)
    cards: dict[str, tuple[DatasetCard, bytes, dict[str, bytes]]] = {}
    for name, checked in catalog.items():
        short = name.split("/", 1)[1]
        card_bytes = raw[short]
        card = DatasetCard.parse(
            yaml.safe_load(card_bytes), source=name, folder=args.folder / short
        )
        if card.model_dump() != checked.model_dump():  # `==` also compares the read clusters.tsv
            sys.exit(f"{name}: the card changed while it was read; run the script again")
        manifests: dict[str, bytes] = {}
        for variant in card.variants.values():
            if variant.manifest is None:
                continue
            if Path(variant.manifest.path).as_posix() in CARD_ONLY:
                sys.exit(f"{name}: {variant.manifest.path} is a file name of the card repository")
            data = (args.folder / short / variant.manifest.path).read_bytes()
            if hashlib.sha256(data).hexdigest() != variant.manifest.sha256:
                sys.exit(f"{name}: {variant.manifest.path} changed while it was read")
            manifests[Path(variant.manifest.path).as_posix()] = data  # as the Hub names it
        for file, digest in _listed_files(card).items():
            data = (args.folder / short / file).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                sys.exit(f"{name}: {file} changed while it was read")
            manifests[Path(file).as_posix()] = data
        cards[name] = (card, card_bytes, manifests)

    # of this catalog only: the ones of a user's own catalogs are not for the public page
    root = args.folder.parent
    names = load_names(root)
    protocols = dataset_protocols(
        map(Protocol.load, sorted((root / "protocols").glob("*/*.yaml"))), names
    )
    api = HfApi()
    for name, (card, card_bytes, manifests) in sorted(cards.items()):
        ref = f"{name}@{card.version}"  # a protocol of an earlier version has other splits
        others = [p for p in protocols.get(name, []) if names.same_version(ref, p["dataset"])]
        readme = export_dataset_readme(card, [*_own_protocols(card, args.folder), *others])
        short = name.split("/", 1)[1]
        if (args.folder / short / COPIES).exists():
            readme += (
                f"\n## Identical files\n\nThe groups of identical files of this dataset are in "
                f"[`{COPIES}`]({CATALOG_URL}/{short}/{COPIES}) of the TysirAI catalog.\n"
            )
        HubCard(readme).validate(repo_type="dataset")  # the Hub's own check, before any write
        tags = _tags(api, name)
        if (
            tags is not None
            and card.version in tags
            and _free_tag_of_old_name(api, name, card.version, names, apply=args.apply)
        ):
            tags.remove(card.version)
        if tags is not None and card.version in tags:
            published = {CARD_FILE: card_bytes, **manifests}
            if any(_remote(name, f, card.version) != b for f, b in published.items()):
                sys.exit(f"{name}@{card.version} is published with another card; bump the version")
            head = str(api.dataset_info(name).sha)  # main, read once: card, manifests, README
            if any(_remote(name, f, head) != b for f, b in published.items()):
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
        obsolete: list[str] = []
        parent = None
        if tags is not None:  # exists without this version: only a public card-only repository
            info = api.dataset_info(name, files_metadata=False)
            parent = str(info.sha)
            present = {s.rfilename for s in info.siblings or []}
            earlier, listed = _earlier_card(_remote(name, CARD_FILE, parent))
            old = {  # manifests of the earlier card, with the bytes that card lists
                f
                for f, digest in listed.items()
                if f in present
                and f not in CARD_ONLY
                and hashlib.sha256(_remote(name, f, parent) or b"").hexdigest() == digest
            }
            foreign = present - CARD_ONLY - old  # not written by an earlier card
            extra = sorted(foreign - set(manifests))
            # a file named as a manifest is the one of an interrupted run, or it is not ours
            extra += sorted(
                f for f in foreign & set(manifests) if _remote(name, f, parent) != manifests[f]
            )
            if info.private or extra:
                why = "private" if info.private else f"holds other files {extra}"
                sys.exit(f"{name} exists and is {why}; not published")
            obsolete = sorted(old - set(manifests))
            # only the tag keeps them once main drops them: it must hold the same card and bytes
            kept = earlier in tags and all(
                _remote(name, f, str(earlier)) == _remote(name, f, parent)
                for f in [CARD_FILE, *obsolete]
            )
            if obsolete and not kept:
                sys.exit(f"{name}: the tag {earlier} does not keep {obsolete} as main holds them")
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
                *(CommitOperationAdd(path, data) for path, data in manifests.items()),
                *(CommitOperationDelete(path) for path in obsolete),
            ],
            commit_message=f"Dataset card {name}@{card.version}",
            parent_commit=parent,  # fails if main moved since it was checked
        )
        api.create_tag(name, tag=card.version, revision=commit.oid, repo_type="dataset")


if __name__ == "__main__":
    main()
