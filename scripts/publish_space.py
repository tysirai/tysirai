"""Publish the code of a leaderboard Space from this repository to Hugging Face.

    python scripts/publish_space.py [--folder boards/spaces/str] [--space tysirai/STR-Leaderboard]
                                    [--prune] [--dry-run]

The folder is uploaded as it is (its README.md holds the Space configuration). The Space is
created public (Gradio) if it does not exist. Files of the Space that are not in the folder are
listed first: they are deleted only with `--prune`, and otherwise the script stops, so a Space
with other files is never emptied by mistake. `--dry-run` lists what would be uploaded and
deleted. The token is read from `HF_TOKEN` or the login of huggingface_hub.

A Space exists only on Hugging Face, so this maintainer script calls huggingface_hub directly,
as `str_models.py` and `str_datasets.py` do; the package reaches hosts through
`tysirai.hosts`.

Built on: huggingface_hub.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

KEPT = {".gitattributes"}
"""Files of the Hub that are never deleted."""


def local_files(folder: Path) -> list[str]:
    return sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--folder", type=Path, default=Path("boards/spaces/str"))
    parser.add_argument("--space", default="tysirai/STR-Leaderboard")
    parser.add_argument("--message", default="Update the Space from the TysirAI repository")
    parser.add_argument("--prune", action="store_true", help="Delete Space files not in folder.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not (args.folder / "README.md").is_file() or not (args.folder / "app.py").is_file():
        parser.error(f"{args.folder} has no README.md and app.py")
    files = local_files(args.folder)
    api = HfApi()
    try:
        remote = set(api.list_repo_files(args.space, repo_type="space"))
    except RepositoryNotFoundError:
        remote = None
    extra = sorted((remote or set()) - set(files) - KEPT)
    state = "new Space" if remote is None else f"{len(remote)} files on the Space"
    print(f"{args.space} ({state}): upload {len(files)} files: {', '.join(files)}")
    if extra:
        print(f"not in the folder: {', '.join(extra)}")
    if args.dry_run:
        return
    if extra and not args.prune:
        sys.exit("stopped: the Space has files that are not in the folder (--prune deletes them)")
    if remote is None:
        api.create_repo(args.space, repo_type="space", space_sdk="gradio", private=False)
    info = api.create_commit(
        repo_id=args.space,
        repo_type="space",
        commit_message=args.message,
        operations=[
            *(CommitOperationAdd(path, args.folder / path) for path in files),
            *(CommitOperationDelete(path) for path in extra),
        ],
    )
    print(f"published {info.oid}")


if __name__ == "__main__":
    main()
