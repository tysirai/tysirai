"""Publish the code of a leaderboard Space from this repository to Hugging Face.

    python scripts/publish_space.py [--folder boards/spaces/str] [--space tysirai/STR-Leaderboard]
                                    [--prune] [--dry-run]

The files of the folder tracked by git are uploaded (its README.md holds the Space
configuration); untracked and ignored files and symbolic links are never uploaded. The commit
is bound to the Space revision that was listed, so it fails if the Space changed meanwhile.
The Space is created public (Gradio) if it does not exist. Files of the Space that are not
in the folder are listed first: they are deleted only with `--prune`, and otherwise the script
stops, so a Space with other files is never emptied by mistake. `--dry-run` lists what would be
uploaded and deleted. The token is read from `HF_TOKEN` or the login of huggingface_hub.

A Space exists only on Hugging Face, so this maintainer script calls huggingface_hub directly,
as `str_models.py` and `str_datasets.py` do; the package reaches hosts through
`tysirai.hosts`.

Built on: huggingface_hub.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

KEPT = {".gitattributes"}
"""Files of the Hub that are never deleted."""


def tracked(folder: Path) -> set[str]:
    """Files of the folder tracked by git, relative to the folder."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", "."], cwd=folder, capture_output=True, check=True
    ).stdout
    return {name for name in out.decode("utf-8").split(chr(0)) if name}


def local_files(folder: Path) -> list[str]:
    """The files to publish: tracked by git (so no untracked or ignored file is uploaded),
    regular files, not symbolic links."""
    names = tracked(folder)
    links = sorted(n for n in names if (folder / n).is_symlink())
    if links:
        sys.exit(f"stopped: symbolic links are not published: {', '.join(links)}")
    return sorted(n for n in names if (folder / n).is_file())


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
        info = api.space_info(args.space)
        remote: set[str] | None = {s.rfilename for s in info.siblings or []}
        parent = info.sha  # the commit is refused if the Space changed after this listing
    except RepositoryNotFoundError:
        remote, parent = None, None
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
    commit = api.create_commit(
        repo_id=args.space,
        repo_type="space",
        commit_message=args.message,
        parent_commit=parent,
        operations=[
            *(CommitOperationAdd(path, args.folder / path) for path in files),
            *(CommitOperationDelete(path) for path in extra),
        ],
    )
    print(f"published {commit.oid}")


if __name__ == "__main__":
    main()
