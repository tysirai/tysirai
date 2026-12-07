"""Publish the code of a leaderboard Space from this repository to Hugging Face.

    python scripts/publish_space.py [--folder boards/spaces/str] [--space tysirai/STR-Leaderboard]
                                    [--shared boards/spaces/common] [--prune] [--dry-run]

A Space is its folder (README.md, index.html, config.js) plus the shared page code of
`--shared` (board.js, app.js, style.css); a file of the folder replaces a shared file of the
same name. Both folders must be in the same git repository (they are read at one commit), and
every local file the page loads (`src` and `href`) must be among the files. `--space` defaults
to tysirai/STR-Leaderboard only for the STR folder; any other folder must name its Space.

The files of the folder tracked by git are uploaded as they are in the last commit (read with
`git show`, not from the working tree), and a file that differs from that commit stops the
publication; the commit is named in the message of the Space commit (its README.md holds the Space
configuration); untracked and ignored files and symbolic links are never uploaded. The commit
is bound to the Space revision that was listed, so it fails if the Space changed meanwhile.
The Space is created public (static) if it does not exist. Files of the Space that are not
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
import os
import posixpath
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

KEPT = {".gitattributes"}
"""Files of the Hub that are never deleted."""
REQUIRED = {"README.md", "index.html"}
"""Files a Space folder must publish (configuration and page)."""


def _git_bytes(folder: Path, *args: str) -> bytes:
    """Run git in the folder, without the GIT_* variables of the caller (which could point
    git at another index or repository)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", *args], cwd=folder, env=env, capture_output=True, check=True
    ).stdout


def _git(folder: Path, *args: str) -> str:
    return _git_bytes(folder, *args).decode("utf-8")


DEFAULT_FOLDER = Path("boards/spaces/str")
DEFAULT_SPACE = "tysirai/STR-Leaderboard"


def toplevel(folder: Path) -> str:
    """The root of the git repository of the folder."""
    return _git(folder, "rev-parse", "--show-toplevel").strip()


class _References(HTMLParser):
    """`src` and `href` values of the elements of a page (comments are not elements)."""

    def __init__(self) -> None:
        super().__init__()
        self.values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.values += [v for k, v in attrs if k in ("src", "href") and v]


def page_files(page: bytes) -> set[str]:
    """Local files a page loads, as paths of the Space: `src` and `href` values without a
    scheme or host, without query and fragment, `./` resolved."""
    parser = _References()
    parser.feed(page.decode("utf-8"))
    out = set()
    for value in parser.values:
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path:  # another host, or an anchor
            continue
        out.add(posixpath.normpath(url.path.lstrip("/")))
    return out


def head(folder: Path) -> str:
    """The commit that is published."""
    return _git(folder, "rev-parse", "HEAD").strip()


def committed(folder: Path, revision: str, name: str) -> bytes:
    """The content of a file of the folder at a commit (not the working tree)."""
    return _git_bytes(folder, "show", f"{revision}:./{name}")


def tracked(folder: Path) -> set[str]:
    """Files of the folder tracked by git, relative to the folder."""
    return {name for name in _git(folder, "ls-files", "-z", "--", ".").split(chr(0)) if name}


def changed(folder: Path) -> list[str]:
    """Files of the folder that differ from the last commit (modified, added or untracked)."""
    lines = _git(folder, "status", "--porcelain", "--untracked-files=no", "--", ".")
    return sorted(line[3:] for line in lines.splitlines() if line.strip())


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
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--space", help=f"default {DEFAULT_SPACE}, for {DEFAULT_FOLDER} only")
    parser.add_argument("--shared", type=Path, default=Path("boards/spaces/common"))
    parser.add_argument("--message", default="Update the Space from the TysirAI repository")
    parser.add_argument("--prune", action="store_true", help="Delete Space files not in folder.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.space is None:  # another folder must not replace the STR page by default
        if args.folder.resolve() != DEFAULT_FOLDER.resolve():
            parser.error(f"--space is required for a folder other than {DEFAULT_FOLDER}")
        args.space = DEFAULT_SPACE
    if toplevel(args.shared) != toplevel(args.folder):
        parser.error("--shared must be in the git repository of --folder (one commit is read)")
    own = local_files(args.folder)
    source = {name: args.shared for name in local_files(args.shared)}
    source |= {name: args.folder for name in own}  # the folder replaces a shared file
    files = sorted(source)
    missing = sorted(REQUIRED - set(own))
    if missing:
        parser.error(f"{args.folder}: required files not tracked by git: {', '.join(missing)}")
    revision = head(args.folder)  # the contents are read from this commit
    edited = changed(args.folder) + changed(args.shared)
    if edited:  # only the committed revision is published
        sys.exit(f"stopped: files differ from the last commit: {', '.join(edited)}")
    absent = sorted(page_files(committed(args.folder, revision, "index.html")) - set(files))
    if absent:
        sys.exit(f"stopped: the page loads files that are not published: {', '.join(absent)}")
    # every file is read before any Hub call, so a failed read never leaves an empty Space
    contents = {path: committed(source[path], revision, path) for path in files}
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
        api.create_repo(args.space, repo_type="space", space_sdk="static", private=False)
        info = api.space_info(args.space)
        extra = sorted({s.rfilename for s in info.siblings or []} - set(files) - KEPT)
        if extra and not args.prune:
            sys.exit(f"stopped: the new Space already has other files: {', '.join(extra)}")
        parent = info.sha  # the first commit is bound to the revision just created
    commit = api.create_commit(
        repo_id=args.space,
        repo_type="space",
        commit_message=f"{args.message} (tysirai {revision[:12]})",
        parent_commit=parent,
        operations=[
            *(CommitOperationAdd(path, contents[path]) for path in files),
            *(CommitOperationDelete(path) for path in extra),
        ],
    )
    print(f"published {commit.oid}")


if __name__ == "__main__":
    main()
