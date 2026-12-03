"""Publish the code of a leaderboard Space from this repository to Hugging Face.

    python scripts/publish_space.py [--folder boards/spaces/str] [--space tysirai/STR-Leaderboard]

The folder is uploaded as it is (its README.md holds the Space configuration); files of the
Space that are not in the folder are deleted, so the Space always matches the repository. The
Space is created (Gradio, public) if it does not exist. The token is read from `HF_TOKEN` or
the login of huggingface_hub. Use `--dry-run` to list the files without uploading.

Built on: huggingface_hub.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

IGNORE = ["__pycache__/*", "*.pyc", ".gradio/*", "flagged/*"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--folder", type=Path, default=Path("boards/spaces/str"))
    parser.add_argument("--space", default="tysirai/STR-Leaderboard")
    parser.add_argument("--message", default="Update the Space from the TysirAI repository")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not (args.folder / "README.md").is_file() or not (args.folder / "app.py").is_file():
        parser.error(f"{args.folder} has no README.md and app.py")
    files = sorted(
        p.relative_to(args.folder).as_posix()
        for p in args.folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    print(f"{args.space}: {len(files)} files: {', '.join(files)}")
    if args.dry_run:
        return
    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", exist_ok=True)
    info = api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=args.folder,
        commit_message=args.message,
        ignore_patterns=IGNORE,
        delete_patterns=["*"],  # files removed from the folder are removed from the Space
    )
    print(f"published {info.oid}")


if __name__ == "__main__":
    main()
