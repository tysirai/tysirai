"""The published ids of the files of a local copy, to join the age board predictions.

    python -m tysirai.packs.age.ids tysirai/UTKFace-Age@v1 <root of the copy>

When its specification sets `sample_ids: sha256`, the age board names each sample by
`hashed_id` of the card and the path of the file in the copy
(`part1/10_0_0_20170104013211746.jpg`), so the published files hold no file name. This prints
`<id> "<path>"` (the path as a JSON string) for every file under the root, the root being the
folder in which the official release was extracted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tysirai.runs.leaderboard.build import hashed_id


def ids(dataset: str, root: Path) -> dict[str, str]:
    """The published id of each file under `root`, by its path relative to it (with `/`)."""
    paths = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return {path: hashed_id(dataset, path) for path in paths}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not Path(argv[1]).is_dir():
        print("usage: python -m tysirai.packs.age.ids <card> <root of the copy>", file=sys.stderr)
        return 2
    for path, sample in ids(argv[0], Path(argv[1])).items():
        print(sample, json.dumps(path))  # a JSON string: no control character reaches the terminal
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
