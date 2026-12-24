"""Lay out the Figshare brain tumor dataset by patient (card `tysirai/Figshare-Brain-Tumor-Cls`).

    python -m tysirai.packs.brain.layout RELEASE OUT

RELEASE is the folder of the unzipped release (the 3,064 files `1.mat` to `3064.mat` and
`cvind.mat`). Each slice file is copied, unchanged, to `OUT/<PID>/<n>.mat`, its patient read
from the file; `cvind.mat` and `README 2024.txt` (or `README_2024.txt`) are copied to OUT. The
files keep their bytes, so their SHA-256 are those of the release. Then `tysirai data scan OUT`
registers the copy.

Built on: the standard library (shutil), the reader of the pack (h5py).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

from tysirai.packs.brain import read_slice

__all__ = ["layout", "main"]

_SLICE = re.compile(r"[0-9]+\.mat")
_KEEP = ("cvind.mat", "README 2024.txt", "README_2024.txt")


def layout(release: Path, out: Path) -> int:
    """Copy the slices of `release` into `out/<PID>/`; the number of slices copied."""
    slices = sorted(
        (p for p in release.iterdir() if _SLICE.fullmatch(p.name)), key=lambda p: int(p.stem)
    )
    if not slices:
        raise FileNotFoundError(f"no slice file (1.mat, 2.mat, ...) in {release}")
    out.mkdir(parents=True, exist_ok=True)
    for path in slices:
        patient = read_slice(path)["patient"]
        if not re.fullmatch(r"[0-9A-Za-z_-]+", patient):
            raise ValueError(f"{path.name}: the patient {patient!r} is not a folder name")
        target = out / patient / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    for name in _KEEP:
        if (release / name).is_file():
            shutil.copyfile(release / name, out / name)
    return len(slices)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("release", type=Path, help="folder of the unzipped release")
    parser.add_argument("out", type=Path, help="folder of the copy by patient")
    args = parser.parse_args(argv)
    n = layout(args.release, args.out)
    print(f"{n} slices in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
