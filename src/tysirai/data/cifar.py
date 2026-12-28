"""CIFAR-10 and CIFAR-100 from the binary version of the official archives.

A record of the binary version is one or two label bytes (the last one is the class; CIFAR-100
has its superclass before) and 3,072 pixel bytes: the red, green and blue planes of a 32 x 32 image
(https://www.cs.toronto.edu/~kriz/cifar.html). The Python version of the archives holds pickles,
which can run code, and is not read.

The maker `cifar.binary` writes one PPM file per image, `<split>/<row>-<class>.ppm`: a short header
and the raw pixels, so the bytes are the same on every machine, and the names sorted give the
order of the samples. The label reader `cifar.name` gives the class from the file name.

Built on: tarfile (standard library), numpy.
"""

from __future__ import annotations

import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from tysirai.data.loaders import register_labels
from tysirai.data.makers import register_maker

__all__ = ["make_from_binary", "read_name_labels"]

PIXELS = 3 * 32 * 32
HEADER = b"P6\n32 32\n255\n"


def make_from_binary(
    source: Path, out: Path, *, archive: str, parts: list[str], label_bytes: int = 1
) -> None:
    """The maker `cifar.binary`: the images of the files `parts` of `archive`, in that order. The
    order is a setting, since known copies do not all start with `data_batch_1.bin`."""
    rows = {"train": 0, "test": 0}
    with tarfile.open(source / archive) as tar:
        members = {PurePosixPath(m.name).name: m for m in tar}
        for name in parts:
            split = "test" if name.startswith("test") else "train"
            (out / split).mkdir(exist_ok=True)
            file = tar.extractfile(members[name])
            assert file is not None  # a regular file of an archive with a checked SHA-256
            records = np.frombuffer(file.read(), np.uint8).reshape(-1, label_bytes + PIXELS)
            images = records[:, label_bytes:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            for label, image in zip(records[:, label_bytes - 1], images, strict=True):
                path = out / split / f"{rows[split]:05d}-{label}.ppm"
                path.write_bytes(HEADER + image.tobytes())
                rows[split] += 1


def read_name_labels(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `cifar.name`: the class of each image, from its file name."""
    return {rel: {"label": int(PurePosixPath(rel).stem.split("-")[1])} for rel in rels}


register_maker("cifar.binary", make_from_binary)
register_labels("cifar.name", read_name_labels)
