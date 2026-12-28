"""Brain pack: tumor type on 2D MRI slices (#586).

Two label readers. The first is for the copy of the catalog card `tysirai/Figshare-Brain-Tumor-Cls`:
`brain.figshare` reads the slices of the brain tumor dataset of Cheng et al. (figshare,
version 8, 2024; PLoS ONE 2015). Each slice is a MATLAB v7.3 file (HDF5) with a struct
`cjdata`: `image` (int16, 512 x 512 for most slices), `label` (1 meningioma, 2 glioma,
3 pituitary tumor), `PID` (the patient), `tumorBorder` and `tumorMask`. The reader gives:

1. `image`: the slice as an 8-bit RGB image, by the conversion of the README of the release
   (`uint8(255/(max-min)*(im-min))`, MATLAB rounding, the gray value in the three channels);
2. `tumor`: 0 meningioma, 1 glioma, 2 pituitary tumor (the `label` of the file minus one);
3. `patient`: the `PID` of the file.

The card reads the copy made by `python -m tysirai.packs.brain.layout RELEASE OUT`, which puts
each file of the release, unchanged, in the folder of its patient (`<PID>/<n>.mat`), so that
the sample id names the patient and the board resamples whole patients. A file whose patient
is not its folder is refused.

The second, `brain.bdneuro`, is for the copy of `tysirai/BDNeuro-Brain-Tumor-Cls`, the release of
BDNeuro-MRI (Mendeley Data, version 9): `<split>/<class>/<file>.jpg`. It gives `image`, the file as
an RGB image (the release mixes gray, RGB and RGBA files), and `tumor`, the class folder as an
index into `TUMORS`. Images of the folder `no_tumor` have no labels.

The encoder node of the RadImageNet ResNet-50 is in `tysirai.packs.brain.nodes`.

Built on: h5py (the `matlab` extra), numpy, Pillow; the node: torchvision, torch.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

from tysirai.core.taxonomy import register_taxonomy
from tysirai.data.images import rgb
from tysirai.data.loaders import register_labels

register_taxonomy(files("tysirai.packs.brain") / "taxonomy.yaml")

from tysirai.packs.brain import nodes as nodes  # noqa: E402  (registers the nodes)

__all__ = ["TUMORS", "read_bdneuro", "read_figshare", "read_slice"]

TUMORS = ("meningioma", "glioma", "pituitary")
"""The classes of `tumor`, in the order of the `label` of the release (1, 2, 3)."""


def read_slice(path: Path) -> dict[str, Any]:
    """The fields of one slice file of the release: `image` (int16, rows x columns), `label` and
    `patient`."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the brain pack needs h5py: pip install 'tysirai[matlab]'") from exc
    import numpy as np

    with h5py.File(path, "r") as f:
        data = f["cjdata"]
        # MATLAB writes its arrays column first, so the HDF5 copy is the transpose
        image = np.asarray(data["image"]).T
        label = int(np.asarray(data["label"]).ravel()[0])
        patient = "".join(chr(int(c)) for c in np.asarray(data["PID"]).ravel())
    if label not in (1, 2, 3):
        raise ValueError(f"{path}: label {label}, not 1 to 3")
    if not patient:
        raise ValueError(f"{path}: no PID")
    return {"image": image, "label": label, "patient": patient}


def to_uint8(image: Any) -> Any:
    """The conversion of the README of the release, `uint8(255/(max-min)*(im-min))`: MATLAB
    rounds half away from zero (the values are not negative here) and saturates."""
    import numpy as np

    im = image.astype(np.float64)
    low, high = im.min(), im.max()
    if high == low:
        return np.zeros(im.shape, np.uint8)
    return np.clip(np.floor(255.0 / (high - low) * (im - low) + 0.5), 0, 255).astype(np.uint8)


def read_figshare(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `brain.figshare`: the image, the tumor type and the patient of each slice
    file `<PID>/<n>.mat` of the copy."""
    import numpy as np
    from PIL import Image

    out: dict[str, dict[str, Any]] = {}
    for rel in rels:
        path = PurePosixPath(rel)
        if path.suffix != ".mat" or path.name == "cvind.mat":
            continue
        found = read_slice(root / rel)
        if path.parent.name != found["patient"]:
            raise ValueError(f"{rel}: the file is of patient {found['patient']}, not of its folder")
        gray = to_uint8(found["image"])
        out[rel] = {
            "image": Image.fromarray(np.stack([gray] * 3, axis=-1)),
            "tumor": found["label"] - 1,
            "patient": found["patient"],
        }
    return out


register_labels("brain.figshare", read_figshare)


def read_bdneuro(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `brain.bdneuro`: the image and the tumor type of each file
    `<split>/<class>/<file>` of a BDNeuro-MRI copy; the class folder `no_tumor` has no labels."""
    from PIL import Image

    index = {name: i for i, name in enumerate(TUMORS)}
    out: dict[str, dict[str, Any]] = {}
    for rel in rels:
        folder = PurePosixPath(rel).parent.name
        if folder in index:
            with Image.open(root / rel) as image:
                out[rel] = {"image": rgb(image, rel), "tumor": index[folder]}
    return out


register_labels("brain.bdneuro", read_bdneuro)
