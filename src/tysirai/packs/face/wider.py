"""Labels of the WIDER FACE validation set, read from the files of its evaluation.

The label reader `face.wider` gives, for each image of a copy of `WIDER_val`, the face boxes
(`x, y, w, h`) of `wider_face_val.mat` and the faces of the Easy, Medium and Hard subsets
(0-based indices into the boxes) of `wider_easy_val.mat`, `wider_medium_val.mat` and
`wider_hard_val.mat`. These are the ground-truth files of the official evaluation tools; they
are not in the Hugging Face copy of WIDER FACE, so they are read from the copy in
biubug6/Pytorch_Retinaface (`widerface_evaluate/ground_truth`) at a pinned commit, downloaded
once and checked against their SHA-256. They are `.mat` files read with `scipy.io.loadmat`,
which reads data only. An image is matched by its event folder and file name, so the copy may
sit in any folder.

Built on: scipy, numpy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tysirai.data.loaders import register_labels
from tysirai.hosts.pinned import fetch_pinned

__all__ = ["SUBSETS", "WIDER_FILES", "read_wider"]

WIDER_REPOSITORY = "biubug6/Pytorch_Retinaface"
WIDER_REVISION = "b984b4b775b2c4dced95c1eadd195a5c7d32a60b"
WIDER_FILES = {
    "all": (
        "widerface_evaluate/ground_truth/wider_face_val.mat",
        "1dfe6a9853950f9dde256b5e8bb75d8f272e6bc02a15ae1968f5a9b883f458cb",
    ),
    "easy": (
        "widerface_evaluate/ground_truth/wider_easy_val.mat",
        "c2fb672d16f75653eb89fb8bc437a7d060896a71cd7a65c1a5a3e4479024099c",
    ),
    "medium": (
        "widerface_evaluate/ground_truth/wider_medium_val.mat",
        "4a031970bc132cef5cfacd05068aabcf4fe15d4a31a1e9f4f00eb134fdf449c1",
    ),
    "hard": (
        "widerface_evaluate/ground_truth/wider_hard_val.mat",
        "bb1af19dc5bc4dd9517dd8ae8096326c68175f2c3411763bdd4f23fa98638b78",
    ),
}
SUBSETS = ("easy", "medium", "hard")


def _mat(key: str) -> dict[str, Any]:
    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the WIDER FACE labels need scipy: pip install 'tysirai[face]'") from exc
    path, sha256 = WIDER_FILES[key]
    data: dict[str, Any] = loadmat(fetch_pinned(WIDER_REPOSITORY, WIDER_REVISION, path, sha256))
    return data


def ground_truth() -> dict[str, dict[str, list[Any]]]:
    """`event/file` (without `.jpg`) to its `faces` and the faces of each subset."""
    full = _mat("all")
    subsets = {name: _mat(name)["gt_list"] for name in SUBSETS}
    out: dict[str, dict[str, list[Any]]] = {}
    for e, event in enumerate(full["event_list"]):
        name = str(event[0][0])
        files, boxes = full["file_list"][e][0], full["face_bbx_list"][e][0]
        for j in range(len(files)):
            entry: dict[str, list[Any]] = {"faces": boxes[j][0].astype(float).tolist()}
            for subset, lists in subsets.items():  # 1-based in the files
                entry[subset] = [int(k) - 1 for k in lists[e][0][j][0].ravel()]
            out[f"{name}/{files[j][0][0]}"] = entry
    return out


def read_wider(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `face.wider`: labels of the images of a WIDER FACE validation copy."""
    truth = ground_truth()
    out = {}
    for rel in rels:
        path = Path(rel)
        key = f"{path.parent.name}/{path.stem}"
        if key in truth:
            out[rel] = truth[key]
    return out


register_labels("face.wider", read_wider)
