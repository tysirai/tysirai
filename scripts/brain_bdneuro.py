"""Find the Figshare slices in BDNeuro-MRI and write the manifest of the images that are not (#586).

    python scripts/brain_bdneuro.py match RELEASE FIGSHARE_BY_PATIENT SCORES.tsv [--device cuda]
    python scripts/brain_bdneuro.py manifest RELEASE SCORES.tsv MANIFEST.tsv

RELEASE is the unzipped release of BDNeuro-MRI version 9 (train, val, test, one folder per class);
FIGSHARE_BY_PATIENT is the copy of `tysirai/Figshare-Brain-Tumor-Cls@v1`, variant `by-patient`.

1. `match` gives every BDNeuro image four scores against its closest Figshare slice:
   - `plain`: the pixel correlation of the two images as 128 x 128 gray;
   - `flip`: the same after cropping both to the head (the bounding box of the pixels above 10% of
     the maximum), best over the 8 flips and rotations by 90 degrees of the BDNeuro image;
   - `equalized`: as `flip`, after histogram equalization of both images;
   - `inliers`: the 5 closest Figshare slices by the cosine of DINOv2-base embeddings (best over the
     8 flips and rotations) are compared with ORB keypoints (CLAHE, 512 x 512) and a RANSAC
     similarity transform; the score is the largest number of inliers, over the image and its
     mirror.
2. `manifest` keeps the images of the three tumor classes whose four scores are all at most
   `MARGIN` of the largest score of the images of class no_tumor. Figshare has no slice without a
   tumor, so these largest scores are what an image that is no Figshare slice can reach. The
   manifest lists the kept images, all in split `all`, with their SHA-256.

The thresholds come from the no_tumor images only; the kept images were looked at once, the 16
with the highest scores and 16 at random, beside their closest Figshare slice.

Built on: numpy, Pillow, OpenCV (ORB, RANSAC; the `face` extra), torch and transformers (DINOv2),
h5py (the slices of Figshare; the `matlab` extra).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CLASSES = ("meningioma", "glioma", "pituitary")
"""The tumor classes of the release, in the order of brain/figshare@v1."""
NULL = "no_tumor"
SPLITS = ("train", "val", "test")
SCORES = ("plain", "flip", "equalized", "inliers")
MARGIN = 0.93
"""A kept image scores at most this share of the no_tumor maximum on each of the four scores."""
DINO = ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415")
SIZE = 128


def release_files(release: Path) -> list[Path]:
    """The images of the release: `<split>/<class>/<file>.jpg` (or `.jpeg`)."""
    return sorted(
        p
        for p in release.rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg") and p.parts[-3] in SPLITS
    )


def _gray_figshare(folder: Path) -> tuple[list[Path], list[np.ndarray]]:
    from tysirai.packs.brain import read_slice, to_uint8

    files = [f for f in sorted(folder.rglob("*.mat")) if f.name != "cvind.mat"]
    return files, [to_uint8(read_slice(f)["image"]) for f in files]


def _small(gray: np.ndarray, crop: bool, equalize: bool) -> np.ndarray:
    import cv2
    from PIL import Image

    g = np.asarray(gray, dtype=np.uint8)
    if equalize:
        g = cv2.equalizeHist(g)
    if crop:
        ys, xs = np.nonzero(g > 0.1 * g.max())
        if len(ys) > 100:
            g = g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    image = Image.fromarray(g.astype(np.float32)).resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1)
    x = x - x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def _turns(x: np.ndarray) -> list[np.ndarray]:
    """The 8 flips and rotations by 90 degrees of a batch `(N, H, W)`."""
    out = []
    for t in range(8):
        y = np.rot90(x, k=t % 4, axes=(1, 2))
        out.append(np.ascontiguousarray(y[:, :, ::-1] if t >= 4 else y))
    return out


def _correlation(b: list[np.ndarray], f: list[np.ndarray], crop: bool, equalize: bool, turns: bool):
    """The best correlation of each BDNeuro image with a Figshare slice, and that slice."""
    fig = _unit(np.stack([_small(g, crop, equalize) for g in f]))
    ours = np.stack([_small(g, crop, equalize) for g in b])
    best, where = np.full(len(b), -1.0), np.zeros(len(b), dtype=int)
    for x in _turns(ours) if turns else [ours]:
        c = _unit(x) @ fig.T
        up = c.max(1) > best
        best[up], where[up] = c.max(1)[up], c.argmax(1)[up]
    return best, where


def _embed(grays: list[np.ndarray], model: Any, device: str) -> Any:
    import torch
    from PIL import Image

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for k in range(0, len(grays), 64):
        rgb = [
            np.asarray(Image.fromarray(g).convert("RGB").resize((224, 224), Image.BICUBIC))
            for g in grays[k : k + 64]
        ]
        x = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            e = model(pixel_values=((x - mean) / std).to(device)).pooler_output.float()
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out)


def _inliers(b: list[np.ndarray], f: list[np.ndarray], device: str):
    """The most ORB inliers of each BDNeuro image with one of its 5 closest Figshare slices."""
    import cv2
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(DINO[0], revision=DINO[1]).to(device).eval()
    fig = _embed(f, model, device)
    sims = None
    for t in range(8):  # one image at a time: the images of the release are of many sizes
        s = _embed([_turns(g[None])[t][0] for g in b], model, device) @ fig.T
        sims = s if sims is None else torch.maximum(sims, s)
    candidates = sims.topk(5, dim=1).indices.numpy()
    orb, clahe = cv2.ORB_create(nfeatures=1000), cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def features(g: np.ndarray) -> Any:
        return orb.detectAndCompute(clahe.apply(cv2.resize(g, (512, 512))), None)

    def count(a: Any, c: Any) -> int:
        (ka, da), (kc, dc) = a, c
        if da is None or dc is None or len(ka) < 8 or len(kc) < 8:
            return 0
        pairs = matcher.knnMatch(da, dc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 6:
            return 0
        src = np.float32([ka[m.queryIdx].pt for m in good])
        dst = np.float32([kc[m.trainIdx].pt for m in good])
        _, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0
        )
        return 0 if mask is None else int(mask.sum())

    fig_features = [features(g) for g in f]
    best, where = np.zeros(len(b), dtype=int), np.zeros(len(b), dtype=int)
    for i, g in enumerate(b):
        mine = (features(g), features(np.ascontiguousarray(g[:, ::-1])))
        for j in candidates[i]:
            n = max(count(m, fig_features[j]) for m in mine)
            if n > best[i]:
                best[i], where[i] = n, j
    return best, where


def cmd_match(options: argparse.Namespace) -> None:
    from PIL import Image

    release = Path(options.release)
    files = release_files(release)
    b = [np.asarray(Image.open(p).convert("L")) for p in files]
    fig_files, f = _gray_figshare(Path(options.figshare))
    print(len(files), "BDNeuro images,", len(f), "Figshare slices", flush=True)
    found = {
        "plain": _correlation(b, f, crop=False, equalize=False, turns=False),
        "flip": _correlation(b, f, crop=True, equalize=False, turns=True),
        "equalized": _correlation(b, f, crop=True, equalize=True, turns=True),
    }
    print("correlations done", flush=True)
    found["inliers"] = _inliers(b, f, options.device)
    with open(options.scores, "w", encoding="utf-8", newline="\n") as out:
        out.write("path\tclass\t" + "\t".join(f"{s}\t{s}_figshare" for s in SCORES) + "\n")
        for i, p in enumerate(files):
            cells = []
            for s in SCORES:
                value, j = found[s][0][i], found[s][1][i]
                cells += [f"{value:.4f}" if s != "inliers" else str(int(value)),
                          fig_files[j].relative_to(options.figshare).as_posix()]  # fmt: skip
            out.write(
                f"{p.relative_to(release).as_posix()}\t{p.parts[-2]}\t" + "\t".join(cells) + "\n"
            )
    print("scores", options.scores)

    """The tumor rows with all scores at most `MARGIN` of the no_tumor maxima, and the maxima."""
    """The tumor rows whose scores are all at most `MARGIN` of the no_tumor maxima, and those maxima."""
    null = [r for r in rows if r["class"] == NULL]
    if not null:
        raise SystemExit("no image of class no_tumor: the thresholds cannot be set")
    top = {s: max(float(r[s]) for r in null) for s in SCORES}
    kept = [
        r
        for r in rows
        if r["class"] in CLASSES and all(float(r[s]) <= MARGIN * top[s] for s in SCORES)
    ]
    return kept, top


def cmd_manifest(options: argparse.Namespace) -> None:
    import csv
    from collections import Counter

    with open(options.scores, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    kept, top = keep(rows)
    tumors = sum(r["class"] in CLASSES for r in rows)
    print("no_tumor maxima", {s: round(v, 4) for s, v in top.items()})
    print(f"kept {len(kept)} of {tumors} tumor images", dict(Counter(r["class"] for r in kept)))
    print("by release split", dict(Counter(r["path"].split("/")[0] for r in kept)))
    with open(options.manifest, "w", encoding="utf-8", newline="\n") as out:
        out.write("split\tpath\tsha256\n")
        for r in sorted(kept, key=lambda r: r["path"]):
            digest = hashlib.sha256(Path(options.release, r["path"]).read_bytes()).hexdigest()
            out.write(f"all\t{r['path']}\t{digest}\n")
    print("manifest", options.manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("match")
    p.add_argument("release")
    p.add_argument("figshare")
    p.add_argument("scores")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("manifest")
    p.add_argument("release")
    p.add_argument("scores")
    p.add_argument("manifest")
    options = parser.parse_args()
    {"match": cmd_match, "manifest": cmd_manifest}[options.command](options)


if __name__ == "__main__":
    main()
