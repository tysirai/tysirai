"""Learn the BSIF filters of `texture.Histograms@1` and write `src/tysirai/nodes/bsif_9x9_8.npy`.

As Kannala and Rahtu (2012): random patches of natural images, minus their mean, are reduced to 8
dimensions by PCA whitening, then rotated by ICA. The patches come from photographs in the public
domain or under CC0 that scikit-image distributes, so the filters are not those of the authors.
The file is part of `@1`: running this again with other library versions can change it, and a
changed file needs a new node version.

    python scripts/texture_bsif_filters.py
"""

from pathlib import Path

import numpy as np
from skimage import color, data
from sklearn.decomposition import FastICA

SIZE, BITS, PATCHES = 9, 8, 50_000
rng = np.random.default_rng(0)
images = [data.astronaut(), data.camera(), data.coffee(), data.chelsea(), data.rocket()]
gray = [color.rgb2gray(i) * 255 if i.ndim == 3 else i.astype(float) for i in images]
patches = []
for image in gray:
    for y, x in zip(
        rng.integers(0, image.shape[0] - SIZE, PATCHES // len(gray)),
        rng.integers(0, image.shape[1] - SIZE, PATCHES // len(gray)),
        strict=True,
    ):
        patches.append(image[y : y + SIZE, x : x + SIZE].ravel())
x = np.array(patches)
x -= x.mean(1, keepdims=True)
ica = FastICA(BITS, whiten="unit-variance", random_state=0, max_iter=2000, tol=1e-5).fit(x)
bank = ica.components_.reshape(BITS, SIZE, SIZE)
bank -= bank.mean((1, 2), keepdims=True)
bank /= np.linalg.norm(bank, axis=(1, 2), keepdims=True)
out = Path(__file__).parents[1] / "src" / "tysirai" / "nodes" / "bsif_9x9_8.npy"
np.save(out, bank.astype(np.float32))
print(f"{out.name}: {bank.shape}, {ica.n_iter_} iterations")
