# Face detection results

Results of the four face detectors of v0.0.8 on `face/wider@v1`, the 3,226 images of the WIDER
FACE validation set ([protocols](../../reference/protocols.md), [face nodes](index.md), Section 4). The
detectors are existing models, run through OpenCV's DNN module from pinned ONNX files; no model
is trained here. The board is `catalog/boards/face-detection.yaml`, shown in the Space
[tysirai/Face-Detection-Leaderboard](https://huggingface.co/spaces/tysirai/Face-Detection-Leaderboard).

## 1. Results

AP in percent at an IoU of 0.5, as the official evaluation of WIDER FACE. The rank follows AP
on the Hard subset; the interval is the 95% percentile bootstrap of the images (1,000
resamples, seed 0), and the rank group comes from the paired bootstrap of the difference
([leaderboards](../../reference/leaderboards.md), Section 4). Each model is in its own group.

| Rank | Model | AP Easy | AP Medium | AP Hard | 95% interval (Hard) | Weights (MB) |
|---:|---|---:|---:|---:|---|---:|
| 1 | CenterFace-FaceDet | 92.26 | 91.05 | 79.05 | 77.21 to 80.94 | 7.18 |
| 2 | YuNet-FaceDet | 88.44 | 86.57 | 75.04 | 73.17 to 76.80 | 0.22 |
| 3 | RetinaFace-MobileNet0.25-FaceDet | 90.75 | 88.17 | 73.69 | 71.69 to 75.69 | 1.66 |
| 4 | UltraLight-RFB640-FaceDet | 85.45 | 82.26 | 58.72 | 55.88 to 61.49 | 1.51 |

Parameters and FLOPs are not given: torch does not count them inside a network run by OpenCV.
The weights are the size of the ONNX file.

## 2. Comparison with the published values

Each model runs at the test setting of the evaluation its authors report, single scale and
without flipping. The published values below were checked against their sources.

| Model | Ours (Easy / Medium / Hard) | Published | Source |
|---|---|---|---|
| YuNet | 88.44 / 86.57 / 75.04 | 88.44 / 86.56 / 75.03 | opencv_zoo README at commit eb9f4f2d |
| RetinaFace MobileNet-0.25 | 90.75 / 88.17 / 73.69 | 90.70 / 88.12 / 73.82 | yakhyo/retinaface-pytorch README at commit 59c47058, table "Original image size" |
| CenterFace | 92.26 / 91.05 / 79.05 | 92.2 / 91.1 / 78.2 | the paper (arXiv:1911.03599), Section 4.2, single inference on the original image |
| Ultra-Light RFB-640 | 85.45 / 82.26 / 58.72 | 85.5 / 82.2 / 57.9 | Linzaer README at commit dffdddda, input 640 x 480 |

1. YuNet gives the published values to within 0.01 points. RFB-640 gives them to within 0.06
   points on Easy and Medium, and 0.82 points higher on Hard. The cause of the Hard difference
   is not known: the README gives the input size but not the version of the code or of the
   evaluation that produced its table, and the same evaluation gives the YuNet values to within
   0.01.
2. RetinaFace is within 0.13 points; the weights are the ONNX export of the
   `yakhyo/retinaface-pytorch` checkpoint, mirrored as `tysirai/RetinaFace-MobileNet0.25-ONNX`.
3. CenterFace is 0.85 points higher on Hard than the paper; the cause is not known. The README of the repository gives
   93.5 / 92.4 / 87.5, but with flipping, several scales and box voting, which the board does
   not use.

## 3. Test settings

| Model | Input | Score threshold | NMS threshold | Other |
|---|---|---:|---:|---|
| YuNet | the image at its own size | 0.3 | 0.45 | setting of the opencv_zoo evaluation |
| RetinaFace | the image at its own size | 0.02 | 0.4 | at most 750 faces after NMS |
| CenterFace | resized to the next multiple of 32 | 0.05 | 0.3 | |
| RFB-640 | resized to 640 x 480 | 0.1 | 0.3 | 800 candidates, at most 400 faces (the repository's WIDER FACE script) |

These thresholds are low on purpose: AP needs the low-score detections. For use on new images,
the node defaults are higher ([face nodes](index.md), Section 4).

## 4. Data and terms

1. The four detectors were trained by their authors on the WIDER FACE training set, as their
   cards state. WIDER FACE is CC BY-NC-ND 4.0 (the Hugging Face card of `CUHK-CSE/wider_face`).
2. The board publishes the predictions without labels and without images.

## 5. Reproduce

With a local copy of WIDER FACE val (the card `tysirai/WIDER-FACE-Detection@v1` says which
file to download and gives the hashes), registered with `tysirai data scan`
([datasets](../../guides/data.md)):

```bash
pip install "tysirai[face,vision,data]>=0.0.8"
tysirai data scan /path/to/wider-face   # the folder that holds WIDER_val
tysirai evaluate tysirai/YuNet-FaceDet@v1 --protocol face/wider@v1 --device cpu
tysirai evaluate tysirai/RetinaFace-MobileNet0.25-FaceDet@v1 --protocol face/wider@v1 --device cpu
tysirai evaluate tysirai/CenterFace-FaceDet@v1 --protocol face/wider@v1 --device cpu
tysirai evaluate tysirai/UltraLight-RFB640-FaceDet@v1 --protocol face/wider@v1 --device cpu
```

The board specification is in the catalog, which the package does not install. The board is
built from a clone of the repository with its catalog submodule:

```bash
git clone --recurse-submodules --branch v0.0.8 https://github.com/tysirai/tysirai tysirai-v0.0.8
tysirai leaderboard build tysirai-v0.0.8/catalog/boards/face-detection.yaml --out face-board
```

The model folders were made by `scripts/face_detectors.py` (`configs`, then `stage`).
