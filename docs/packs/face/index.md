# Face nodes

The face pack (`tysirai.packs.face`) detects, aligns and crops faces. Version 1 of the nodes
keeps one face per image: the age protocols start from the original photos, and a prefix graph
detects the face, aligns it and crops it, so every age model is evaluated on the same crops.
Version 2 keeps every face of an image (Section 3). The nodes need the `face` extra:
`pip install 'tysirai[face]'` (OpenCV).

**Example.** The [face folder of tysirai/examples](https://github.com/tysirai/examples/tree/main/face) runs four published face detectors on one image with faces at five sizes and five rotations, and compares what they find. It installs a pinned release and opens in Colab.

## 1. `face.YuNetDetector@1`

Detects faces with YuNet through OpenCV's `FaceDetectorYN` and keeps one face per image.

| Port | Type | Content |
|---|---|---|
| in `images` | `B, 3, H, W` uint8, or a list of `3, H, W` | RGB images of any size |
| out `boxes` | `B, 4` | box `x, y, w, h` in pixels of the input image |
| out `landmarks` | `B, 5, 2` | eye on the left of the image, other eye, nose tip, mouth corner on the left, mouth corner on the right, as `x, y` |
| out `scores` | `B` | detection score |
| out `found` | `B` bool | False when no face is found; the other outputs are then zeros |

| Argument | Default | Meaning |
|---|---|---|
| `score_threshold` | 0.6 | minimum score of a face |
| `nms_threshold` | 0.3 | IoU threshold of the non-maximum suppression |
| `max_size` | 640 | an image whose longer side is larger is downscaled for detection (`INTER_AREA`) |
| `keep` | `largest` | the face kept among several: `largest` (box area) or `center` (box centre nearest the image centre) |
| `model`, `revision`, `file`, `sha256` | opencv_zoo, pinned | where the model file comes from |

The model file is `face_detection_yunet_2026may.onnx` of opencv/opencv_zoo at commit
`eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4` (229,738 bytes, dynamic input size). It is
downloaded once into the cache (`TYSIRAI_CACHE`) and checked against its SHA-256 at every load.
The order of the 15 values of a detection (box, 5 landmarks, score) is the one of OpenCV's
`face_detect.cpp`.

## 2. `face.Align5@1`

Maps the 5 landmarks of each face to a template with a similarity transform (rotation, uniform
scale, translation; least squares, as OpenCV's `FaceRecognizerSF.alignCrop`) and crops the
face with `cv2.warpAffine` (bilinear, black border).

| Port | Type | Content |
|---|---|---|
| in `images` | as above | the images given to the detector |
| in `landmarks`, `found` | as above | outputs of the detector |
| out `faces` | `B, 3, S, S` uint8 | aligned RGB crops; black when `found` is False |

| Argument | Default | Meaning |
|---|---|---|
| `crop_size` | 112 | side `S` of the crop in pixels |
| `margin` | 0.0 | context around the face: the face takes `1 / (1 + margin)` of the crop |
| `template`, `template_size` | 112 x 112 template of `alignCrop` | 5 points for a crop of `template_size` pixels, scaled to `crop_size` |

## 3. Every face: `face.YuNetDetector@2` and `face.Align5@2`

`face.YuNetDetector@2` takes the arguments of version 1 except `keep` and returns every face
above `score_threshold`. The outputs are padded to the largest number of faces `N` in the
batch and sorted by score; `valid` marks the slots that hold a face, the others are zeros. Every
detector of the pack that keeps every face gives this output.

| Port | Type | Content |
|---|---|---|
| out `boxes` | `B, N, 4` | box `x, y, w, h` in pixels of the input image |
| out `landmarks` | `B, N, 5, 2` | the 5 landmarks, in the order of version 1 |
| out `scores` | `B, N` | detection score |
| out `valid` | `B, N` bool | True for a detected face |

`face.Align5@2` takes the same arguments as version 1, the inputs `images`, `landmarks` and
`valid`, and gives `faces` as `B, N, 3, S, S` uint8, black where `valid` is False.

The graph `examples/all_faces.json` of the repository chains the two:

```json
{
  "schema": "graph/1",
  "inputs": {"images": "image"},
  "nodes": {
    "detect": {"type": "face.YuNetDetector@2", "inputs": {"images": "images"}},
    "align": {
      "type": "face.Align5@2",
      "args": {"crop_size": 112},
      "inputs": {"images": "images", "landmarks": "detect:landmarks", "valid": "detect:valid"}
    }
  },
  "outputs": {"faces": "align:faces", "valid": "detect:valid"}
}
```

A folder of images to aligned face crops, with the graph saved as `all_faces.json` in the
working folder. The example reads and writes the images with torchvision, which the `face`
extra does not install: `pip install 'tysirai[face,vision]'`.

```python
from pathlib import Path

from torchvision.io import ImageReadMode, read_image, write_png

from tysirai.core.model import GraphModel

model = GraphModel("all_faces.json")
paths = sorted(Path("photos").glob("*.jpg"))
out = model(images=[read_image(str(p), ImageReadMode.RGB) for p in paths])
for p, faces, valid in zip(paths, out["faces"], out["valid"]):
    for i in valid.nonzero().flatten().tolist():
        write_png(faces[i], f"{p.stem}_face{i}.png")
```

## 4. Other detectors

Three more detectors give the output of `face.YuNetDetector@2` (Section 3). They run through
OpenCV's DNN module, RetinaFace through onnxruntime (OpenCV 4 does not load its file); each downloads its ONNX file at a pinned commit and checks its SHA-256. All
were trained on WIDER FACE train (CC BY-NC-ND 4.0).

| Node | Model | Input | Landmarks | Defaults |
|---|---|---|---|---|
| `face.RetinaFace@1` | RetinaFace, MobileNet-0.25 (UniFace) | own size, longer side at most `max_size` | 5 | `score_threshold` 0.5, `nms_threshold` 0.4 |
| `face.CenterFace@1` | CenterFace | own size, resized to a multiple of 32 | 5 | `score_threshold` 0.5, `nms_threshold` 0.3 |
| `face.UltraLight@1` | Ultra-Light-Fast RFB-640 | resized to 640 x 480 (fixed) | none | `score_threshold` 0.7, `nms_threshold` 0.3 |

1. The pre- and postprocessing follow the original code, including the non-maximum
   suppression (overlap in inclusive pixels for RetinaFace and CenterFace; for Ultra-Light, on
   boxes relative to the image with 1e-5 added to the union, the `candidates` best boxes, 200 by default as in the repository's demo; its WIDER FACE
   evaluation uses `candidates` 800, `top_k` 400 and `score_threshold` 0.1).
2. `face.UltraLight@1` gives zeros for the landmarks, so its output does not feed `face.Align5`: a
   stack accepts it, and `face.Align5` (`@1` and `@2`) then stops at the first found face, since a
   face with five equal landmarks has no crop.
3. The RetinaFace file is a release asset, which has no commit; TysirAI mirrors it unchanged
   at `tysirai/RetinaFace-MobileNet0.25-ONNX` on the Hub.

## 5. Example: the age prefix

```json
{
  "schema": "graph/1",
  "task": "face/age/real",
  "inputs": {"images": "image"},
  "nodes": {
    "detect": {"type": "face.YuNetDetector@1", "inputs": {"images": "images"}},
    "align": {
      "type": "face.Align5@1",
      "args": {"crop_size": 224, "margin": 0.4},
      "inputs": {"images": "images", "landmarks": "detect:landmarks", "found": "detect:found"}
    }
  },
  "outputs": {"faces": "align:faces", "found": "detect:found"}
}
```

The published model `tysirai/YuNet-FaceCrop@v1` gives the same crops, as a stack of
`tysirai/YuNet-FaceDet@v2`, `face.KeepOne@1` and `face.Align5@1`. It has the outputs `faces`,
`found` and `landmarks`, and the settings of the detector can be changed when it is loaded:

```python
import tysirai

crop = tysirai.load("tysirai/YuNet-FaceCrop@v1")
out = crop(images=[image])  # RGB, uint8, 3 x H x W
strict = tysirai.load("tysirai/YuNet-FaceCrop@v1", overrides={"det__detect.score_threshold": 0.8})
```

1. `tysirai/YuNet-FaceDet@v2` has the weights and the outputs of `v1`; its `score_threshold`,
   `nms_threshold` and `max_size` can be set by a stack.
2. Both were compared on 2,009 photos of UTKFace, on a CPU: every crop is identical to the one of
   the graph above, and every output of `v2` to the one of `v1`.
3. The age protocols keep the graph above.

## 6. Licenses

| Part | License | Source |
|---|---|---|
| OpenCV | Apache-2.0 | https://github.com/opencv/opencv |
| YuNet model | MIT, Copyright (c) 2020 Shiqi Yu | https://github.com/ShiqiYu/libfacedetection.train, through https://github.com/opencv/opencv_zoo |
| RetinaFace MobileNet-0.25 | MIT, Copyright (c) 2024 Yakhyokhuja Valikhujaev | https://github.com/yakhyo/uniface, mirrored at https://huggingface.co/tysirai/RetinaFace-MobileNet0.25-ONNX |
| CenterFace | MIT, Copyright (c) 2019 StarClouds | https://github.com/Star-Clouds/CenterFace |
| Ultra-Light RFB-640 | MIT, Copyright (c) 2019 linzai | https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB |

The model files are not distributed with TysirAI; see `NOTICE`.
