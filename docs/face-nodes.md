# Face nodes

The age protocols start from the original photos. A prefix graph detects the face, aligns it
and crops it, so every age model is evaluated on the same crops. The two nodes need the `face`
extra: `pip install 'tysirai[face]'` (OpenCV).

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

## 3. Example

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

## 4. Licenses

| Part | License | Source |
|---|---|---|
| OpenCV | Apache-2.0 | https://github.com/opencv/opencv |
| YuNet model | MIT, Copyright (c) 2020 Shiqi Yu | https://github.com/ShiqiYu/libfacedetection.train, through https://github.com/opencv/opencv_zoo |

The YuNet file is not distributed with TysirAI; see `NOTICE`.
