# Age models

Existing age estimators, ported as nodes of the age pack, with their weights loaded from their own repository. The VLMs that answer the age protocols zero-shot are in [VLMs](vlm.md), section 4.

## 1. MiVOLO v2

`age.MiVOLO@1` (kind `external`, role `backbone` family `vit`, role `head` family `regression`, method `mivolo`) is the network of MiVOLO (Kuprashevich and Tolstykh, arXiv:2307.04616), ported from WildChlamydia/MiVOLO (Apache-2.0, commit 37475e3f) on the VOLO of timm. Only the forward pass of inference is kept.

| Argument | Default | Meaning |
|---|---|---|
| `model` | `iitolstykh/mivolo_v2` | repository of the weights |
| `revision` | `e8bdd8aec21ae468cbfe73b41f52550105ad8fbf` | full commit SHA of the weights |
| `variant` | `mivolo_d1_384` | VOLO-D1 at 384 x 384 |
| `min_age`, `max_age`, `avg_age` | 0, 122, 61 | the age scale of the weights |
| `num_classes_gender` | 2 | the gender outputs of the head (not used) |
| `dtype` | `float32` | `float32`, `bfloat16` or `float16` |

1. Input `faces` (B, 3, H, W) uint8 RGB: the aligned face crops of the protocol prefix. Output `years` (B) [age.real].
2. The weights are under CC BY-NC 4.0: non-commercial use only. They are loaded from `model` at `revision` (only `safetensors`) on the first call and are not part of the graph's state dict, so the model folder `tysirai/MiVOLO-v2-Age` holds no copy of them.
3. MiVOLO reads a face crop and a person crop. Here it gets the face crop of the protocol prefix (YuNet and 5-point alignment), not the crops of its own YOLO detector, and the person crop is the zero image that the original preprocessing uses for a missing crop. Its results on the age protocols can therefore differ from those of its paper.
4. Preprocessing as the original: resize to 384 x 384 with OpenCV (a square crop needs no letterbox padding), scale to [0, 1], ImageNet normalization.
5. The configuration is `catalog/configs/age/MiVOLO-v2-Age/config.json`; `scripts/age_models.py stage` writes the model folder, the fidelity set (8 drawn faces, no photograph of a person) and the card.
