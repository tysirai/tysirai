# Age models

Existing age estimators, ported as nodes of the age pack, with their weights loaded from their own repository. The VLMs that answer the age protocols zero-shot are in [VLMs](../../guides/vlm.md), section 4. Two classical models trained with TysirAI are in Section 3.

**Example.** The [age folder of tysirai/examples](https://github.com/tysirai/examples/tree/main/age) builds a stack of a face detector, alignment and an age model with `tysirai.build` and runs it with two detectors and two age models. It installs a pinned release and opens in Colab.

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
6. The port was checked against the original code: `scripts/age_mivolo_original.py` runs the remote code of `iitolstykh/mivolo_v2` with the MiVOLO repository (commit 37475e3f) and timm 0.8.13.dev0 in a separate environment, on the inputs of the fidelity set, both in float32 on CPU. The largest difference of the 8 ages was 0.000008 years, within the tolerance of the card (0.001).

## 2. FairFace age groups (ViT-B/16)

`age.ImageClassifier@1` (kind `external`, role `backbone` family `vit`, role `head` family `classification`) runs an image classification model of the Hugging Face Hub and gives the index of the most probable class. It is used for `tysirai/FairFace-ViT-Groups-Age`, the ViT-B/16 of `dima806/fairface_age_image_detection` (Apache-2.0), fine-tuned from `google/vit-base-patch16-224-in21k` on FairFace (CC BY 4.0) by its author.

| Argument | Value for FairFace | Meaning |
|---|---|---|
| `model` | `dima806/fairface_age_image_detection` | repository of the model and its processor |
| `revision` | `4e02ab8057ea7fd74b1670940995c5dfda3e6ec0` | full commit SHA |
| `labels` | `0-2`, `3-9`, ..., `60-69`, `more than 70` | the class names of the model, in index order, checked when it loads |
| `dtype` | `float32` | `float32`, `bfloat16` or `float16` |

1. Input `faces` (B, 3, H, W) uint8 RGB: the aligned face crops of the protocol prefix. Output `group` (B) [age.group]: the class index, 0 to 8.
2. The processor and the weights are loaded with `transformers`, which the `vlm` extra installs (`pip install "tysirai[vision,face,vlm]"` for the age stack), from `model` at `revision` on the first call and are not part of the graph's state dict, so the model folder holds no copy of them.
3. Preprocessing is the processor of the repository: resize to 224 x 224, scale to [-1, 1].
4. Its classes are the 9 classes of the age-group protocols (`age/<dataset>-groups@v1`, [protocols](../../reference/protocols.md), section 6).
5. The README of the repository reports an accuracy of 58.92% on 10,000 FairFace images without saying which ones, so that value is not compared with ours.
6. The configuration is `catalog/configs/age/FairFace-ViT-Groups-Age/config.json`; `scripts/age_models.py stage` writes the model folder, the fidelity set and the card.

## 3. Classical models (LBP-BSIF-SVR and PML-SVR)

`tysirai/LBP-BSIF-SVR-Age` and `tysirai/PML-SVR-Age` are graphs of `texture.Histograms@1` (role `backbone` family `handcrafted`) and `reg.LinearSVR@1` (role `head` family `svm`), fitted by the recipes `lbp-bsif-svr.yaml` and `pml-svr.yaml` of the pack ([guide](guide.md), Section 6).

1. Input `images` (B, 3, H, W) uint8 RGB: the aligned face crops of the protocol prefix. Output `age:years` (B) [age.real].
2. The weights are in the model folders, under CC BY-NC 4.0, for academic research only: the terms of the training data (UTKFace and CACD) allow no other use.
3. The histograms are computed in double precision, so a CPU and a GPU give the same features; on MPS, which has no double precision, they are computed on the CPU.
4. `scripts/age_models.py stage-fit` writes the model folder, the fidelity set and the card of a fitted recipe.
5. They need a TysirAI after v0.1.7.
