# Age results

Results of the age models of v0.0.6 on the age protocols ([protocols](protocols.md), sections 5 and 6). This release evaluates existing models only: no model is trained here.

## 1. What these results are

1. **Images.** The runs use the variant `crops-2021`: face images of AgeDB, UTKFace, CACD and FG-NET that were cropped in 2021 (MTCNN at 160 x 160, the dlib CNN detector when MTCNN finds no face) from the owner's copies, kept in a private catalog. The protocols, the splits and the face prefix are those of the release, but the images are not the official releases, so the numbers are not those of the official images. Runs on copies of the official releases come later.
2. **Face prefix.** Every model gets the same face crop: YuNet keeps the largest face, and `face.Align5` aligns it to 224 x 224 ([face nodes](face-nodes.md)). An image where YuNet finds no face is not scored (column "No face").
3. **Models.**
   - MiVOLO v2 (`age.MiVOLO@1`, weights of `iitolstykh/mivolo_v2`, CC BY-NC 4.0), on the face crop only; the person crop is the zero image ([age models](age-models.md), section 1). The port is not yet compared with the original MiVOLO code (issue #116).
   - Five VLMs of the STR board, zero-shot, with the prompt `age_integer_v1` and the parser `age.IntegerParser@1` ([VLMs](vlm.md), section 4). Florence-2-large is left out: it knows only its task tokens and gives no number for the age.
   - The FairFace age-group model (`FairFace-ViT-Groups-Age`, Apache-2.0) on the protocols `age/<dataset>-groups@v1`, scored as the 9 FairFace age classes ([age models](age-models.md), section 2).
4. **Columns.** MAE in years; CS@5, accuracy and one-off accuracy in percent. A protocol with several test sets gives the unweighted mean over them. "No number" counts the answers in which the parser found no number; there were none.
5. **Hardware.** One AMD GPU with ROCm, `bfloat16` weights for the VLMs and `float32` for MiVOLO and the FairFace model.

## 2. Tables

The tables below are written by `scripts/age_results.py` from the run directories (Section 4).

<!-- age-tables:crops-2021:start -->

### `age/fg-net@v1`: FG-NET, all images

Dataset variant: `crops-2021`. 1 test set; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 3.14 | 78.21 | 996 of 1,001 | 5 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 3.20 | 81.53 | 996 of 1,001 | 5 | 0 |
| InternVL3-8B-Age | 4.18 | 72.09 | 996 of 1,001 | 5 | 0 |
| Qwen3-VL-8B-Age | 4.28 | 72.79 | 996 of 1,001 | 5 | 0 |
| Qwen3-VL-2B-Age | 5.24 | 66.77 | 996 of 1,001 | 5 | 0 |
| Qwen2.5-VL-7B-Age | 5.33 | 64.96 | 996 of 1,001 | 5 | 0 |

### `age/utkface@v1`: UTKFace, test folders of the 5 splits of Paplham and Franc

Dataset variant: `crops-2021`. 5 test sets; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 3.77 | 73.09 | 23,590 of 23,679 | 89 | 0 |
| InternVL3-8B-Age | 5.10 | 66.01 | 23,590 of 23,679 | 89 | 0 |
| Qwen3-VL-8B-Age | 5.37 | 65.05 | 23,590 of 23,679 | 89 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 5.47 | 63.68 | 23,590 of 23,679 | 89 | 0 |
| Qwen3-VL-2B-Age | 5.84 | 61.41 | 23,590 of 23,679 | 89 | 0 |
| Qwen2.5-VL-7B-Age | 6.17 | 59.48 | 23,590 of 23,679 | 89 | 0 |

### `age/agedb@v1`: AgeDB, test folders of the 5 subject-exclusive splits of Paplham and Franc

Dataset variant: `crops-2021`. 5 test sets; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 5.77 | 53.80 | 16,157 of 16,310 | 153 | 0 |
| InternVL3-8B-Age | 7.58 | 45.91 | 16,157 of 16,310 | 153 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 8.02 | 47.33 | 16,157 of 16,310 | 153 | 0 |
| Qwen2.5-VL-7B-Age | 8.19 | 43.90 | 16,157 of 16,310 | 153 | 0 |
| Qwen3-VL-8B-Age | 9.15 | 41.18 | 16,157 of 16,310 | 153 | 0 |
| Qwen3-VL-2B-Age | 12.26 | 30.99 | 16,157 of 16,310 | 153 | 0 |

### `age/cacd@v1`: CACD, test folder of Paplham and Franc

Dataset variant: `crops-2021`. 1 test set; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 4.53 | 65.91 | 10,402 of 10,415 | 13 | 0 |
| InternVL3-8B-Age | 5.44 | 59.01 | 10,402 of 10,415 | 13 | 0 |
| Qwen3-VL-2B-Age | 5.62 | 58.61 | 10,402 of 10,415 | 13 | 0 |
| Qwen2.5-VL-7B-Age | 5.79 | 57.24 | 10,402 of 10,415 | 13 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 5.79 | 57.40 | 10,402 of 10,415 | 13 | 0 |
| Qwen3-VL-8B-Age | 5.99 | 55.22 | 10,402 of 10,415 | 13 | 0 |

### `age/fg-net-groups@v1`: FG-NET, all images, FairFace age groups

Dataset variant: `crops-2021`. 1 test set; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 46.39 | 89.96 | 996 of 1,001 | 5 | 0 |

### `age/utkface-groups@v1`: UTKFace, test folders of the 5 splits of Paplham and Franc, FairFace age groups

Dataset variant: `crops-2021`. 5 test sets; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 52.59 | 90.50 | 23,590 of 23,679 | 89 | 0 |

### `age/agedb-groups@v1`: AgeDB, test folders of the 5 subject-exclusive splits of Paplham and Franc, FairFace age groups

Dataset variant: `crops-2021`. 5 test sets; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 35.13 | 79.40 | 16,157 of 16,310 | 153 | 0 |

### `age/cacd-groups@v1`: CACD, test folder of Paplham and Franc, FairFace age groups

Dataset variant: `crops-2021`. 1 test set; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 41.09 | 84.39 | 10,402 of 10,415 | 13 | 0 |

<!-- age-tables:crops-2021:end -->

## 3. Comparison with published values

None of the published values below was measured with these protocols, so none is expected to match. The differences come from the training data, the test sets, the face crops and the model versions.

| Dataset | MiVOLO v2 here (`crops-2021`) | Published | Source | Not the same because |
|---|---:|---:|---|---|
| UTKFace | 3.77 | 3.86 (MiVOLO-D1, face only) | Kuprashevich and Tolstykh, arXiv:2307.04616, Table 3 | trained on LAGENDA; the test split of Berg et al. (ages 21 to 60 only); their detector and crops; the first MiVOLO weights, not v2 |
| AgeDB | 5.77 | 5.55 (MiVOLO-D1, face only) | arXiv:2307.04616, Table 4 | the whole of AgeDB as test set; their detector and crops; the first MiVOLO weights |
| AgeDB | 5.77 | 5.81 (ResNet-50, cross-entropy); 5.64 (FaRL + MLP) | Paplham and Franc, CVPR 2024, arXiv:2307.04570, Table 6 | models trained on the training folders of each split (after IMDB-WIKI); RetinaFace, the whole head at 256 x 256 |
| UTKFace | 3.77 | 4.38 (ResNet-50, cross-entropy); 3.87 (FaRL + MLP) | arXiv:2307.04570, Table 6 | as above |
| CACD | 4.53 | 3.96 (ResNet-50, cross-entropy; FaRL + MLP) | arXiv:2307.04570, Table 6 | as above |
| FG-NET | 3.14 | 4.41 (best cross-dataset: ResNet-50, regression, trained on UTKFace) | arXiv:2307.04570, Table 6 | FG-NET is only a test set there; models trained on other datasets |

1. The values of Paplham and Franc are those with IMDB-WIKI pre-training, trained and tested on the same dataset (FG-NET: tested only). Their splits are ours, but their models are trained on each training folder, while MiVOLO v2 and the VLMs here are not.
2. MiVOLO v2 does better here than the ResNet-50 models of Paplham and Franc on UTKFace and FG-NET, and does about as well on AgeDB. On CACD it does worse.
3. For the five VLMs, no published MAE was found on these datasets for the same model sizes. Their differences with published values are therefore not known.
4. For the FairFace age-group model, the README of its repository reports 58.92% accuracy on 10,000 FairFace images without saying which; no protocol here uses FairFace, so the value is not compared.

## 4. Making the tables

```bash
python scripts/age_results.py --runs RUNS [--runs RUNS2]
```

`RUNS` are run folders (`TYSIRAI_RUNS` of the evaluations). The script keeps the latest complete run of each model and protocol, names a run by its graph (matched with `catalog/configs/age/<name>/config.json`), and rewrites only the part between the markers of Section 2.
