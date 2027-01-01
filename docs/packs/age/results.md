# Age results

Results of the age models on the age protocols ([protocols](../../reference/protocols.md), sections 5 and 6), on two dataset variants: the official releases, and the `crops-2021` copies of the first runs (v0.0.6). The deep models are existing ones, evaluated only; two classical models are trained with TysirAI.

## 1. What these results are

1. **Images.** Two dataset variants:
    - `release`: local copies of the official releases of FG-NET, UTKFace, AgeDB, CACD and APPA-REAL (Section 2.1).
    - `crops-2021`: face images of AgeDB, UTKFace, CACD and FG-NET that were cropped in 2021 (MTCNN at 160 x 160, the dlib CNN detector when MTCNN finds no face) from the owner's copies, kept in a private catalog (Section 2.2). The splits and the face prefix are those of the release, but the images are not the official releases, so these numbers are not those of the official images. These runs are the first ones: they use the `@v1` protocols (the release tables of UTKFace and APPA-REAL use `@v2`) and the first CS@5 rule (item 4).
2. **Face prefix.** Every model gets the same face crop: YuNet keeps the largest face, and `face.Align5` aligns it to 224 x 224 ([face nodes](../face/index.md)). An image where YuNet finds no face is not scored (column "No face"). "Scored" and "No face" count evaluations summed over the test sets of a protocol, not distinct images: the AgeDB test sets reuse folders 3 and 4, so an image there is counted once per test set that holds it.
3. **Models.**
    - MiVOLO v2 (`age.MiVOLO@1`, weights of `iitolstykh/mivolo_v2`, CC BY-NC 4.0), on the face crop only; the person crop is the zero image ([age models](index.md), section 1). The port gives the outputs of the original MiVOLO code (#213); the weights are also published as `tysirai/MiVOLO-v2-Age@v1`.
    - Five VLMs of the STR board, zero-shot, with the prompt `age_integer_v1` and the parser `age.IntegerParser@1` ([VLMs](../../guides/vlm.md), section 4). Florence-2-large is left out: it knows only its task tokens and gives no number for the age. Their pretraining data are described in words, not as a list of datasets, so it is not known whether the test images of these public datasets were among them. Their cards do not name these datasets, and the board cannot mark an overlap (`test_overlap` is unknown); a low error of a VLM may come in part from images it has seen.
    - The FairFace age-group model (`FairFace-ViT-Groups-Age`, Apache-2.0) on the protocols `age/<dataset>-groups@v1`, scored as the 9 FairFace age classes ([age models](index.md), section 2).
    - Two classical models, `LBP-BSIF-SVR-Age` and `PML-SVR-Age`: texture histograms and a linear support vector regression, trained with TysirAI on folders 6 and 7 of UTKFace and the validation part of CACD ([guide](guide.md), Section 6). No test image is a training sample, but 116 of the 19,288 test images of UTKFace and 2 of the 10,571 of CACD have the same pixels as a training image under another name; without them the MAE changes by less than 0.01 years. Until snapshot `2026.3` the board marked both rows with a dagger (`test_overlap`), because their cards named only the datasets. The cards `v3` name the folders, so from `2026.4` on the overlap is unknown (`test_overlap: null`) and the rows stay ranked.
4. **Columns.** MAE in years; CS@5, accuracy and one-off accuracy in percent. A protocol with several test sets gives the unweighted mean over them. "No number" counts the answers in which the parser found no number: 2 answers of InternVL3 on UTKFace (`release`), none otherwise. In the four board tables of Section 2.1 (snapshot `2026.4`), an image without a face or without a number counts as a miss in CS@5 (#568), and the MAE is over the scored images; in the other tables, made before that change, CS@5 is over the scored images only.
5. **Hardware.** `bfloat16` weights for the VLMs and `float32` for MiVOLO and the FairFace model. `crops-2021`: one AMD GPU with ROCm. `release`: one NVIDIA L4 per run (PyTorch 2.15.0, CUDA 13.2), with the code of `main` at commit `4c69720` or `ad97095`; the two differ only by the case-insensitive match of label file names (#214), and every FG-NET run scores the same 998 of 1,002 images. These were the runs of snapshot `2026.1`; the runs of FG-NET, UTKFace, CACD and APPA-REAL were made again with TysirAI 0.1.5 for snapshot `2026.2` (Section 2.1), and the AgeDB and age-group runs are still the first ones. The runs of the two classical models were made on one NVIDIA L4 (PyTorch 2.14.1, CUDA 13.0) with the code of `main` after v0.1.7, and again with v0.1.8 for snapshot `2026.4`. AgeDB (`release`): one AMD Radeon RX 7900 XTX with ROCm 7.2 (PyTorch 2.9.1), with the code of `main` of 2026-12-13 and 2026-12-14; the runs span several commits, and every one scores the same 16,452 of 16,503 evaluations (51 without a face), with the same cached face crops.

## 2. Tables

The tables below are written by `scripts/age_results.py` from the run directories (Section 4), except the four board tables of Section 2.1, which are the rows of snapshot `2026.5` of the board, read from its results dataset.

### 2.1 Official releases

The MAE runs of MiVOLO v2, the five VLMs and the two classical models make the [Facial Age Estimation Leaderboard](https://huggingface.co/spaces/tysirai/Facial-Age-Estimation-Leaderboard) (snapshot `2026.5`), which ranks the models by the mean MAE over FG-NET, UTKFace and CACD ([leaderboards](../../reference/leaderboards.md)); APPA-REAL is shown on the board and not averaged. The AgeDB runs and the age-group runs of the FairFace model are not on the board.

The tables of FG-NET, UTKFace, CACD and APPA-REAL are those of snapshot `2026.5`, from `results.jsonl` of the [results dataset](https://huggingface.co/datasets/tysirai/Facial-Age-Estimation-Leaderboard-results) at that tag. Snapshot `2026.3` adds the two classical models; the other rows are those of `2026.2`. Snapshot `2026.4` has the same models, values and ranks: the two classical models were run again as `v3` with v0.1.8, and the datasets have their new names (`UTKFace` for `UTKFace-Age`). Snapshot `2026.5` has the same results; its prediction files have `null` for the images in which no face was found, where the earlier snapshots give a number that is not scored. Against snapshot `2026.1`, `2026.2` changed this:

1. UTKFace and APPA-REAL use the `@v2` protocols, which have the test sets of `@v1` and add the MAE by gender and race (on the board, not in these tables). UTKFace has the two images that were missing from splits 2 and 3: 24,108 evaluations instead of 24,104.
2. The MAE of MiVOLO v2 is the same on FG-NET, CACD and APPA-REAL, and 0.0007 years higher on UTKFace, from the two added images. The MAE of the VLMs moves by at most 0.046 years on a protocol (Qwen3-VL-2B on FG-NET) and 0.015 years on the board average; the ranks are the same.
3. CS@5 now counts an image without a face as a miss (item 4 of Section 1), so it is lower where faces are missed: 71.46 instead of 71.74 for MiVOLO v2 on FG-NET, with the same predictions.

<!-- age-tables:release:start -->

### `age/fg-net@v1`: FG-NET, all images

Dataset variant: `release`. 1 test set; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| LLaVA-NeXT-Mistral-7B-Age | 3.06 | 84.43 | 998 of 1,002 | 4 | 0 |
| MiVOLO-v2-Age | 3.77 | 71.46 | 998 of 1,002 | 4 | 0 |
| Qwen3-VL-8B-Age | 3.94 | 75.35 | 998 of 1,002 | 4 | 0 |
| InternVL3-8B-Age | 4.53 | 70.36 | 998 of 1,002 | 4 | 0 |
| Qwen2.5-VL-7B-Age | 4.56 | 71.66 | 998 of 1,002 | 4 | 0 |
| Qwen3-VL-2B-Age | 4.81 | 70.16 | 998 of 1,002 | 4 | 0 |
| LBP-BSIF-SVR-Age | 11.74 | 24.55 | 998 of 1,002 | 4 | 0 |
| PML-SVR-Age | 11.96 | 19.36 | 998 of 1,002 | 4 | 0 |

### `age/utkface@v2`: UTKFace, test folders of the 5 splits of Paplham and Franc

Dataset variant: `release`. 5 test sets; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 3.48 | 75.73 | 24,077 of 24,108 | 31 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 4.94 | 66.62 | 24,077 of 24,108 | 31 | 0 |
| InternVL3-8B-Age | 5.01 | 65.87 | 24,075 of 24,108 | 31 | 2 |
| Qwen3-VL-8B-Age | 5.41 | 64.56 | 24,077 of 24,108 | 31 | 0 |
| Qwen3-VL-2B-Age | 5.41 | 62.82 | 24,077 of 24,108 | 31 | 0 |
| Qwen2.5-VL-7B-Age | 5.53 | 62.62 | 24,077 of 24,108 | 31 | 0 |
| PML-SVR-Age | 8.76 | 37.76 | 24,077 of 24,108 | 31 | 0 |
| LBP-BSIF-SVR-Age | 8.95 | 36.93 | 24,077 of 24,108 | 31 | 0 |

### `age/agedb@v1`: AgeDB, test folders of the 5 subject-exclusive splits of Paplham and Franc

Dataset variant: `release`. 5 test sets; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 5.51 | 55.00 | 16,452 of 16,503 | 51 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 6.87 | 52.24 | 16,452 of 16,503 | 51 | 0 |
| InternVL3-8B-Age | 7.13 | 48.36 | 16,452 of 16,503 | 51 | 0 |
| Qwen2.5-VL-7B-Age | 8.19 | 43.23 | 16,452 of 16,503 | 51 | 0 |
| Qwen3-VL-8B-Age | 8.55 | 44.23 | 16,452 of 16,503 | 51 | 0 |
| Qwen3-VL-2B-Age | 11.85 | 30.28 | 16,452 of 16,503 | 51 | 0 |

### `age/cacd@v1`: CACD, test folder of Paplham and Franc

Dataset variant: `release`. 1 test set; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 3.75 | 74.52 | 10,571 of 10,571 | 0 | 0 |
| InternVL3-8B-Age | 5.03 | 62.65 | 10,571 of 10,571 | 0 | 0 |
| Qwen3-VL-2B-Age | 5.05 | 62.49 | 10,571 of 10,571 | 0 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 5.18 | 62.83 | 10,571 of 10,571 | 0 | 0 |
| Qwen2.5-VL-7B-Age | 5.68 | 57.01 | 10,571 of 10,571 | 0 | 0 |
| Qwen3-VL-8B-Age | 6.33 | 51.86 | 10,571 of 10,571 | 0 | 0 |
| PML-SVR-Age | 7.13 | 43.05 | 10,571 of 10,571 | 0 | 0 |
| LBP-BSIF-SVR-Age | 7.43 | 41.88 | 10,571 of 10,571 | 0 | 0 |

### `age/appa-real@v2`: APPA-REAL, official test split, apparent age

Dataset variant: `release`. 1 test set; primary metric MAE.

| Model | MAE | CS@5 (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| MiVOLO-v2-Age | 2.99 | 82.25 | 1,977 of 1,978 | 1 | 0 |
| LLaVA-NeXT-Mistral-7B-Age | 3.42 | 79.47 | 1,977 of 1,978 | 1 | 0 |
| InternVL3-8B-Age | 3.97 | 74.72 | 1,977 of 1,978 | 1 | 0 |
| Qwen2.5-VL-7B-Age | 4.35 | 71.44 | 1,977 of 1,978 | 1 | 0 |
| Qwen3-VL-8B-Age | 4.82 | 67.59 | 1,977 of 1,978 | 1 | 0 |
| Qwen3-VL-2B-Age | 5.83 | 64.31 | 1,977 of 1,978 | 1 | 0 |
| PML-SVR-Age | 9.82 | 32.66 | 1,977 of 1,978 | 1 | 0 |
| LBP-BSIF-SVR-Age | 10.27 | 30.18 | 1,977 of 1,978 | 1 | 0 |

### `age/fg-net-groups@v1`: FG-NET, all images, FairFace age groups

Dataset variant: `release`. 1 test set; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 51.30 | 93.69 | 998 of 1,002 | 4 | 0 |

### `age/utkface-groups@v1`: UTKFace, test folders of the 5 splits of Paplham and Franc, FairFace age groups

Dataset variant: `release`. 5 test sets; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 57.45 | 93.65 | 24,073 of 24,104 | 31 | 0 |

### `age/agedb-groups@v1`: AgeDB, test folders of the 5 subject-exclusive splits of Paplham and Franc, FairFace age groups

Dataset variant: `release`. 5 test sets; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 38.87 | 85.04 | 16,452 of 16,503 | 51 | 0 |

### `age/cacd-groups@v1`: CACD, test folder of Paplham and Franc, FairFace age groups

Dataset variant: `release`. 1 test set; primary metric Accuracy (%).

| Model | Accuracy (%) | One-off (%) | Scored | No face | No number |
|---|---:|---:|---:|---:|---:|
| FairFace-ViT-Groups-Age | 43.00 | 85.97 | 10,571 of 10,571 | 0 | 0 |

<!-- age-tables:release:end -->

### 2.2 crops-2021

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

| Dataset | MiVOLO v2 here (`release`) | MiVOLO v2 here (`crops-2021`) | Published | Source | Not the same because |
|---|---:|---:|---:|---|---|
| UTKFace | 3.48 | 3.77 | 3.86 (MiVOLO-D1, face only) | Kuprashevich and Tolstykh, arXiv:2307.04616, Table 3 | trained on LAGENDA; the test split of Berg et al. (ages 21 to 60 only); their detector and crops; the first MiVOLO weights, not v2 |
| AgeDB | 5.51 | 5.77 | 5.55 (MiVOLO-D1, face only) | arXiv:2307.04616, Table 4 | the whole of AgeDB as test set; their detector and crops; the first MiVOLO weights |
| AgeDB | 5.51 | 5.77 | 5.81 (ResNet-50, cross-entropy); 5.64 (FaRL + MLP) | Paplham and Franc, CVPR 2024, arXiv:2307.04570, Table 6 | models trained on the training folders of each split (after IMDB-WIKI); RetinaFace, the whole head at 256 x 256 |
| UTKFace | 3.48 | 3.77 | 4.38 (ResNet-50, cross-entropy); 3.87 (FaRL + MLP) | arXiv:2307.04570, Table 6 | as above |
| CACD | 3.75 | 4.53 | 3.96 (ResNet-50, cross-entropy; FaRL + MLP) | arXiv:2307.04570, Table 6 | as above |
| FG-NET | 3.77 | 3.14 | 4.41 (best cross-dataset: ResNet-50, regression, trained on UTKFace) | arXiv:2307.04570, Table 6 | FG-NET is only a test set there; models trained on other datasets |

1. The values of Paplham and Franc are those with IMDB-WIKI pre-training, trained and tested on the same dataset (FG-NET: tested only). Their splits are ours, but their models are trained on each training folder, while MiVOLO v2 and the VLMs here are not.
2. MiVOLO v2 does better here than the ResNet-50 models of Paplham and Franc on UTKFace, AgeDB, CACD and FG-NET with the official releases (AgeDB: 5.51 against 5.81), and about as well on AgeDB with `crops-2021` (5.77). On CACD the variant matters: 3.75 on the release, 4.53 on `crops-2021`, against 3.96 published.
3. For the five VLMs, no published MAE was found on these datasets for the same model sizes. Their differences with published values are therefore not known.
4. For the FairFace age-group model, the README of its repository reports 58.92% accuracy on 10,000 FairFace images without saying which; no protocol here uses FairFace, so the value is not compared.

## 4. Making the tables

```bash
python scripts/age_results.py --variant release --runs RUNS [--runs RUNS2]
```

`RUNS` are run folders (`TYSIRAI_RUNS` of the evaluations). The script keeps the latest complete run of each model and protocol, names a run by its graph (matched with `catalog/configs/age/<name>/config.json`), and rewrites only the part between the markers of its variant in Section 2 (`release` or `crops-2021`). When a protocol has runs on several versions, only those of its newest version make its table, so the first runs on `age/utkface@v1` and `age/appa-real@v1` are left out once the runs of snapshot `2026.2` are given. Give it the runs of snapshot `2026.2` together with the first runs (AgeDB and the age groups): on the first runs alone, it would put the tables of snapshot `2026.1` back. It knows the models that have a graph in `catalog/configs/age/`; the rows of the two classical models have none and are taken from `results.jsonl` of the board, so put them back after a run of the script.
