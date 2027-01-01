# Brain MRI

The `brain` pack classifies the tumor type of 2D brain MRI slices (#586). It holds the label readers of the Figshare brain tumor dataset and of BDNeuro-MRI, the script that lays the Figshare copy out by patient, the script that finds the Figshare slices in BDNeuro-MRI, linear probes of six encoders, three zero-shot models and the boards `brain-figshare` and `brain-bdneuro`. The models are research models, not medical devices.

The topic is limited to the tumor type. No open dataset of a neurological disease was found with subject ids, a fixed split and terms that allow a public board: the OASIS and ADNI agreements forbid sharing the data, and the Alzheimer slice sets on Kaggle have no clear source. Volumes (3D) wait for a reader of NIfTI files.

## 1. Install

```bash
pip install "tysirai[vision,data,report,matlab]"   # matlab: h5py, the MATLAB v7.3 slice files
```

## 2. Datasets

| Card | Slices | Patients | Classes | Splits | License |
|---|---|---|---|---|---|
| `tysirai/Figshare-Brain-Tumor@v1` | 3,064 | 233 | meningioma 708, glioma 1,426, pituitary tumor 930 | the 5 folds of `cvind.mat`, by patient | CC BY 4.0 |
| `tysirai/BDNeuro-Brain-Tumor@v1`, variant `without-figshare` | 412 images | not known | meningioma 167, glioma 121, pituitary tumor 124 | `all` (not official) | CC BY 4.0 |

The release of Cheng et al. (figshare, version 8) holds one MATLAB v7.3 file per slice. The label reader `brain.figshare` reads the slice, its tumor type and its patient from each file; the image is the slice converted to 8 bits as the README of the release does it (`uint8(255/(max-min)*(im-min))`, MATLAB rounding), in the three channels of an RGB image. The card reads a copy in which each file of the release, unchanged, is in the folder of its patient:

```bash
# RELEASE: the four zip files unzipped into one folder, with cvind.mat and "README 2024.txt"
python -m tysirai.packs.brain.layout RELEASE OUT
tysirai data scan OUT
```

The sample id is then `<patient>/<n>.mat`, so the intervals of a board resample whole patients (the card, `samples.cluster`). No patient is in two folds of `cvind.mat`, when slice `n.mat` is entry `n` of the file (checked on the copy; the README does not state the order). Many papers split the slices at random, so slices of one patient fall on both sides of the split; their scores are not comparable with the folds.

BDNeuro-MRI (Mendeley Data, version 9) is said by its record to come from a hospital in Bangladesh, with no duplicates across its splits. 4,742 of its 5,154 tumor images (92%) are slices of the Figshare dataset, often mirrored, rotated or with another contrast. `scripts/brain_bdneuro.py` finds them and writes the manifest of the variant `without-figshare`, the 412 tumor images that are no Figshare slice:

1. Four scores of each image against its closest Figshare slice: the pixel correlation at 128 x 128; the same after cropping to the head, over the 8 flips and rotations by 90 degrees; the same after histogram equalization; and the ORB keypoint inliers of a RANSAC similarity transform with the 5 closest slices by DINOv2-base embeddings.
2. Figshare has no slice without a tumor, so the 787 images of class `no_tumor` show how high an image that is no Figshare slice can score. A tumor image is kept when each of its four scores is at most 0.93 of the largest score of those images.
3. The kept images were looked at once (the 16 closest and 16 at random, each beside its closest Figshare slice): none was a Figshare slice. Copies with heavier changes may remain.

```bash
# RELEASE: Brain_Tumor_MRI_Dataset_Final.zip unzipped (train, val, test)
tysirai data scan RELEASE
```

The label reader `brain.bdneuro` reads the class from the folder of each image and the image as RGB. The release has no patient ids, so several images may be of one patient.

## 3. Protocols

| Protocol | Test set | Training data of a model | Metrics |
|---|---|---|---|
| `brain/figshare@v1` | fold 1: 542 slices of 45 patients | folds 2 to 5 | balanced accuracy (primary), accuracy, macro F1 |
| `brain/figshare-fold2@v1` to `-fold5@v1` | fold 2 (679 slices), 3 (572), 4 (628) or 5 (643) | the other four folds | the same |
| `brain/bdneuro@v1` | the 412 BDNeuro images of `without-figshare` (external) | Figshare, never BDNeuro | the same |

The benchmark `brain/figshare-folds@v1` lists the 5 folds; fold `k` (0 to 4) tests on the split `fold(k+1)` of the card. Each Figshare protocol names its fold of this benchmark, so the five protocols give the five-fold mean. A model card names each fold it was trained on, and a run on a fold of its training data is refused.

## 4. Linear probes

One recipe `probe/1` ([training](../../guides/training.md), section 7) per encoder: `src/tysirai/packs/brain/recipes/<encoder>-figshare-v1.yaml`, with `<encoder>` one of `dinov2-vitl`, `vitl-in21k`, `rad-dino`, `biomedclip`, `radimagenet-resnet50`, `medsiglip-448`.

1. Fit. A scikit-learn logistic regression on the standardized features of the frozen encoder, for each `C` of 0.00001 to 10 (one per power of ten). Folds 2 to 5 (2,522 slices) are the training data. The `C` with the best balanced accuracy on 10% of their patients (269 slices, drawn with seed 0; `holdout_group` keeps all slices of a patient on one side) is kept, then the probe is fitted again on all 2,522 slices.
2. The scores are those of `tysirai evaluate` on fold 1 (542 slices of 45 patients, no patient in the training folds), with the 95% bootstrap interval of the evaluator.
3. BiomedCLIP. The encoder `tysirai/BiomedCLIP@v1` is the image encoder of `tysirai/BiomedCLIP-ZeroShot-CXR@v2` without its prompt head; on 8 synthetic images its features equal those of the zero-shot model. It was pretrained on PMC-15M, figure and caption pairs of PubMed Central articles; whether Figshare slices are among them is not known.
4. RadImageNet. The encoder `tysirai/RadImageNet-ResNet50@v1` holds `ResNet50.pt` of the PyTorch release of [BMEII-AI/RadImageNet](https://github.com/BMEII-AI/RadImageNet) (MIT), the keys renamed to those of a torchvision ResNet-50 (node `brain.ResNetEncoder@1`). On 8 synthetic images its features equal those of the `Backbone` of the `pytorch_example.ipynb` of the repository with the same weights. The input is scaled as `(x - 127.5) / 127.5`, as in that notebook; the model card of the Hub copy Lab-Rasool/RadImageNet gives the ImageNet mean and std instead, and the graph follows the code of the authors. RadImageNet holds CT, MRI and ultrasound images, neurologic pathology among them; whether Figshare slices are among them is not known.
5. MedSigLIP. The encoder `tysirai/MedSigLIP-448@v1` reads the vision tower of [google/medsiglip-448](https://huggingface.co/google/medsiglip-448) at a pinned commit (node `brain.HubSigLIPVision@1`); TysirAI hosts no copy of the weights, and each user accepts the Health AI Developer Foundations terms on the Hub. The graph resizes the shorter side to 448 and crops the center; the `SiglipImageProcessor` of the repository resizes the whole image to 448 x 448, which is the same on a square image, and all Figshare slices are square (512 x 512, 15 of 256 x 256). On 8 synthetic square images its pixels agree with the processor within 2 gray levels, and its features equal `get_image_features` of transformers. Google states that MedSigLIP was trained on slices of CT and MRI volumes among other images; whether Figshare slices are among them is not known.

| Encoder | Balanced accuracy | Accuracy | Macro F1 | C |
|---|---|---|---|---|
| `ViT-L-IN21k` | 0.935 [0.912, 0.955] | 0.935 | 0.925 | 0.01 |
| `BiomedCLIP` | 0.929 [0.905, 0.950] | 0.930 | 0.920 | 0.01 |
| `RAD-DINO` | 0.900 [0.874, 0.925] | 0.897 | 0.884 | 0.01 |
| `DINOv2-ViT-L` | 0.891 [0.862, 0.918] | 0.895 | 0.881 | 1 |
| `MedSigLIP-448` | 0.961 [0.943, 0.977] | 0.961 | 0.955 | 1 |
| `RadImageNet-ResNet50` | 0.896 [0.869, 0.922] | 0.897 | 0.884 | 0.01 |

1. No fit kept an end of the grid of `C`.
2. The intervals of the first two rows overlap, and so do those of the next two, so these pairs are not ranked. The interval of MedSigLIP overlaps those of ViT-L-IN21k and BiomedCLIP at their upper ends, and that of RadImageNet overlaps those of RAD-DINO and DINOv2. The board resamples patients and decides the groups.
3. Staging. `scripts/brain_models.py encoder STAGING_DIR` writes the BiomedCLIP encoder folder, its fidelity set and its card. `scripts/brain_models.py probe FIT_DIR EVAL_JSON STAGING_DIR` writes the probe folder `<encoder>-Figshare`, its fidelity set and its card, after it checks that the fit is of a brain recipe (folds, holdout by patient, target, classes) and that the run scored that model on `brain/figshare@v1` (its content hash). A fit on the folds other than fold k gives `<encoder>-Figshare-fold<k>`, scored on `brain/figshare-fold<k>@v1`. The folder holds the linear head and not the weights of the encoder, which come from its own repository. A fit of the staged BiomedCLIP encoder gives its card with `--encoder-card`. `scripts/brain_models.py encoder STAGING_DIR --radimagenet RESNET50_PT` writes the RadImageNet encoder after it checks the SHA-256 of the file; `scripts/brain_medsiglip.py encoder STAGING_DIR` writes the MedSigLIP encoder from the files of the Hub cache. The card names the four benchmark folds the probe was trained on. A fit of a staged encoder copies its recipe with `model` set to the `file://` folder of that encoder, and `probe` takes its card with `--encoder-card`.
4. Published. The encoders `tysirai/BiomedCLIP@v1`, `tysirai/RadImageNet-ResNet50@v1` and `tysirai/MedSigLIP-448@v1` and the probes `tysirai/<encoder>-Figshare@v1` (`DINOv2-ViT-L`, `ViT-L-IN21k`, `RAD-DINO`, `BiomedCLIP`, `RadImageNet-ResNet50`, `MedSigLIP-448`) are on the Hub; each passed `tysirai models check` once loaded from there.

### 4.1 Five folds

The papers that keep the patients of Figshare apart report the mean over the 5 folds of `cvind.mat`, not fold 1 alone. The same recipes were fitted on each set of four folds and scored on the fifth; fold 1 is the run of the table above, and folds 2 to 5 are scored on `brain/figshare-fold2@v1` to `brain/figshare-fold5@v1` of the catalog. These differ from `brain/figshare@v1` only in the test split, which each names as its fold of the benchmark `brain/figshare-folds@v1` (field `fold`, [protocols](../../reference/protocols.md)). These folds are not on the board.

| Encoder | Balanced accuracy, folds 1 to 5 | Mean (SD) | Accuracy | Macro F1 |
|---|---|---|---|---|
| `MedSigLIP-448` | 0.961, 0.939, 0.940, 0.946, 0.940 | 0.945 (0.010) | 0.951 | 0.945 |
| `BiomedCLIP` | 0.929, 0.898, 0.924, 0.898, 0.890 | 0.908 (0.017) | 0.918 | 0.907 |
| `ViT-L-IN21k` | 0.935, 0.893, 0.915, 0.926, 0.867 | 0.907 (0.027) | 0.915 | 0.904 |
| `DINOv2-ViT-L` | 0.891, 0.884, 0.894, 0.922, 0.871 | 0.892 (0.019) | 0.899 | 0.888 |
| `RAD-DINO` | 0.900, 0.876, 0.853, 0.890, 0.831 | 0.870 (0.028) | 0.882 | 0.868 |
| `RadImageNet-ResNet50` | 0.896, 0.847, 0.889, 0.891, 0.828 | 0.870 (0.031) | 0.881 | 0.866 |

1. Accuracy and macro F1 are means over the 5 folds; SD is the sample standard deviation of the 5 balanced accuracies.
2. `C` is chosen again on each fold (10% of the patients of its training folds); no fit kept an end of the grid.
3. Fold 1 gives the highest balanced accuracy of five of the six encoders, 0.016 to 0.030 above their five-fold mean; for DINOv2 it is 0.001 below. The fold-1 board is therefore optimistic for most encoders.
4. MedSigLIP is first on every fold. BiomedCLIP and ViT-L-IN21k differ by 0.001 in the mean, and RAD-DINO and RadImageNet have the same mean to three decimals.
5. The papers report accuracy over 5 folds of fine-tuned or masked models (97.3 and 96.82 for Díaz-Pernas et al. 2021 and Akter et al. 2026, see the [literature tables](https://tysirai.com/literature/)); these are frozen encoders with a linear probe and no tumor mask.

### 4.2 Seeds

The seed of a `probe/1` recipe draws the patients that choose `C` (item 1 above); the published probes use seed 0. The six recipes were fitted again with seeds 0 to 4 and scored on fold 1 with `brain/figshare@v1` ([#784](https://github.com/tysirai/tysirai/issues/784)). These runs are not on the board.

| Encoder | Balanced accuracy, seeds 0 to 4 | Mean (SD) | Max - min | `C`, seeds 0 to 4 |
|---|---|---|---|---|
| `MedSigLIP-448` | 0.961, 0.969, 0.961, 0.969, 0.959 | 0.964 (0.005) | 0.010 | 1, 0.001, 1, 0.001, 0.0001 |
| `ViT-L-IN21k` | 0.935, 0.940, 0.935, 0.932, 0.925 | 0.933 (0.005) | 0.015 | 0.01, 0.001, 0.01, 0.1, 1 |
| `BiomedCLIP` | 0.929, 0.929, 0.910, 0.929, 0.929 | 0.925 (0.008) | 0.018 | 0.01, 0.01, 0.001, 0.01, 0.01 |
| `RadImageNet-ResNet50` | 0.896, 0.891, 0.896, 0.891, 0.888 | 0.893 (0.004) | 0.009 | 0.01, 0.001, 0.01, 0.001, 1 |
| `RAD-DINO` | 0.900, 0.900, 0.888, 0.906, 0.869 | 0.892 (0.015) | 0.037 | 0.01, 0.01, 0.1, 0.001, 1 |
| `DINOv2-ViT-L` | 0.891, 0.890, 0.891, 0.891, 0.891 | 0.891 (0.001) | 0.001 | 1, 10, 1, 1, 1 |

1. Seed 0 gives the published value of each probe.
2. The spread comes from the choice of `C` only: two seeds that choose the same `C` give the same score.
3. The spread over the seeds is as large as the gaps between neighbours. RAD-DINO, RadImageNet and DINOv2 differ by at most 0.002 in the mean, while RAD-DINO alone moves by 0.037. Its five-seed mean is below that of RadImageNet, which the board puts in the next group (section 6), so the order of these three rows depends on the seed.
4. MedSigLIP is first with every seed, and the lowest score of the next two (0.910) stays above the highest of the last three (0.906).

## 5. Zero-shot

`tysirai/BiomedCLIP-ZeroShot-Brain@v1` scores each slice against one prompt per class, "this is a photo of " (the template of the BiomedCLIP README) followed by `meningioma`, `glioma` or `pituitary tumor`, with the image encoder of `tysirai/BiomedCLIP@v1` and the prompt embeddings of the original text encoder. The prompts are ours and were fixed before any score on Figshare was seen. `scripts/brain_biomedclip.py` exports the prompt embeddings with open_clip, stages the model and checks it against the original model (largest difference of the probabilities on the 8 fidelity images: 2.5e-6).

| Model | Balanced accuracy | Accuracy | Macro F1 |
|---|---|---|---|
| `BiomedCLIP-ZeroShot-Brain` | 0.599 [0.565, 0.628] | 0.535 | 0.488 |
| `MedSigLIP-ZeroShot-Brain` | 0.543 [0.512, 0.572] | 0.437 | 0.415 |
| `MedGemma-4B-ZeroShot-Brain` | 0.460 [0.423, 0.499] | 0.530 | 0.473 |

Chance is 0.333. The probes of section 4, trained on folds 2 to 5, score 0.29 to 0.34 higher than the zero-shot BiomedCLIP.

`tysirai/MedSigLIP-ZeroShot-Brain@v1` (on the Hub, passed `tysirai models check` once loaded from there) uses the same prompts, padded to 64 tokens as the README of MedSigLIP does, the normalized image embedding of `tysirai/MedSigLIP-448@v1` and the logit scale of the model; on the 8 fidelity images its probabilities equal the softmax of `logits_per_image` of transformers within 1e-4 (`scripts/brain_medsiglip.py zeroshot STAGING_DIR`). The README resizes with `tf.image.resize` to reproduce its own results; TysirAI has no TensorFlow and resizes as the image processor of the repository does.

`MedGemma-4B-ZeroShot-Brain` asks `google/medgemma-4b-it` (commit `290cda5eecc`, bfloat16) one question per slice through `vlm.ChoiceScore@1` ([VLMs](../../guides/vlm.md)): the system message "You are an expert radiologist." of the examples of the MedGemma README, then "What type of brain tumor does this MRI slice show?" with the options A. meningioma, B. glioma, C. pituitary tumor and "Answer with the letter of the correct option only.". The probability of a class is the softmax over the three letters at the first answer token; no text is generated. The prompt is ours and was fixed before any score on Figshare was seen. `scripts/brain_medgemma.py` stages the model; on the 8 fidelity images the letter generated by transformers is the class of highest probability for all 8.

Notes:

1. All six orders of the options (`scripts/brain_medgemma.py stage --order` and `order`), on the same 542 slices, run together on one NVIDIA A100 (#786):

   | Options | Balanced accuracy | Same class as the protocol order | Slices answered meningioma, glioma, pituitary tumor |
   |---|---|---|---|
   | A. meningioma, B. glioma, C. pituitary tumor (protocol) | 0.455 | | 117, 329, 96 |
   | A. meningioma, B. pituitary tumor, C. glioma | 0.400 | 89.9% | 117, 362, 63 |
   | A. glioma, B. meningioma, C. pituitary tumor | 0.427 | 83.9% | 176, 269, 97 |
   | A. glioma, B. pituitary tumor, C. meningioma | 0.514 | 83.0% | 77, 333, 132 |
   | A. pituitary tumor, B. meningioma, C. glioma | 0.499 | 84.9% | 64, 365, 113 |
   | A. pituitary tumor, B. glioma, C. meningioma | 0.522 | 85.8% | 79, 345, 118 |

   The mean of the six is 0.470, and 65.5% of the slices get the same class in all six. The 95% bootstrap interval of the mean over the orders and the patients is [0.397, 0.539]. The scores depend on the position of an option, not only on its name. The row above (0.460) is an earlier run of the protocol order on an NVIDIA L4; two of the other orders gave 0.522 and 0.512 there. The board keeps the protocol order, fixed before the scores were seen.
2. Fold 1 holds 112 meningioma, 245 glioma and 185 pituitary tumor slices. The model answers glioma for 269 to 365 slices, more than there are in every order, so the excess of glioma is a preference for that class, not for one letter.
3. The README of MedGemma lists no brain MRI dataset among its training data, and part of the data is not published, so whether Figshare slices are among it is not known.
4. The runs of MedGemma did not record how much probability the three letters hold together at the first answer token (`answer_mass`, [VLMs](../../guides/vlm.md), item 9), so it is not known here.

## 6. Board

`boards/brain-figshare.yaml` of the catalog ranks the nine published models on `brain/figshare@v1` by balanced accuracy, from runs that read the variant `by-patient`:

```bash
tysirai leaderboard build brain-figshare --out BOARD_DIR
```

The board resamples patients for its intervals, so they are wider than those of `tysirai evaluate` (sections 4 and 5). Its groups in snapshot `2026.4`: MedSigLIP, ViT-L-IN21k, BiomedCLIP and RAD-DINO (1), RadImageNet and DINOv2 (2), the two zero-shot CLIP models (3) and MedGemma 4B (4). The Space [tysirai/Brain-Leaderboard](https://huggingface.co/spaces/tysirai/Brain-Leaderboard) shows it; the snapshot is in [brain results](results.md). The board `brain-figshare-5fold` ranks the same models over the five folds, with one probe per fold (`tysirai/<encoder>-Figshare-fold<k>@v1` for folds 2 to 5).

## 7. External test: BDNeuro-MRI

The published models, by their Hub names, on `brain/bdneuro@v1`: the 412 tumor images of BDNeuro-MRI that are no Figshare slice (section 2). No model was trained or tuned on BDNeuro. The interval is the 95% bootstrap interval of `tysirai evaluate`, which resamples images (the release has no patient ids).

| Model | Balanced accuracy | Accuracy | Macro F1 | Fold 1 of Figshare |
|---|---|---|---|---|
| `BiomedCLIP-Figshare` (probe) | 0.727 [0.684, 0.769] | 0.718 | 0.718 | 0.929 |
| `BiomedCLIP-ZeroShot-Brain` | 0.669 [0.622, 0.714] | 0.670 | 0.667 | 0.599 |
| `MedSigLIP-448-Figshare` (probe) | 0.666 [0.622, 0.705] | 0.667 | 0.649 | 0.961 |
| `MedSigLIP-ZeroShot-Brain` | 0.631 [0.596, 0.664] | 0.665 | 0.595 | 0.543 |
| `ViT-L-IN21k-Figshare` (probe) | 0.527 [0.480, 0.567] | 0.498 | 0.485 | 0.935 |
| `RadImageNet-ResNet50-Figshare` (probe) | 0.499 [0.465, 0.535] | 0.485 | 0.442 | 0.896 |
| `RAD-DINO-Figshare` (probe) | 0.465 [0.427, 0.501] | 0.437 | 0.404 | 0.900 |
| `DINOv2-ViT-L-Figshare` (probe) | 0.444 [0.411, 0.479] | 0.420 | 0.371 | 0.891 |
| `MedGemma-4B-ZeroShot-Brain` | 0.395 [0.365, 0.425] | 0.350 | 0.293 | 0.460 |

1. Every probe loses 0.20 to 0.45 of balanced accuracy from fold 1 of Figshare to BDNeuro. The two zero-shot CLIP models, which never saw Figshare labels, score higher on BDNeuro than on Figshare; BiomedCLIP zero-shot is level with the MedSigLIP probe (0.669 against 0.666) and above the other four probes.
2. The probes of the two encoders pretrained on image and text pairs of medical papers (BiomedCLIP, MedSigLIP) hold up best; the probes of the encoders pretrained on images alone (ViT-L-IN21k, RadImageNet, RAD-DINO, DINOv2) fall to 0.44 to 0.53 (chance is 0.333).
3. BDNeuro mixes sources, sequences and sizes (the card), while Figshare holds T1-weighted contrast-enhanced slices of two hospitals; the drop measures the shift between the two, not a single cause.
4. The board `brain-bdneuro` of the catalog ranks the same nine models from runs of the models read from the Hub; the Space shows it beside `brain-figshare`, and its snapshot `2026.2` is in [brain results](results.md), section 3.
