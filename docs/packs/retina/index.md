# Retina models

Encoders of color fundus photographs of the `retina` pack (#397). Each encoder gives one embedding per photograph. A linear probe (recipe `probe/1`) adds a classifier; the datasets and protocols are in section 3, the probes in section 4, and their boards in [retina results](results.md). They are research models, not medical devices.

## 1. Nodes

| Node | Role | Meaning |
|---|---|---|
| `retina.FLAIRPreprocess@1` | preprocessing | images `(B, 3, H, W)` uint8 to the input of FLAIR: intensities in [0, 1], the longer side resized to `size` (bilinear, antialiasing), zeros padded to the right and the bottom up to `size x size`; no mean or std, as `FLAIRModel.preprocess_image` of the original code |
| `retina.FLAIRVision@1` | backbone, family `resnet` | the image encoder of FLAIR: a torchvision ResNet-50 without its classifier (2,048 features), L2 normalized, a linear projection without bias to `dim`, L2 normalized; the weights are in the graph |
| `retina.RETFound@1` | backbone, family `vit` | a timm vision transformer (`arch`, `args`) with the weights of a RETFound checkpoint (`.pth`) of a Hub repository at a commit, checked against its SHA-256 and kept out of the graph |

`retina.RETFound@1` is an `external` node, like the `Hub` nodes of the histopathology pack ([histopathology models](../histo/index.md), section 2). It reads the checkpoint as the fine-tuning code of RETFound (`main_finetune.py`) does:

1. the state dict under `key` (`model` for the MAE checkpoints, `teacher` for DINOv2), read by the restricted loader of TysirAI: the training arguments saved with the MAE checkpoints (`argparse.Namespace`) are read as empty stand-ins, never run;
2. the prefix `backbone.` removed, `mlp.w12` and `mlp.w3` renamed to `mlp.fc1` and `mlp.fc2`;
3. the position embedding interpolated (bicubic, corners not aligned) to the grid of the network;
4. the keys the network has not (the MAE decoder, the DINO heads, a text encoder) left out; a missing key other than `fc_norm` stops the load.

The pooling comes from the timm arguments: `global_pool: avg` is the mean of the patch tokens, then `fc_norm` (the `global_pool` of RETFound). The MAE checkpoints have no `fc_norm`, so it keeps its initial values (weight one, bias zero), as at the start of fine-tuning. Without `global_pool` the features are the class token after the last norm. `dtype` defaults to `float32` (no autocast).

## 2. Encoders

| Model | Repository and commit | Network | Features | License |
|---|---|---|---|---|
| `FLAIR` | `jusiro2/FLAIR` at `5f6bdd0a` | ResNet-50 and projection, 512 x 512 input | normalized projection, 512 | Apache-2.0, hosted |
| `RETFound-MAE-CFP` | `YukunZhou/RETFound_mae_natureCFP` at `556830f7` | ViT-L/16, 224 | mean of the patch tokens, then `fc_norm`, 1,024 | CC BY-NC 4.0, gated |
| `RETFound-DINOv2-MEH` | `YukunZhou/RETFound_dinov2_meh` at `6dff4c76` | ViT-L/14 (DINOv2), 518 interpolated to 224 | class token, 1,024 | CC BY-NC 4.0, gated |
| `UrFound` | `yyyyk/UrFound` at `44c2700f` | ViT-B/16, 224 | mean of the patch tokens, then `fc_norm`, 768 | MIT |
| `DINOv2-ViT-L` | `timm/vit_large_patch14_dinov2.lvd142m` at `4741e1ca` | ViT-L/14 (DINOv2, LVD-142M), 518 interpolated to 224 | class token, 1,024 | Apache-2.0, baseline |
| `ViT-L-IN21k` | `timm/vit_large_patch16_224.augreg_in21k_ft_in1k` at `0930ab33` | ViT-L/16, supervised on ImageNet-21k then ImageNet-1k, 224 | class token, 1,024 | Apache-2.0, baseline |

1. Preprocessing. FLAIR: `retina.FLAIRPreprocess@1` with size 512. RETFound, UrFound and the two baselines: the evaluation transform of RETFound, `Resize(256)` bicubic, `CenterCrop(224)`, ImageNet mean and std (`histo.Preprocess@2`).
2. TysirAI hosts the weights of FLAIR only. RETFound and UrFound load the checkpoint of their repository at the pinned commit (`retina.RETFound@1`), and the two baselines the timm checkpoint of theirs (`histo.HubTimmViT@1`; `drop_head` leaves out the ImageNet classifier of `ViT-L-IN21k`). The two RETFound repositories are gated: accept their terms on the Hub and set a Hugging Face token (`HF_TOKEN`).
3. The code and the weights of RETFound are under CC BY-NC 4.0 (the LICENSE of github.com/rmaphoh/RETFound and the README of each repository): non-commercial use only. They are in the pack as an exception to the rule of the histopathology pack, which leaves out non-commercial encoders.
4. Fidelity. `scripts/retina_encoders.py` writes the model folders, the fidelity sets (8 synthetic images of 256 x 320, not square, so that the FLAIR padding is used) and the cards. It first compares each graph with the original code, copied unchanged: `VisionModel` and `FLAIRModel.preprocess_image` of the `model.py` of FLAIR; the `models_vit.py` and the checkpoint loading of the fine-tuning code of RETFound and UrFound, with their evaluation transform. It stops above 1e-3. On CPU all four gave a difference of 0, and on an NVIDIA L4 FLAIR differed by at most 4e-05 (cosine similarity 1.000000) and the three others by 0. The original of the two baselines is timm itself, loading the same file with `pretrained=True`; both gave 0 on CPU and on an NVIDIA L4.
5. The text encoders of FLAIR (Bio_ClinicalBERT) and UrFound are left out: the probes use the image embedding.
6. The two baselines saw no retina image (DINOv2 on LVD-142M, the supervised ViT on ImageNet): their probes show what the retina pretraining of the four other encoders adds.

## 3. Datasets and protocols

Two catalog cards, both under CC BY 4.0 ([retina dataset licenses](dataset-licenses.md)). The data are on IEEE DataPort, behind a free IEEE login; TysirAI hosts no image.

| Card | Release | Splits | Layers | Label reader |
|---|---|---|---|---|
| `tysirai/IDRiD-Cls@v1` | "B. Disease Grading" of IDRiD | train 413, test 103 | `dr_grade` (0 to 4), `dme_grade` (0 to 2) | `retina.idrid` |
| `tysirai/RFMiD-Cls@v1` | "B. RFMiD_Challenge_Dataset" of RFMiD | train 1,920, valid 640, test 640 | `diseases` (28 labels), `disease_risk` (0 or 1) | `retina.rfmid` |

1. Both releases keep one folder of images and one CSV file of labels per split, and the image names restart in each split (`IDRiD_001.jpg` is in train and in test). The readers match an image by its split (Training, Validation or Testing in the name of its folder) and its file name.
2. RFMiD has two releases of the same 3,200 images: A labels 45 conditions, B merges the diseases of 10 images or fewer into OTHER, 28 labels in all. The card uses B, the labels of the RIADD challenge; `retina.rfmid` refuses the label files of A.
3. The archive of RFMiD has LZMA entries, which old versions of `unzip` cannot extract; check that the copy has 3,200 images, or run `tysirai data scan` on it.

| Protocol | Benchmark | Target | Primary | Other metrics |
|---|---|---|---|---|
| `retina/idrid-dr@v1` | `retina/idrid-official@v1` | `dr_grade`, 5 grades | `quadratic_kappa` | accuracy, balanced accuracy, macro F1 |
| `retina/idrid-dme@v1` | `retina/idrid-official@v1` | `dme_grade`, 3 grades | `quadratic_kappa` | accuracy, balanced accuracy, macro F1 |
| `retina/rfmid@v1` | `retina/rfmid-official@v1` | `diseases`, 28 labels | `auroc_mean` | AUROC per label |
| `retina/rfmid-risk@v1` | `retina/rfmid-official@v1` | `disease_risk`, normal or abnormal | `auroc` | accuracy, balanced accuracy, macro F1 |

1. The grades are ordered, so the IDRiD protocols rank by Cohen's kappa with quadratic weights of the predicted grade.
2. The test splits are small: IDRiD has 5 test images of retinopathy grade 1, and four labels of RFMiD have 2 or 3 test positives. Their scores have wide confidence intervals.
3. 506 of the 640 test images of RFMiD are abnormal, so `retina/rfmid-risk@v1` ranks by AUROC, not accuracy.
4. The RIADD challenge ranked by a combined score of its own; the protocols do not reproduce it.

## 4. Linear probes

One recipe `probe/1` ([training](../../guides/training.md), section 7) per encoder and protocol, 24 in all: `src/tysirai/packs/retina/recipes/<encoder>-<protocol>-v1.yaml`, with `<encoder>` one of `retfound-mae`, `retfound-dinov2`, `flair`, `urfound`, `dinov2-vitl`, `vitl-in21k`, and `<protocol>` one of `idrid-dr`, `idrid-dme`, `rfmid-risk`, `rfmid`.

1. Fit. A scikit-learn logistic regression on the standardized features of the frozen encoder (float32), for each `C` of 0.00001 to 10 (one per power of ten); the `C` with the best primary metric of the protocol on the validation images is kept: `quadratic_kappa` for the IDRiD grades, `auroc` for the disease risk of RFMiD, `auroc_mean` (one regression per label) for the 28 labels.
2. IDRiD has no validation part: `C` is chosen on 10% of the official training images (41, drawn with seed 0), then the probe is fitted again on all 413. RFMiD: `C` is chosen on the official validation split (640), and the probe is fitted on the official training split only (1,920).
3. The scores are those of `tysirai evaluate` on the official test split (IDRiD 103 images, RFMiD 640), with the 95% bootstrap interval of the evaluator.
4. Before the runs, each of the six encoder folders passed `tysirai models check` (its fidelity set, section 2, item 4) on the GPU of the runs (NVIDIA L4).

| Encoder | IDRiD DR, quadratic kappa | IDRiD DME, quadratic kappa | RFMiD risk, AUROC | RFMiD 28 labels, mean AUROC | C (DR, DME, risk, labels) |
|---|---|---|---|---|---|
| `RETFound-MAE-CFP` | 0.550 [0.387, 0.687] | 0.595 [0.439, 0.741] | 0.970 [0.958, 0.980] | 0.853 [0.822, 0.889] | 10, 0.001, 0.01, 0.01 |
| `RETFound-DINOv2-MEH` | 0.670 [0.519, 0.799] | 0.773 [0.650, 0.876] | 0.960 [0.946, 0.974] | 0.887 [0.860, 0.914] | 1, 0.1, 0.001, 0.01 |
| `FLAIR` | 0.774 [0.650, 0.867] | 0.753 [0.614, 0.864] | 0.980 [0.971, 0.988] (test overlap) | 0.896 [0.872, 0.921] (test overlap) | 0.01, 0.1, 0.00001, 0.01 |
| `UrFound` | 0.669 [0.519, 0.791] | 0.751 [0.615, 0.868] | 0.983 [0.974, 0.990] (test overlap) | 0.919 [0.896, 0.947] (test overlap) | 0.1, 0.01, 0.001, 0.01 |
| `DINOv2-ViT-L` | 0.592 [0.436, 0.725] | 0.736 [0.605, 0.845] | 0.971 [0.959, 0.981] | 0.867 [0.841, 0.893] | 0.01, 0.1, 0.01, 0.01 |
| `ViT-L-IN21k` | 0.536 [0.383, 0.663] | 0.685 [0.541, 0.811] | 0.970 [0.958, 0.981] | 0.880 [0.855, 0.908] | 0.1, 1, 0.01, 0.01 |

1. Test overlap. FLAIR and UrFound were pretrained on the images of RFMiD, test split included, so their RFMiD scores are not those of models that never saw the test images. FLAIR: `local_data/prepare_partitions.py` of github.com/jusiro/FLAIR (the same file at the commit of section 2) reads the training, validation and test splits of RFMiD, with their labels written as text. UrFound: table 1 of its README lists RFMiD (3,170 images) among its pretraining data. The cards of their RFMiD probes name `tysirai/RFMiD-Cls` among the training data, so the boards mark these rows (`test_overlap`).
2. IDRiD. FLAIR read the training images of the disease grading set (with their grades) and of the segmentation set, not the test images of the grading set; none of the 54 training images of the segmentation set is byte-identical to one of the 103 grading test images. UrFound lists no IDRiD set. The model cards of the two RETFound checkpoints name no IDRiD or RFMiD set (the card of the DINOv2 checkpoint names a part of the AlzEye data). These rows are not marked.
3. The edges of the grid. Two fits kept an end of the grid of `C`: `RETFound-MAE-CFP` on the DR grade (10; the holdout kappa was 0.81 to 0.84 for every `C` of 0.01 to 10) and `FLAIR` on the disease risk (0.00001; the validation AUROC was 0.960 to 0.965 for every `C`). The scores are flat there, so the grid was not widened.
4. The intervals are wide on IDRiD (103 test images, 5 of DR grade 1), and `C` is chosen on 41 images, so the IDRiD ranking is uncertain. 506 of the 640 RFMiD test images are abnormal, and four labels have 2 or 3 test positives (section 3).
5. Staging. `scripts/retina_encoders.py --staging STAGING_DIR --probe FIT_DIR --encoder NAME --data PROTOCOL --scores EVAL_JSON` writes the model folder `<encoder>-IDRiD-DR`, `-IDRiD-DME`, `-RFMiD-Risk` or `-RFMiD` (the encoder graph and the linear head), its fidelity set (the 8 synthetic images of section 2, made on CPU; tolerance 0.01 on the logits, 0.001 on the probabilities) and its card, after it checks that the fit is of the recipe (splits, holdout, target, classes and encoder) and that the run scored that model on the protocol of the catalog (its content hash, as the board checks it). The card names the benchmark part the probe was fitted on, the RFMiD validation part where it chose C, and the catalog datasets in the pretraining data of the encoder (`PRETRAINED_ON`). The folders of the RETFound and baseline probes hold the head only; those of FLAIR also hold its encoder weights.
