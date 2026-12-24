# Brain MRI

The `brain` pack classifies the tumor type of 2D brain MRI slices (#586). It holds the label reader of the Figshare brain tumor dataset, the script that lays its copy out by patient, linear probes of four encoders, a zero-shot model and the board `brain-figshare`. The models are research models, not medical devices.

The topic is limited to the tumor type. No open dataset of a neurological disease was found with subject ids, a fixed split and terms that allow a public board: the OASIS and ADNI agreements forbid sharing the data, and the Alzheimer slice sets on Kaggle have no clear source. Volumes (3D) wait for a reader of NIfTI files.

## 1. Install

```bash
pip install "tysirai[vision,data,report,matlab]"   # matlab: h5py, the MATLAB v7.3 slice files
```

## 2. Datasets

| Card | Slices | Patients | Classes | Splits | License |
|---|---|---|---|---|---|
| `tysirai/Figshare-Brain-Tumor-Cls@v1` | 3,064 | 233 | meningioma 708, glioma 1,426, pituitary tumor 930 | the 5 folds of `cvind.mat`, by patient | CC BY 4.0 |

The release of Cheng et al. (figshare, version 8) holds one MATLAB v7.3 file per slice. The label reader `brain.figshare` reads the slice, its tumor type and its patient from each file; the image is the slice converted to 8 bits as the README of the release does it (`uint8(255/(max-min)*(im-min))`, MATLAB rounding), in the three channels of an RGB image. The card reads a copy in which each file of the release, unchanged, is in the folder of its patient:

```bash
# RELEASE: the four zip files unzipped into one folder, with cvind.mat and "README 2024.txt"
python -m tysirai.packs.brain.layout RELEASE OUT
tysirai data scan OUT
```

The sample id is then `<patient>/<n>.mat`, so the intervals of a board resample whole patients (the card, `samples.cluster`). No patient is in two folds of `cvind.mat`, when slice `n.mat` is entry `n` of the file (checked on the copy; the README does not state the order). Many papers split the slices at random, so slices of one patient fall on both sides of the split; their scores are not comparable with the folds.

## 3. Protocols

| Protocol | Test set | Training data of a model | Metrics |
|---|---|---|---|
| `brain/figshare@v1` | fold 1: 542 slices of 45 patients | folds 2 to 5 | balanced accuracy (primary), accuracy, macro F1 |

The benchmark `brain/figshare-folds@v1` lists the 5 folds; fold `k` (0 to 4) tests on the split `fold(k+1)` of the card. A model card names each fold it was trained on, and a run on a fold of its training data is refused.

## 4. Linear probes

One recipe `probe/1` ([training](../../guides/training.md), section 7) per encoder: `src/tysirai/packs/brain/recipes/<encoder>-figshare-v1.yaml`, with `<encoder>` one of `dinov2-vitl`, `vitl-in21k`, `rad-dino`, `biomedclip`.

1. Fit. A scikit-learn logistic regression on the standardized features of the frozen encoder, for each `C` of 0.00001 to 10 (one per power of ten). Folds 2 to 5 (2,522 slices) are the training data. The `C` with the best balanced accuracy on 10% of their patients (269 slices, drawn with seed 0; `holdout_group` keeps all slices of a patient on one side) is kept, then the probe is fitted again on all 2,522 slices.
2. The scores are those of `tysirai evaluate` on fold 1 (542 slices of 45 patients, no patient in the training folds), with the 95% bootstrap interval of the evaluator.
3. BiomedCLIP. The encoder `tysirai/BiomedCLIP@v1` is the image encoder of `tysirai/BiomedCLIP-ZeroShot-CXR@v2` without its prompt head; on 8 synthetic images its features equal those of the zero-shot model. It was pretrained on PMC-15M, figure and caption pairs of PubMed Central articles; whether Figshare slices are among them is not known.

| Encoder | Balanced accuracy | Accuracy | Macro F1 | C |
|---|---|---|---|---|
| `ViT-L-IN21k` | 0.935 [0.912, 0.955] | 0.935 | 0.925 | 0.01 |
| `BiomedCLIP` | 0.929 [0.905, 0.950] | 0.930 | 0.920 | 0.01 |
| `RAD-DINO` | 0.900 [0.874, 0.925] | 0.897 | 0.884 | 0.01 |
| `DINOv2-ViT-L` | 0.891 [0.862, 0.918] | 0.895 | 0.881 | 1 |

1. No fit kept an end of the grid of `C`.
2. The intervals of the first two rows overlap, and so do those of the last two, so these pairs are not ranked.
3. Staging. `scripts/brain_models.py encoder STAGING_DIR` writes the BiomedCLIP encoder folder, its fidelity set and its card. `scripts/brain_models.py probe FIT_DIR EVAL_JSON STAGING_DIR` writes the probe folder `<encoder>-Figshare`, its fidelity set and its card, after it checks that the fit is of a brain recipe (folds, holdout by patient, target, classes) and that the run scored that model on `brain/figshare@v1` (its content hash). A fit of the staged BiomedCLIP encoder gives its card with `--encoder-card`. The card names the four benchmark folds the probe was trained on.
4. Published. The encoder `tysirai/BiomedCLIP@v1` and the probes `tysirai/<encoder>-Figshare@v1` (`DINOv2-ViT-L`, `ViT-L-IN21k`, `RAD-DINO`, `BiomedCLIP`) are on the Hub; each passed `tysirai models check` once loaded from there.

## 5. Zero-shot

`tysirai/BiomedCLIP-ZeroShot-Brain@v1` scores each slice against one prompt per class, "this is a photo of " (the template of the BiomedCLIP README) followed by `meningioma`, `glioma` or `pituitary tumor`, with the image encoder of `tysirai/BiomedCLIP@v1` and the prompt embeddings of the original text encoder. The prompts are ours and were fixed before any score on Figshare was seen. `scripts/brain_biomedclip.py` exports the prompt embeddings with open_clip, stages the model and checks it against the original model (largest difference of the probabilities on the 8 fidelity images: 2.5e-6).

| Model | Balanced accuracy | Accuracy | Macro F1 |
|---|---|---|---|
| `BiomedCLIP-ZeroShot-Brain` | 0.599 [0.565, 0.628] | 0.535 | 0.488 |

Chance is 0.333. The probes of section 4, trained on folds 2 to 5, score 0.29 to 0.34 higher.

## 6. Board

`boards/brain-figshare.yaml` of the catalog ranks the five published models on `brain/figshare@v1` by balanced accuracy, from runs that read the variant `by-patient`:

```bash
tysirai leaderboard build brain-figshare --out BOARD_DIR
```

The board resamples patients for its intervals, so they are wider than those of `tysirai evaluate` (sections 4 and 5). Its groups: `ViT-L-IN21k` and `BiomedCLIP` (1), `RAD-DINO` and `DINOv2-ViT-L` (2), the zero-shot model (3). The Space [tysirai/Brain-Leaderboard](https://huggingface.co/spaces/tysirai/Brain-Leaderboard) shows it; snapshot `2026.1` is in [brain results](results.md).
