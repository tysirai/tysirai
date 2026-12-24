# Brain MRI

The `brain` pack classifies the tumor type of 2D brain MRI slices (#586). It holds the label reader of the Figshare brain tumor dataset and the script that lays its copy out by patient; the encoders, their linear probes and the boards follow. The models are research models, not medical devices.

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
