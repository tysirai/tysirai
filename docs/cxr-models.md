# Chest X-ray models

Multi-label chest X-ray classifiers of the `cxr` pack (`pip install "tysirai[cxr]"`), for the protocol `cxr/nih14@v1` ([protocols](protocols.md), section 12): one probability for each of the 14 findings of NIH ChestX-ray14. They are research models, not medical devices.

## 1. NIH ChestX-ray14 labels

The label reader `cxr.nih14` reads `Data_Entry_2017_v2020.csv` of a local copy and gives each image its 14 findings as a list of 0 and 1, in the order of the NIH README (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia). `No Finding` gives fourteen 0. An unknown finding, or `No Finding` with another finding, is refused.

`python -m tysirai.packs.cxr COPY` prints the official split of every image, from `train_val_list.txt` and `test_list.txt`, for `scripts/make_manifest.py --assign`.

## 2. Nodes

| Node | Role | Meaning |
|---|---|---|
| `cxr.XRVPreprocess@1` | preprocessing | the preprocessing of TorchXRayVision: scale to [-1024, 1024], mean of the channels, centred square crop, resize to `size` (default 224) with scikit-image, as the original |
| `cxr.DenseNet121@1` | backbone, family `densenet` | torchvision DenseNet-121 with a first convolution of `in_channels`; the network of TorchXRayVision has the same modules and names |
| `cxr.ResNet50@1` | backbone, family `resnet` | torchvision ResNet-50 with a first convolution of `in_channels`; the network that the `ResNet` of TorchXRayVision wraps |
| `cxr.Findings@1` | head, family `multilabel` | picks the classes of the protocol from the outputs by index (`select`), in order, and gives their logits and probabilities; with `thresholds`, the calibration of TorchXRayVision (`op_norm`) maps each threshold to 0.5 |

The calibration keeps the order of the probabilities of each class, so the AUROCs are the same with or without it.

## 3. TorchXRayVision DenseNet-121 and ResNet-50

Three classifiers of TorchXRayVision (Cohen et al., arXiv:2111.00595 and arXiv:2002.02497; code Apache-2.0, `torchxrayvision` 1.5.7), with the weights of its release `v1`:

| Model | Weights | Input | Training data (TorchXRayVision) |
|---|---|---|---|
| `XRV-DenseNet121-NIH-CXR` | `densenet121-res224-nih` | 224 x 224 | NIH ChestX-ray14 |
| `XRV-DenseNet121-All-CXR` | `densenet121-res224-all` | 224 x 224 | NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, the Google labels of NIH, OpenI and RSNA Pneumonia |
| `XRV-ResNet50-512-All-CXR` | `resnet50-res512-all` | 512 x 512 | PadChest, NIH ChestX-ray14, RSNA Pneumonia, SIIM-ACR Pneumothorax and VinDr-CXR |

1. The graph is `cxr.XRVPreprocess@1` at the native resolution of the network, `cxr.DenseNet121@1` or `cxr.ResNet50@1` (one channel, 18 outputs) and `cxr.Findings@1`, which picks the 14 NIH findings from the 18 outputs and applies the calibration thresholds of the weights (`op_threshs`, on by default in TorchXRayVision). The ResNet reads images resized to 512 by scikit-image, as the benchmark script of TorchXRayVision (`scripts/model_calibrate.py`) does, so its own resize to 512 does nothing.
2. `scripts/cxr_xrv_original.py export` reads the original weights in an environment with `torchxrayvision` and writes their state dicts and thresholds; `scripts/cxr_models.py` writes the model folders, the fidelity sets (8 synthetic images, no X-ray) and the cards.
3. The port was checked against the original code: `scripts/cxr_xrv_original.py check` runs the pipeline of the TorchXRayVision README on the fidelity images. The largest difference of `multilabel:probs` was 6e-8 for the DenseNets and 0 for the ResNet, within the tolerance of the cards (1e-5).
4. Training data. The three weights were trained by TorchXRayVision on random patient-wise splits of the images, not on the official NIH split, so images of the official test split are likely in their training data. Their cards state it, and the chest X-ray board flags their rows (`test_overlap`, [leaderboards](leaderboards.md), section 3).
5. The license of the weights is not stated in the repository. They are not hosted on the `tysirai` Hub until their authors answer mlmed/torchxrayvision#206.
