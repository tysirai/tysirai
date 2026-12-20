# Histopathology models

Patch classifiers of the `histo` pack, for the protocols `histo/crc@v1` (CRC-VAL-HE-7K, the nine tissue classes of NCT-CRC-HE) and `histo/pcam@v1` (the test split of PatchCamelyon, metastatic tissue or not) ([protocols](protocols.md), section 15). Each model gives one probability per class. They are research models, not medical devices.

## 1. Labels and benchmarks

1. The label reader `histo.nct_crc` gives each image of a copy of NCT-CRC-HE-100K or CRC-VAL-HE-7K (Kather et al., 2019) its tissue class, from the folder that holds it: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM (adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated stroma, colorectal adenocarcinoma epithelium). An image outside the nine class folders has no label.
2. PatchCamelyon (Veeling et al., 2018) is read from our Hub mirror `tysirai/PatchCamelyon`, whose label column gives 1 when the center 32 x 32 px region of the patch holds tumor tissue.
3. The benchmarks `histo/nct-crc-official@v1` (NCT-CRC-HE-100K for training, CRC-VAL-HE-7K for testing) and `histo/pcam-official@v1` (the train, valid and test files) name the official splits, so a model card can declare the part it was trained on ([benchmarks](benchmarks.md), section 3).

## 2. Nodes

| Node | Role | Meaning |
|---|---|---|
| `histo.Preprocess@1` | preprocessing | images `(B, 3, H, W)` uint8 to the input of an encoder, as the torchvision transforms of the model cards: `Resize(size)` on the PIL image (bilinear, or bicubic for the CLIP models), `CenterCrop(size)`, `ToTensor`, `Normalize(mean, std)` |
| `histo.DINOv2@1` | backbone, family `vit` | a DINOv2 vision transformer of transformers (`Dinov2Model`), built from its configuration; the features are the class token of the last layer and the mean of its patch tokens, concatenated, `(B, 2 D)` |
| `histo.TimmViT@1` | backbone, family `vit` | a timm vision transformer built from an architecture name and model arguments; the features are the class token, or the class token and the mean of the patch tokens. Its layer arguments name one of a fixed set of layers, so a graph cannot import other code through them |
| `histo.ResNetClassifier@1` | backbone `resnet`, head `linear` | a torchvision ResNet whose global average pooling feeds a linear classifier, the `CNNModel` of TIAToolbox; `order` lists the outputs in the order of the classes of the graph |
| `histo.CLIPVision@1` | backbone, family `vit` | the image encoder of a CLIP model of transformers (`CLIPVisionModelWithProjection`); normalized embeddings |
| `histo.ZeroShot@1` | head, family `zero_shot` | the logits `logit_scale * embeddings @ text.T`, with one normalized text embedding per class stored as weights; the prompts are recorded |

`histo.TimmViT@1` is for the timm encoders of the Hub (H-optimus-0, Virchow, Prov-GigaPath); none of them is published yet, since their weights are gated.

## 3. Midnight-12k and its linear probes

`Midnight-12k` is the pathology encoder of Kaiko (Karasikov et al., arXiv:2504.05186; weights MIT, `kaiko-ai/midnight` at `adc6b156`), trained on about 12,000 whole slide images of TCGA.

1. The graph is `histo.Preprocess@1` (bilinear, 224, mean and std 0.5) and `histo.DINOv2@1`. `features` is the classification embedding of the README of the model: the class token and the mean of the patch tokens (3,072 values).
2. `scripts/histo_midnight.py` writes the model folder, a fidelity set of 8 synthetic patches and the card, then runs the original model (transformers `AutoModel` and the transforms of its README) on the same patches. The largest difference of the features was 3.8e-6.
3. `Midnight-12k-NCT-CRC` and `Midnight-12k-PCam` add a linear head to the frozen encoder, fitted by the recipe `probe/1` ([training](training.md), section 7) with `src/tysirai/packs/histo/recipes/midnight-crc-v1.yaml` and `src/tysirai/packs/histo/recipes/midnight-pcam-v1.yaml`: a scikit-learn logistic regression on standardized features, the standardization folded into the head.
   - NCT-CRC: trained on NCT-CRC-HE-100K (100,000 patches); C = 1.0, chosen by balanced accuracy on a 10% holdout of it.
   - PCam: trained on the train split (262,144 patches); C = 0.0001, chosen by accuracy on the official valid split.
4. Versions. The `v2` cards of the two probes name their training part (`histo/nct-crc-official@v1` or `histo/pcam-official@v1`, part `train`), so the evaluator refuses a test on those patches and boards do not flag an overlap. The graph and the weights are those of `v1` of the same probe (the encoder and the linear head), which stays published, unchanged.

## 4. TIAToolbox ResNets

Four patch classifiers of TIAToolbox (Pocock et al., Communications Medicine, 2022), with the weights of `TIACentre/TIAToolbox_pretrained_weights` at `eb2f3115`. TIAToolbox states that the weights follow the license of their training data: CC BY 4.0 for the Kather models, CC0 1.0 for the PCam models.

| Model | Weights | Input | Training data |
|---|---|---|---|
| `TIAToolbox-ResNet18-NCT-CRC` | `resnet18-kather100k.pth` | 224 x 224 at 0.5 mpp | NCT-CRC-HE-100K-NONORM |
| `TIAToolbox-ResNet50-NCT-CRC` | `resnet50-kather100k.pth` | 224 x 224 at 0.5 mpp | NCT-CRC-HE-100K-NONORM |
| `TIAToolbox-ResNet18-PCam` | `resnet18-pcam.pth` | 96 x 96 at 1.0 mpp | PatchCamelyon, train split |
| `TIAToolbox-ResNet50-PCam` | `resnet50-pcam.pth` | 96 x 96 at 1.0 mpp | PatchCamelyon, train split |

1. The graph is `histo.Preprocess@1` (the patch scaled to [0, 1], without normalization, as the predefined preprocessing of TIAToolbox) and `histo.ResNetClassifier@1`. The Kather models give their classes as BACK, NORM, DEB, TUM, ADI, MUC, MUS, STR, LYM; `order` puts them in the order of `histo/crc`.
2. `scripts/histo_tiatoolbox.py` checks the SHA-256 of each file, writes the model folders, the fidelity sets (8 synthetic patches) and the cards, then runs the pipeline of TIAToolbox written again with the same calls (`ToTensor`, the ResNet up to `layer4`, `AdaptiveAvgPool2d`, the linear classifier, softmax). The largest difference of the probabilities was 1.2e-7 for `TIAToolbox-ResNet18-NCT-CRC` and 0 for the three others.
3. Stain. The Kather models were trained on the release without color normalization (NCT-CRC-HE-100K-NONORM, as the loader of TIAToolbox downloads it), while CRC-VAL-HE-7K is Macenko normalized, so the stain of the test set differs from the training data. Their cards state it.
4. Versions. The two PCam models are at `v2`: the card names its training part (`histo/pcam-official@v1`, part `train`), where `v1` gave the free name `PatchCamelyon`. The graph and the weights are those of `v1`. The NCT-CRC models stay at `v1`: NCT-CRC-HE-100K-NONORM is not a variant of the tested card.

## 5. QuiltNet-B-32, zero-shot

`QuiltNet-B-32-ZeroShot-NCT-CRC` and `QuiltNet-B-32-ZeroShot-PCam` are QuiltNet-B-32 (a CLIP ViT-B/32 trained on Quilt-1M; `wisdomik/QuiltNet-B-32` at `8ce77289`, weights MIT) used zero-shot: they were not trained on the data of the protocols.

1. The graph is `histo.Preprocess@1` (bicubic, 224, the CLIP mean and std), `histo.CLIPVision@1` and `histo.ZeroShot@1`. The weights hold the image encoder, one text embedding per class and the logit scale: the text encoder is not needed to score.
2. The text embedding of a class is the mean of the normalized embeddings of its prompts, normalized again: the zero-shot classifier of CLIP_benchmark, which the authors used. The prompts are the four templates of the paper (Table 10), filled with the class names of `eval/en_classnames.json` of the authors (commit `0ca843fb`). The authors leave out the background class of NCT-CRC-HE, so its name, `background`, is ours.
3. `scripts/histo_quiltnet.py` checks the checkpoint before loading it (a single `pytorch_model.bin`, scanned by `scan_checkpoint`; no safetensors or index file), writes the model folders, the fidelity sets (8 synthetic patches) and the cards, then runs the original model (transformers `CLIPModel` and `CLIPProcessor`, with its text encoder) on the same patches, at 224 and at 96 px. The largest difference of the probabilities was 1.5e-6 for NCT-CRC and 1.4e-6 for PCam.
4. The model card of the authors states that the model is for research only and that any deployed use is out of scope.

## 6. Scores on the boards

The boards `histo-crc` and `histo-pcam` of the catalog ([leaderboards](leaderboards.md), section 5) rank these models, and the Space [tysirai/Histopathology-Leaderboard](https://huggingface.co/spaces/tysirai/Histopathology-Leaderboard) shows them. The table gives snapshot `2026.1`: the primary metric in percent, with its 95% bootstrap interval.

| Model | `histo/crc@v1`, balanced accuracy | `histo/pcam@v1`, accuracy |
|---|---|---|
| Midnight-12k probe | 95.20 (94.65 to 95.79) | 92.89 (92.63 to 93.17) |
| TIAToolbox ResNet-18 | 76.80 (76.04 to 77.60) | 85.66 (85.33 to 86.05) |
| TIAToolbox ResNet-50 | 75.73 (74.93 to 76.48) | 86.47 (86.12 to 86.84) |
| QuiltNet-B-32, zero-shot | 50.74 (49.73 to 51.70) | 64.61 (64.12 to 65.10) |

1. The Midnight README reports 0.967 on CRC and 0.931 on PCam, without stating the metric or the probe.
2. On CRC the TIAToolbox models are tested on stain-normalized patches they were not trained on (section 4, item 3).
