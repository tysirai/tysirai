# Histopathology models

Patch classifiers of the `histo` pack, for the protocols `histo/crc@v1` (CRC-VAL-HE-7K, the nine tissue classes of NCT-CRC-HE) and `histo/pcam@v1` (the test split of PatchCamelyon, metastatic tissue or not) ([protocols](../../reference/protocols.md), section 15). Each model gives one probability per class. They are research models, not medical devices.

## 1. Labels and benchmarks

1. The label reader `histo.nct_crc` gives each image of a copy of NCT-CRC-HE-100K or CRC-VAL-HE-7K (Kather et al., 2019) its tissue class, from the folder that holds it: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM (adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated stroma, colorectal adenocarcinoma epithelium). An image outside the nine class folders has no label.
2. PatchCamelyon (Veeling et al., 2018) is read from our Hub mirror `tysirai/PatchCamelyon`, whose label column gives 1 when the center 32 x 32 px region of the patch holds tumor tissue.
3. The benchmarks `histo/nct-crc-official@v1` (NCT-CRC-HE-100K for training, CRC-VAL-HE-7K for testing) and `histo/pcam-official@v1` (the train, valid and test files) name the official splits, so a model card can declare the part it was trained on ([benchmarks](../../reference/benchmarks.md), section 3).

## 2. Nodes

| Node | Role | Meaning |
|---|---|---|
| `histo.Preprocess@1` | preprocessing | images `(B, 3, H, W)` uint8 to the input of an encoder, as the torchvision transforms of the model cards: `Resize(size)` on the PIL image (bilinear, or bicubic for the CLIP models), `CenterCrop(size)`, `ToTensor`, `Normalize(mean, std)` |
| `histo.Preprocess@2` | preprocessing | `histo.Preprocess@1` with the resize and the crop apart: `Resize(resize)`, then `CenterCrop(crop)`, as Prov-GigaPath (256, then 224) |
| `histo.DINOv2@1` | backbone, family `vit` | a DINOv2 vision transformer of transformers (`Dinov2Model`), built from its configuration; the features are the class token of the last layer and the mean of its patch tokens, concatenated, `(B, 2 D)` |
| `histo.TimmViT@1` | backbone, family `vit` | a timm vision transformer built from an architecture name and model arguments; the features are the class token, or the class token and the mean of the patch tokens. Its layer arguments name one of a fixed set of layers, so a graph cannot import other code through them |
| `histo.ResNetClassifier@1` | backbone `resnet`, head `linear` | a torchvision ResNet whose global average pooling feeds a linear classifier, the `CNNModel` of TIAToolbox; `order` lists the outputs in the order of the classes of the graph |
| `histo.CLIPVision@1` | backbone, family `vit` | the image encoder of a CLIP model of transformers (`CLIPVisionModelWithProjection`); normalized embeddings |
| `histo.ZeroShot@1` | head, family `zero_shot` | the logits `logit_scale * embeddings @ text.T`, with one normalized text embedding per class stored as weights; the prompts are recorded |
| `histo.HubTimmViT@1` | backbone, family `vit` | `histo.TimmViT@1` (`arch`, `args`, `pool`) with the weights of one file of a Hub repository (`model`) at a commit (`revision`), checked against its SHA-256 and kept out of the graph |
| `histo.HubDINOv2@1` | backbone, family `vit` | a DINOv2 with register tokens of transformers (`Dinov2WithRegistersModel`), with the weights of one file of a Hub repository at a commit, checked against its SHA-256 and kept out of the graph; the features are the class token after the last layer norm (`pooler_output`) |

The two `Hub` nodes are `external` nodes: they load their weights themselves, on the first batch, so a model folder that uses them holds no copy of the weights (section 6). Their `dtype` is the dtype of `torch.autocast` around the forward pass (`float16` or `bfloat16`; `float32`, the default, for no autocast): matrix products in that dtype, norms and softmax in float32. The weights and the features stay float32.

## 3. Midnight-12k and its linear probes

`Midnight-12k` is the pathology encoder of Kaiko (Karasikov et al., arXiv:2504.05186; weights MIT, `kaiko-ai/midnight` at `adc6b156`), trained on about 12,000 whole slide images of TCGA.

1. The graph is `histo.Preprocess@1` (bilinear, 224, mean and std 0.5) and `histo.DINOv2@1`. `features` is the classification embedding of the README of the model: the class token and the mean of the patch tokens (3,072 values).
2. `scripts/histo_midnight.py` writes the model folder, a fidelity set of 8 synthetic patches and the card, then runs the original model (transformers `AutoModel` and the transforms of its README) on the same patches. The largest difference of the features was 3.8e-6.
3. `Midnight-12k-NCT-CRC` and `Midnight-12k-PCam` add a linear head to the frozen encoder, fitted by the recipe `probe/1` ([training](../../guides/training.md), section 7) with `src/tysirai/packs/histo/recipes/midnight-crc-v1.yaml` and `src/tysirai/packs/histo/recipes/midnight-pcam-v1.yaml`: a scikit-learn logistic regression on standardized features, the standardization folded into the head.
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

## 6. The gated encoders and their linear probes

Five pathology encoders under Apache-2.0 whose Hub repositories are gated: each user accepts the terms of the repository on the Hub, and some ask for an institutional email. TysirAI does not host a copy of their weights, since that would remove the gate. Their graphs use `histo.HubTimmViT@1` or `histo.HubDINOv2@1`, which load the weights of the original repository at a pinned commit with the token of the user (`HF_TOKEN`). The model folders hold the graph, the fidelity set and the card; the probes add the linear head.

| Model | Repository and commit | Network | Features |
|---|---|---|---|
| `H-optimus-0` | `bioptimus/H-optimus-0` at `c0891d98` | ViT-g/14, 4 register tokens | class token, 1,536 |
| `Virchow` | `paige-ai/Virchow` at `19eebc84` | ViT-H/14, SwiGLU | class token and mean of the patch tokens, 2,560 |
| `Prov-GigaPath` | `prov-gigapath/prov-gigapath` at `64f9e26c` (tile encoder) | ViT-g, 16 x 16 patches | class token, 1,536 |
| `Hibou-B` | `histai/hibou-b` at `7fdc8cce` | ViT-B/14, 4 register tokens, SwiGLU | class token after the last norm, 768 |
| `Hibou-L` | `histai/hibou-L` at `31a3b9fe` | ViT-L/14, 4 register tokens, SwiGLU | class token after the last norm, 1,024 |

1. Preprocessing, as the README of each model: H-optimus-0 normalizes 224 x 224 patches with its own mean and std and gives no resize, so other sizes are resized (bilinear) and center cropped to 224; Virchow resizes (bicubic) and crops to 224 with the ImageNet mean and std; Prov-GigaPath resizes (bicubic) to 256 and crops 224 (`histo.Preprocess@2`), ImageNet mean and std; Hibou resizes (bicubic) and crops to 224 with the mean and std of its `preprocessor_config.json`.
2. Hibou. The remote code of the two repositories needs transformers older than 5. The graph builds `Dinov2WithRegistersModel` of transformers instead, which loads the checkpoint of the repository with all its keys (transformers renames the keys of older releases).
3. `scripts/histo_gated.py` writes the model folders, the fidelity sets (8 synthetic patches of 224 x 224) and the cards, after it compares the features of the graph, without autocast, with the original (tolerance 1e-3). For the three timm models the original is the timm Hub model (`timm.create_model("hf-hub:...")`) with the transforms of the README. For Hibou it is a forward pass written in the script after the `modeling_dinov2.py` of the repository, on the raw weights, with the image processor of the repository; a unit test checks that forward pass against transformers. The script needs a token whose account has accepted the five gates.
4. Precision. The five graphs run the encoder under autocast in float16, as the README of H-optimus-0 recommends. On the GPU of the runs (AMD Radeon RX 7900 XTX) float32 was 11 to 17 times slower, and on 64 patches of CRC-VAL-HE-7K the features in float16 differ from those in float32 by at most 0.6% (relative to their norm; cosine similarity at least 0.99998). bfloat16 was as fast but 5 to 14 times less accurate. The fidelity sets are made in float16, with a tolerance of 0.05 on the features. Nine probes were fitted on that GPU and Prov-GigaPath-PCam on an NVIDIA A100; the `probe.json` of each fit records its environment.
   The five encoders and their probes are meant for a GPU. On a CPU, autocast in float16 (or bfloat16) was about ten times slower than float32 (timm ViT-B/16, batch 8, torch 2.15 on a desktop CPU), and the reduced-precision CPU kernels of torch crashed some Windows CI runners with an illegal instruction (#403). To run one of these graphs on a CPU, set the `dtype` of the node `enc` to `float32`: the features then differ from the fidelity set, which was made in float16, by the float16 difference above. The released nodes keep their behavior (stability, item 2.1), so this is not done automatically.
5. The probes `<encoder>-NCT-CRC` and `<encoder>-PCam` are fitted by the recipes `src/tysirai/packs/histo/recipes/<name>-crc-v1.yaml` and `<name>-pcam-v1.yaml`, with the grids of C and the selection of the Midnight probes (section 3).
6. The README of Prov-GigaPath states research use only: any deployed use, commercial or not, is out of scope. Virchow asks for attribution and no clinical use; H-optimus-0 states that it is not approved by any regulatory body.

## 7. Scores on the boards

The boards `histo-crc` and `histo-pcam` of the catalog ([leaderboards](../../reference/leaderboards.md), section 5) rank these models, and the Space [tysirai/Histopathology-Leaderboard](https://huggingface.co/spaces/tysirai/Histopathology-Leaderboard) shows them. The table gives snapshot `2026.2`, ordered by the CRC board: the primary metric in percent, with its 95% bootstrap interval. Snapshot `2026.1` had the four models without gated weights only.

| Model | `histo/crc@v1`, balanced accuracy | `histo/pcam@v1`, accuracy |
|---|---|---|
| Virchow probe | 95.94 (95.43 to 96.45) | 93.02 (92.75 to 93.29) |
| Prov-GigaPath probe | 95.75 (95.20 to 96.26) | 93.58 (93.30 to 93.82) |
| Midnight-12k probe | 95.20 (94.65 to 95.79) | 92.89 (92.63 to 93.17) |
| H-optimus-0 probe | 95.01 (94.47 to 95.57) | 94.19 (93.95 to 94.45) |
| Hibou-B probe | 93.69 (93.02 to 94.33) | 93.46 (93.22 to 93.71) |
| Hibou-L probe | 92.69 (92.02 to 93.36) | 94.56 (94.31 to 94.81) |
| TIAToolbox ResNet-18 | 76.80 (76.04 to 77.60) | 85.66 (85.33 to 86.05) |
| TIAToolbox ResNet-50 | 75.73 (74.93 to 76.48) | 86.47 (86.12 to 86.84) |
| QuiltNet-B-32, zero-shot | 50.74 (49.73 to 51.70) | 64.61 (64.12 to 65.10) |

1. The Midnight README reports 0.967 on CRC and 0.931 on PCam, without stating the metric or the probe.
2. On CRC the TIAToolbox models are tested on stain-normalized patches they were not trained on (section 4, item 3).
3. On CRC, the intervals of Virchow, Prov-GigaPath, H-optimus-0 and Midnight-12k overlap. On PCam, Hibou-L and H-optimus-0 score highest, and the point estimates of all five gated probes are above Midnight-12k (the interval of Virchow overlaps it).
4. The notes of each probe card give the chosen C and the test scores.
