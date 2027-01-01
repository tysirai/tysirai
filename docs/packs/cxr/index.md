# Chest X-ray models

Multi-label chest X-ray classifiers of the `cxr` pack (`pip install "tysirai[cxr]"`), for the protocol `cxr/nih14@v1` ([protocols](../../reference/protocols.md), section 12): one probability for each of the 14 findings of NIH ChestX-ray14. They are research models, not medical devices.

**Example.** The [cxr folder of tysirai/examples](https://github.com/tysirai/examples/tree/main/cxr) runs four published chest X-ray classifiers on one public radiograph and prints their probabilities for the 14 findings. It installs a pinned release and opens in Colab.

## 1. NIH ChestX-ray14 labels

The label reader `cxr.nih14` reads `Data_Entry_2017_v2020.csv` of a local copy and gives each image its 14 findings as a list of 0 and 1, in the order of the NIH README (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia). `No Finding` gives fourteen 0. An unknown finding, or `No Finding` with another finding, is refused.

`python -m tysirai.packs.cxr COPY` prints the official split of every image, from `train_val_list.txt` and `test_list.txt`, for `scripts/make_manifest.py --assign`.

## 2. Nodes

| Node | Role | Meaning |
|---|---|---|
| `cxr.XRVPreprocess@1` | preprocessing | the preprocessing of TorchXRayVision: scale to [-1024, 1024], mean of the channels, centred square crop, resize to `size` (default 224) with scikit-image, as the original |
| `cxr.DenseNet121@1` | backbone, family `densenet` | torchvision DenseNet-121 with a first convolution of `in_channels`; the network of TorchXRayVision has the same modules and names |
| `cxr.ResNet50@1` | backbone, family `resnet` | torchvision ResNet-50 with a first convolution of `in_channels`; the network that the `ResNet` of TorchXRayVision wraps |
| `cxr.TenCrop@1` | preprocessing | resize the shorter side to `size` (default 256) with PIL, then ten crops of `crop` pixels (default 224: the corners and the centre, and the same of the flipped image) in [0, 1], normalized by the ImageNet mean and standard deviation: `(B, 10, 3, crop, crop)` |
| `cxr.DenseNet121Crops@1` | backbone, family `densenet` | `cxr.DenseNet121@1` (same modules and weight names) run on each crop: `(B, M, K)` logits |
| `cxr.CropMean@1` | head, family `multilabel` | the sigmoid of the logits of the crops, averaged over the crops of each image |
| `cxr.CLIPPreprocess@1` | preprocessing | the preprocessing of open_clip: resize the shorter side to `size` (default 224) with PIL (bicubic), centre crop, [0, 1], normalization by the CLIP mean and standard deviation |
| `cxr.CLIPVision@1` | backbone, family `vit` | the image encoder of an open_clip model with a timm trunk (`model`) and a linear projection to `embed_dim`; normalized embeddings |
| `cxr.PromptPairs@1` | head, family `multilabel` | zero-shot scores: for each class, the softmax over a pair of prompts (positive, negative) whose text embeddings and logit scale are weights of the node; the logit is the scaled difference of the two similarities |
| `cxr.CheXzeroPreprocess@1` | preprocessing | the preprocessing of CheXzero: resize with PIL (Lanczos) so that the longer side is `fit` (default 320), paste at the centre of a black square, normalize by the CheXzero mean and standard deviation (0 to 255 scale), resize to `size` (default 224, bicubic, without anti-aliasing) |
| `cxr.CLIPPairsEnsemble@1` | backbone `vit`, head `multilabel` | an ensemble of `members` CLIP models (transformers `CLIPModel`) and the token ids of a prompt pair per class; each member gives the softmax over the pair of the `scale` times the two cosine similarities, and the members are averaged; the prompt embeddings come from the text encoders |
| `cxr.DINOv2@1` | backbone, family `vit` | a DINOv2 vision transformer of transformers (`Dinov2Model`) built from `config`, the weights in the model folder; `features` is the class token after the last layer norm (`pooler_output`) |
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
4. Training data. The three weights were trained by TorchXRayVision on random patient-wise splits of the images, not on the official NIH split, so images of the official test split are likely in their training data. Their cards state it, and the chest X-ray board flags their rows (`test_overlap`, [leaderboards](../../reference/leaderboards.md), section 3).
5. License. TorchXRayVision states CC BY 4.0 for the weights of `xrv.models` in its LICENSE (since 2026-12-09, after mlmed/torchxrayvision#206), so `v3` publishes the weights with the card, which credits the authors and states the changes (converted to safetensors, renamed under the network node; values unchanged). `v1` and `v2` are rebuild repositories, without weights ([Rebuild repositories](../../guides/rebuild.md)): `tysirai models rebuild tysirai/<name>@v2 --original <release file>` makes the weights from the release file of TorchXRayVision, checked by its SHA-256. The DenseNet files pickle the whole network: their source has `module: true`, and their state dict is read without running the classes of TorchXRayVision ([Converting checkpoints](../../guides/converting-checkpoints.md), section 1.1). Before publishing, `scripts/cxr_models.py` checks that the staged weights equal the release file, tensor by tensor, and the file by its SHA-256.

6. Versions. BiomedCLIP (section 5) is at `v2`, the three models at `v3` (item 5). Their `v1` cards set a tolerance only for `multilabel:probs`, so `multilabel:logits` had to match exactly, and it differs by about 1e-5 between platforms. `v2` adds a tolerance of 1e-4 for the logits; the graph and the weights are the same. `v1` stays published, unchanged. `v3` of the three models has the same graph, weights and tolerances as `v2`.
7. Scores on the board. On `cxr/nih14@v1` `XRV-DenseNet121-All-CXR` scores a mean AUROC of 0.717, against 0.774 for the mean of its row in the TorchXRayVision benchmarks (`BENCHMARKS.md`); `densenet121-res224-nih` has no row there. The gap comes from the test images, not from the port ([#790](https://github.com/tysirai/tysirai/issues/790)):
    1. The benchmark script (`scripts/model_calibrate.py`) scores a random 20% of all the patients (seed 0, 22,256 images), and 17,034 of these images belong to the official train_val part. On these 22,256 images the original weights with `torchxrayvision` 1.5.7 give 0.772 for the DenseNet and 0.812 for the ResNet-50 (0.811 in `BENCHMARKS.md`).
    2. On the 5,222 of them that are official test images, the DenseNet scores 0.713 and the ResNet-50 0.784; on the other 17,034, 0.779 and 0.811. The probabilities on the board give the same AUROC on the 5,222 images within 0.002.
    3. The agreement of the ResNet-50 on the board (0.817, against 0.811) is not a confirmation. On the official test images it scores 0.784 for the patients that the training script of TorchXRayVision holds out (same split, seed 0) and 0.826 for the other patients. This difference of 0.042 is larger than in each of 200 random splits of the patients (at most 0.025), so the model was very likely trained on most of the official test patients (item 4). The two DenseNets show no such difference. The split of the "all" DenseNet is lost, according to its author ([mlmed/torchxrayvision#139](https://github.com/mlmed/torchxrayvision/issues/139)), so how much of its higher score on the train_val images comes from training on them is not known.

## 4. CheXNet (reimplementation of arnoweng/CheXNet)

`CheXNet-DenseNet121-CXR` is the CheXNet reimplementation of Weng, Zhuang, Tian and Liu ([arnoweng/CheXNet](https://github.com/arnoweng/CheXNet), `model.pth.tar` at commit `63c159f9`) of CheXNet (Rajpurkar et al., arXiv:1711.05225): a DenseNet-121 with 14 outputs and a sigmoid, trained on NIH ChestX-ray14.

1. The graph is `cxr.TenCrop@1` (256, then ten crops of 224), `cxr.DenseNet121Crops@1` (three channels, 14 outputs) and `cxr.CropMean@1`: the ten-crop test of its `model.py`. Its outputs are already in the order of the protocol.
2. The checkpoint is a plain state dict in the format before torch 1.6, read with the restricted unpickler of torch (see [Converting checkpoints](../../guides/converting-checkpoints.md)). `scripts/cxr_chexnet.py stage` renames its keys (the `DataParallel` prefix, the layer names of torchvision before 0.4, the linear layer of its classifier) and writes the model folder, the fidelity set (the 8 synthetic images of section 3) and the card.
3. The port was checked against the pipeline of `model.py`: `scripts/cxr_chexnet.py check` runs the same torchvision transforms (`Resize(256)`, `TenCrop(224)`, `ToTensor`, `Normalize`) on PIL images and the DenseNet-121 with its `Sequential(Linear, Sigmoid)` classifier. The largest difference of `multilabel:probs` was 9e-8, within the tolerance of the card (1e-5).
4. Training data. The model was trained on a random 70/10/20 split of the images (`ChestX-ray14/labels` of the repository), not on the official split, so images of the official test split are likely in its training data. Its card states it, and the board flags its row.
5. The repository has no license, for the code or the weights (asked in arnoweng/CheXNet#50). Our code is written on torchvision, without code of the repository. The model is published as a rebuild repository, without weights: `tysirai models rebuild tysirai/CheXNet-DenseNet121-CXR@v1 --original model.pth.tar` makes them from the file of the repository, and `scripts/cxr_chexnet.py stage` checks that the rebuild gives the staged weights.

## 5. BiomedCLIP, zero-shot

`BiomedCLIP-ZeroShot-CXR` scores the 14 findings zero-shot with BiomedCLIP (Zhang et al., arXiv:2303.00915; [microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) at commit `9f341de2`, MIT), trained on PMC-15M, figure and caption pairs of PubMed Central articles.

1. The graph is `cxr.CLIPPreprocess@1` (224), `cxr.CLIPVision@1` (the ViT-B/16 of timm and the projection to 512) and `cxr.PromptPairs@1`. The text encoder is not part of the model: the embeddings of the prompts are computed once by the original model and stored with the weights.
2. Prompts. Each finding is scored by a pair, `"this is a photo of <finding>"` and `"this is a photo of no <finding>"` (the template of the BiomedCLIP README, the finding in lower case), and the softmax over the pair, as CheXzero (Tiu et al., 2022) scores findings. The pairs are ours: other prompts give other results.
3. `scripts/cxr_biomedclip_original.py export` runs in an environment with `open_clip_torch` 2.23.0 and `transformers` 4.35.2 (the versions of the README) and writes the image encoder and the prompt embeddings; `scripts/cxr_biomedclip.py` writes the model folder, the fidelity set and the card.
4. The port was checked against the original model: `scripts/cxr_biomedclip_original.py check` runs the preprocessing of open_clip, `encode_image` and `encode_text` on the fidelity images. The largest difference of `multilabel:probs` was 0, within the tolerance of the card (1e-5).
5. The weights are under MIT, so they can be hosted on the `tysirai` Hub with credit to their authors.

## 6. CheXzero, zero-shot

`CheXzero-Ensemble-CXR` scores the 14 findings zero-shot with CheXzero (Tiu et al., Nature Biomedical Engineering, 2022; [rajpurkarlab/CheXzero](https://github.com/rajpurkarlab/CheXzero) at commit `5c341db0`, code under MIT), an ensemble of 10 CLIP ViT-B/32 models trained on MIMIC-CXR, chest X-rays and their reports.

1. The graph is `cxr.CheXzeroPreprocess@1` and `cxr.CLIPPairsEnsemble@1` with the 10 models of the release. Unlike BiomedCLIP, the text encoders are part of the model: the prompt embeddings are computed from the weights, which are not published here.
2. Prompts. Each finding is scored by the pair of the CheXzero notebook, `"<finding>"` and `"no <finding>"`, and the softmax over the pair of the two cosine similarities (no logit scale), and the 10 models are averaged, as the notebook does. The findings are those of NIH ChestX-ray14, not the labels CheXzero was evaluated on.
3. A `rebuild` model. The license of the weights is not stated and they are trained on MIMIC-CXR, under a data use agreement, so the repository holds the graph, the weight map and the card, and the weights are made from the 10 files of the authors' Google Drive folder (linked from their README):

    ```bash
    tysirai models rebuild tysirai/CheXzero-Ensemble-CXR@v1 --original best_128_0.0002_original_15000_0.859.pt ...
    ```

    The files are given in the order of the card (sorted names); each one is checked against its SHA-256 and read with the safe loader.

4. `scripts/cxr_chexzero_original.py tokens` writes the token ids of the prompts with the tokenizer of the repository; `scripts/cxr_chexzero.py` builds the model from the 10 files, writes the folder, the fidelity set and the card, and checks that `rebuild` gives the same weights.
5. The port was checked against the original code: `scripts/cxr_chexzero_original.py check` prepares the fidelity images as `data_process.preprocess` and `zero_shot.make` do, runs `zero_shot.run_softmax_eval` with each of the 10 models and averages them. The largest difference of `multilabel:probs` was 1.2e-7, within the tolerance of the card (1e-5).

## 7. VLMs, zero-shot yes/no

General vision-language models score the 14 findings zero-shot with `vlm.YesNoScore@1` (`catalog/configs/cxr/vlms.yaml`, built with `scripts/cxr_vlms.py`): each image, resized to 448 x 448, is asked one question per finding with the prompt `cxr_yesno_v1`, and the score of a finding is the probability of "yes" against "no" at the first answer token ([VLMs](../../guides/vlm.md), item 6). The weights stay in their own repositories at a pinned commit.

1. Results on the official test split (`cxr/nih14@v1`, 25,596 images), mean AUROC over the 14 findings with its 95% bootstrap interval, one run per model on an AMD Instinct MI300X (`bfloat16`, 112 conversations at once), except LLaVA-NeXT-Mistral-7B, run on one NVIDIA A100 40 GB with 8 conversations at once; no image failed.

| Model | Mean AUROC | 95% interval | Hours |
|---|---|---|---|
| Qwen3-VL-2B | 0.623 | [0.617, 0.629] | 1.0 |
| Qwen3-VL-8B | 0.631 | [0.626, 0.637] | 1.8 |
| Qwen2.5-VL-7B | 0.562 | [0.555, 0.568] | 2.9 |
| LLaVA-NeXT-Mistral-7B | 0.540 | [0.533, 0.546] | 30.2 |
| InternVL3-8B | 0.642 | [0.637, 0.647] | 1.4 |
| Qwen3-VL-30B-A3B | **0.675** | [0.670, 0.680] | 1.7 |
| Qwen3-VL-32B | 0.647 | [0.641, 0.652] | 4.1 |
| Qwen2.5-VL-32B | 0.574 | [0.567, 0.580] | 6.4 |
| InternVL3-38B | 0.633 | [0.627, 0.639] | 7.0 |
| Qwen2.5-VL-72B | 0.592 | [0.586, 0.599] | 10.2 |

2. We can observe that every VLM is far below the trained classifiers of sections 3 and 4 and below CheXzero (section 6): a general VLM asked yes or no ranks the findings only a little better than chance. Size helps little: the best model is the 30B mixture of experts with 3B active parameters, and the Qwen2.5-VL models stay below the Qwen3-VL ones at every size. LLaVA-NeXT-Mistral-7B is the lowest, close to chance, and is below 0.5 on four findings (consolidation, edema, hernia, atelectasis).
3. The hours are the wall time of the evaluation. The Qwen2.5-VL-32B run was paused for about 30 minutes, which is counted. The LLaVA-NeXT hours are on a different GPU and with smaller batches, so they do not compare with the others.
4. These runs did not record how much probability "yes" and "no" hold together at the first answer token (`answer_mass`, [VLMs](../../guides/vlm.md), item 9). A low value would mean that a model usually starts with another word, so that its AUROC says little about what it answers. This is not known for the ten rows above.

## 8. RAD-DINO with a linear probe

RAD-DINO (Perez-Garcia et al., Nature Machine Intelligence, 2025), `microsoft/rad-dino` at `110cbc18`, is a ViT-B/14 chest X-ray encoder trained without labels (DINOv2). Its weights are under MIT and the model is shared for research purposes only (its README).

1. `tysirai/RAD-DINO` is the encoder: `cxr.CLIPPreprocess@1` at 518 with the mean 0.5307 and the std 0.2583 of the image processor of the repository (PIL bicubic resize of the shorter side, centre crop), then `cxr.DINOv2@1`. The features are the class token (768 values), the embedding that the README recommends for a classifier. `scripts/cxr_raddino.py encoder` writes the model folder after it compares the features with the original model (transformers `AutoModel` and `AutoImageProcessor` with its PIL backend) on 8 synthetic images; they are equal. The torchvision image processor that transformers 5 loads by default resizes differently (about 2 grey levels), so the script asks for the PIL one, as the transformers of the README.
2. `tysirai/RAD-DINO-NIH-CXR` adds one logistic regression per finding, fitted by `src/tysirai/packs/cxr/recipes/rad-dino-nih14-v1.yaml` (recipe `probe/1` with `labels: multilabel`, [training](../../guides/training.md), section 7) on the official train_val split. `C` is chosen by the mean AUROC on a holdout of 10% of the train_val images, drawn as whole patients (`holdout_group`), as the benchmark `cxr/nih14-official@v1` asks; the official split has no validation part.
3. The pretraining set of RAD-DINO holds all 112,120 images of NIH ChestX-ray14 (its README and the `training_images.csv` of the repository), the 25,596 official test images included, without their labels. The score on the test split is therefore not that of an encoder that never saw the test images; the cards state it. The v1 cards named these images in a note only, under the training data entry "the pretraining set of microsoft/rad-dino", so the board could not see them. The v2 cards (`tysirai/RAD-DINO@v2`, `tysirai/RAD-DINO-NIH-CXR@v2`: the files of v1, unchanged) list the five pretraining datasets, NIH ChestX-ray14 as `tysirai/NIH-ChestXray14`, so the chest X-ray board, which lists `RAD-DINO-NIH-CXR@v2` from snapshot `2026.2`, marks the overlap in its row (#402).
4. Result on the official test split (`cxr/nih14@v1`, 25,596 images): mean AUROC 0.809 (95% bootstrap interval 0.805 to 0.813), on an NVIDIA A100. The grid of `C` is 0.00001 to 10; the first fit, on 0.001 to 10, chose 0.001, the edge of the grid, and scored 0.810 (0.806 to 0.813). The wider grid chose `C` = 0.0003 (mean AUROC on the held-out patients 0.843, against 0.842 at 0.001). On the chest X-ray board it has 80.91 (interval 80.20 to 81.53, resampling patients; the board run on an NVIDIA L4 gives the same mean AUROC) and is not ranked from snapshot `2026.4`, because of item 3: below CheXNet (0.850) and the TorchXRayVision ResNet-50 (0.817), above the two TorchXRayVision DenseNet-121 models (0.717 and 0.672), and above every zero-shot model of sections 5 to 7 (at most 0.696, CheXzero).

## 9. Linear probes fitted on the official split

Three encoders whose cards name no NIH ChestX-ray14 image in the pretraining data, each with one logistic regression per finding on its frozen features, as section 8. The recipes are `biomedclip-nih14-v1.yaml`, `dinov2-vitl-nih14-v1.yaml` and `vitl-in21k-nih14-v1.yaml` in `src/tysirai/packs/cxr/recipes/`.

| Model | Pretraining | `C` | Mean AUROC, held-out patients | Mean AUROC, official test split | 95% interval |
|---|---|---|---|---|---|
| `tysirai/BiomedCLIP-NIH-CXR` | figures and captions of medical papers (PMC-15M) | 10 | 0.770 | 0.752 | [0.748, 0.757] |
| `tysirai/DINOv2-ViT-L-NIH-CXR` | natural images, without labels (LVD-142M) | 0.001 | 0.778 | 0.751 | [0.747, 0.756] |
| `tysirai/ViT-L-IN21k-NIH-CXR` | natural images with labels (ImageNet-21k, then ImageNet-1k) | 0.001 | 0.772 | 0.746 | [0.742, 0.751] |

1. The heads are fitted on the 86,524 images of the official train_val split. `C` is chosen by the mean AUROC on 8,652 of them, drawn as whole patients, and never on the test split. The scores are those of `cxr/nih14@v1` (25,596 images, no failure); the bootstrap interval resamples images, so it is narrower than that of the board ([results](results.md)), which resamples patients.
2. The three probes are close to each other, and we can observe that the medical encoder is not clearly better than the two encoders of natural images. By finding they differ more: BiomedCLIP is higher on cardiomegaly (0.843, against 0.779 and 0.786 for DINOv2 and ViT-L) and mass (0.748, against 0.699 and 0.695), and lower on hernia (0.792, against 0.895 and 0.885).
3. The same BiomedCLIP encoder scores 0.605 zero-shot (section 5).
4. For BiomedCLIP, a first grid that ended at 10 chose 10, its edge. The grid of the recipe goes to 1,000 and chooses 10 again.
5. `scripts/cxr_probes.py` checks the fit and its run and writes the model folders. They hold the linear head only: the weights of the encoders come from their own repositories on the Hub, at a pinned commit.

The ranking of these models on the board `cxr` is in [Chest X-ray results](results.md).
