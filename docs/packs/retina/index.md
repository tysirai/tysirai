# Retina models

Encoders of color fundus photographs of the `retina` pack (#397). Each encoder gives one embedding per photograph. A linear probe (recipe `probe/1`) adds a classifier; the probes, the datasets and the boards come with the next steps of #397. They are research models, not medical devices.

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
