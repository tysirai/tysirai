# STR nodes

The STR pack registers the node types of the DTR (DeepTextRecognition) STR models, so that a converted DTR configuration (see [DTR configurations](dtr.md)) runs with TysirAI's own nodes. This page lists the types of the CLOVA family: CRNN, VGG and ResNet with CTC, and TPS-ResNet-BiLSTM with CTC or attention.

The nodes are registered by the `str` entry point of the `tysirai.nodes` group (`tysirai.packs.str.nodes`) and need the `vision` extra:

```bash
pip install "tysirai[vision]"
```

Each node keeps the class name and the submodule names of its DTR module, so DTR weights `pipeline_modules.<node>.*` map one to one to `nodes.<node>.*`. In eval mode, every node gives the same outputs as its DTR module (checked against DTR at full size; the test fixtures are written by `scripts/str_reference.py`).

## 1. Node types

Ports are listed in the order of DTR's positional routing. `B` is the batch.

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.ImageProcessor@1` | `images (B, C_in, H_in, W_in)` | `pixels (B, C, H, W)` [image] | `image_size` (height, width), `channels_size` (1 or 3), `normalize` (mean, std) or none, `resize_method` (`bilinear`, `nearest`, `bicubic`, `lanczos`; default `bilinear`) |
| `str.CustomCNNv1@1` | `images (B, C, H, W)` | `features (B, D, h, w)` [features] | `nc`, `nh` (unused), `leakyRelu` (default false) |
| `str.VGGModel@1` | `images (B, C, H, W)` | `features (B, D, h, w)` [features] | `variant` (`DTRB` only), `input_channel` (1), `output_channel` (512) |
| `str.ResNetModel@1` | `images (B, C, H, W)` | `features (B, D, h, w)` [features] | `variant` (`DTRB` only), `input_channel` (1), `output_channel` (512) |
| `str.TPSModel@1` | `images (B, C, H, W)` | `images (B, C, H_r, W_r)` | `F` (20), `I_size` (unused), `I_r_size` (32, 100), `I_channel_num` (1) |
| `str.BiLSTMModel@1` | `features (B, T, D)` | `features (B, T, E)` [features] | `input_size`, `hidden_sizes`, `output_size`, `use_sequence_first` (false) |
| `str.TextRecognitionAttentionModel@1` | `features (B, T, D)` | `logits (B, S, K)` [text.logits] | `input_size`, `hidden_size`, `num_classes`, `max_length` (25) |
| `str.CTCTokenizer@1` | `logits (B, T, K)` | `labels` text [text] | `characters`, `max_length` (not used to decode) |
| `str.AttentionTokenizer@1` | `logits (B, T, K)` | `labels` text [text] | `characters`, `max_length` (25) |
| `str.PermuteModule@1` | `x` | `out` | `dims` |
| `str.SqueezeModule@1` | `x` | `out` | `dim` |
| `str.AdaptiveAvgPoolModule@1` | `x` | `out` | `output_size` (`null` keeps a size) |

Notes:

1. `ImageProcessor` processes every image of the batch, per image as DTR did for one image tensor: float32, divided by 255 if its maximum is above 1, converted to a Pillow image, to mode `L` or `RGB`, resized with the Pillow filter, back to a tensor, then `(x - mean) / std`. DTR given a 4D batch processed only its first image. DTR's `padding` was never applied and is not an argument. `keep_ratio`, `channel_order`, per-channel `normalize` and `bilinear_cv2` are not ported.
2. With `use_sequence_first`, `BiLSTMModel` takes and returns `(T, B, D)`, as CRNN does after its permute.
3. `TextRecognitionAttentionModel` ports inference only: greedy decoding from `[GO]` for `max_length + 1` steps (DTR always ran 26). Training with teacher forcing is not ported.
4. `CTCTokenizer`: class 0 is the blank, class `i` is `characters[i - 1]`; repeats are merged and blanks removed. `AttentionTokenizer`: class 0 is `[GO]`, class 1 is `[s]`; the first `max_length + 1` steps are read and cut at the first `[s]`. Encoding labels for training is not ported yet.
5. DTR's `ASTER` and `FPN` variants, and the modules of the other DTR models, come with issue #44.

## 2. Sources and licenses

| Type | Source | License |
|---|---|---|
| `ImageProcessor`, `PermuteModule`, `SqueezeModule`, `AdaptiveAvgPoolModule` | DTR | Apache-2.0 |
| `CustomCNNv1` | DTR, from meijieru/crnn.pytorch | Apache-2.0 (DTR), MIT (crnn.pytorch) |
| `VGGModel`, `ResNetModel`, `TPSModel`, `TextRecognitionAttentionModel`, `CTCTokenizer`, `AttentionTokenizer` | DTR, from clovaai/deep-text-recognition-benchmark | Apache-2.0 |
| `BiLSTMModel` | DTR, from clovaai/deep-text-recognition-benchmark and meijieru/crnn.pytorch (sequence-first layout) | Apache-2.0, MIT |

The third-party notices are in the `NOTICE` file. `ResNetModel` uses the `BasicBlock` of torchvision.
