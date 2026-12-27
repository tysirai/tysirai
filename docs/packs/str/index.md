# STR nodes

The STR pack registers the node types of the DTR (DeepTextRecognition) STR models, so that a converted DTR configuration (see [DTR configurations](../../guides/dtr.md)) runs with TysirAI's own nodes. This page lists the types of the 12 DTR models: the CLOVA family (CRNN, VGG and ResNet with CTC, TPS-ResNet-BiLSTM with CTC or attention), ASTER, DAN, LMIM, MORAN and ResNet-TEncoder-SRN, the types of MGP-STR, PARSeq, CLIP4STR, MAERec and ABINet, which were never in DTR (Sections 1.4 to 1.8), and PBBN, a backbone that no published model uses yet (Section 1.9).

The nodes are registered by the `str` entry point of the `tysirai.nodes` group (`tysirai.packs.str.nodes`) and need the `vision` extra (torchvision, Pillow, timm):

```bash
pip install "tysirai[vision]"
```

Each node keeps the class name and the submodule names of its DTR module, so DTR weights `pipeline_modules.<node>.*` map one to one to `nodes.<node>.*`; for the 12 checkpoints `Bekhouche/<Model>-STR`, every key maps to a weight of the converted graph with the same shape. In eval mode, every node gives the same outputs as its DTR module, except where Section 2 says otherwise (checked against DTR at full size; the test fixtures are written by `scripts/str_reference.py`). All nodes port inference only.

**Example.** The [str folder of tysirai/examples](https://github.com/tysirai/examples/tree/main/str) runs five published models on rendered words, and one model in the browser. It installs a pinned release and opens in Colab.

## 1. Node types

Ports are listed in the order of DTR's positional routing. `B` is the batch.

### 1.1 CLOVA family

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.ImageProcessor@1` | `images (B, C_in, H_in, W_in)` | `pixels (B, C, H, W)` [image] | `image_size` (height, width), `channels_size` (1 or 3), `normalize` (mean, std), each a number or one number per channel, or none, `resize_method` (`bilinear`, `nearest`, `bicubic`, `lanczos`, `bilinear_cv2`; default `bilinear`), `channel_order` (`rgb` or `bgr`; default `rgb`) |
| `str.ImageProcessor@2` | as `@1` | `pixels (B, C, H, W)` [image], in the dtype of the model | as `@1`; after `model.to(torch.float16)` or `.to(torch.bfloat16)` the pixels are given in that dtype (`@1` always gives float32: use `torch.autocast` with it) |
| `str.CustomCNNv1@1` | `images (B, C, H, W)` | `features (B, D, h, w)` [features] | `nc`, `nh` (unused), `leakyRelu` (default false) |
| `str.VGGModel@1` | `images (B, C, H, W)` | `features (B, D, h, w)` [features] | `variant` (`DTRB` only), `input_channel` (1), `output_channel` (512) |
| `str.ResNetModel@1` | `images (B, C, H, W)` | `features (B, ...)` [features] | `variant` (`DTRB` or `ASTER`), `input_channel` (1), `output_channel` (512, `DTRB`), `n_group` (1, unused), `with_lstm` (false, `ASTER`) |
| `str.TPSModel@1` | `images (B, C, H, W)` | `images (B, C, H_r, W_r)` | `F` (20), `I_size` (unused), `I_r_size` (32, 100), `I_channel_num` (1) |
| `str.BiLSTMModel@1` | `features (B, T, D)` | `features (B, T, E)` [features] | `input_size`, `hidden_sizes`, `output_size`, `use_sequence_first` (false), `bidirectional`, `dropout`, `num_layers` (the last three unused) |
| `str.TextRecognitionAttentionModel@1` | `features (B, T, D)` | `logits (B, S, K)` [text.logits] | `input_size`, `hidden_size`, `num_classes`, `max_length` (25) |
| `str.CTCTokenizer@1` | `logits (B, T, K)` | `labels` text [text] | `characters`, `max_length` (not used to decode) |
| `str.AttentionTokenizer@1` | `logits (B, T, K)` | `labels` text [text] | `characters`, `max_length` (25) |
| `str.PermuteModule@1` | `x` | `out` | `dims` |
| `str.SqueezeModule@1` | `x` | `out` | `dim` |
| `str.AdaptiveAvgPoolModule@1` | `x` | `out` | `output_size` (`null` keeps a size) |

### 1.2 ASTER, DAN, MORAN, LMIM and SRN

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.ASTERTPSModel@1` | `images (B, C, H, W)` | `images (B, C, H_r, W_r)` | `F` (20), `I_size` (unused), `I_r_size` (32, 100), `I_channel_num` (1) |
| `str.ASTERSequenceModelingWrapper@1` | `features (B, T, D)` | `probabilities (B, S, K)` | `model`: DTR's nested `TextRecognitionAttentionModel` configuration, variant `ASTER` (`input_size`, `hidden_size`, `num_classes`, `attention_dim`, `max_length` 25) |
| `str.ASTERTokenizer@1` | `probabilities (B, T, K)` | `labels` text [text] | `characters` (with `EOS`), `max_length` (not used to decode) |
| `str.ResNet45Model@1` | `images (B, C, H, W)` | `features` [features], a list of maps or one map | `strides` (6 entries), `compress_layer` (true), `return_multiscale` (true), `in_channels` (1) |
| `str.CAMModel@1` | `features` (list of maps) | `attention (B, T, h, w)` | `scales`, `maxT`, `depth` (even; the last scale must stay even at each halving), `num_channels` |
| `str.DTDModel@1` | `features`, `attention (B, T, h, w)` | `predictions (sum of lengths, K)`, `lengths (B,)` | `nclass`, `nchannel` (even), `dropout` (0.3, no effect) |
| `str.DANTokenizer@1` | `predictions`, `lengths` | `labels` text [text], `probabilities (B,)` [text.confidence] | `characters` (DAN's 36 by default), `case_sensitive` (not used to decode) |
| `str.CustomMORNModel@1` | `images (B, C, H, W)` | `images (B, C, targetH, targetW)` | `nc`, `targetH`, `targetW` (both at least 16), `enhance` (0) |
| `str.CustomASRNModel@1` | `images (B, C, H, W)` | `logits (B, max_length, K)` | `imgH` (16 or 32), `nc`, `nclass`, `nh`, `BidirDecoder` (false), `max_length` (20, positive) |
| `str.AttentionTokenizerModel@1` | `logits (B, max_length, K)` | `labels` text [text] | `characters` (MORAN's 37 by default), `separator` (`:`), `max_length` (25, positive; must equal the decoder's steps) |
| `str.MAEEncoderModel@1` | `images (B, C, H, W)` | `features (B, 1 + h * w, D)` [features], `mask`, `ids_restore` (both `None`) | `img_size` (32, 128), `patch_size` (4), `in_chans` (3), `embed_dim` (768), `depth` (12), `num_heads` (12), `mlp_ratio` (4), `norm_layer_eps` (1e-6) |
| `str.TransformerEncoderv1@1` | `features (B, T, D)` | `features (B, T, D)` [features] | `n_layers` (2), `n_head` (8), `d_k` (64), `d_v` (64), `d_model` (512), `d_inner` (1024), `dropout` (no effect), `n_position` (26) |
| `str.SRNDecoder@1` | `features (B, T, 512)` | `visual_logits`, `semantic_logits`, `logits`, each `(B, N, K)` [text.logits] | `n_position`, `N_max_character`, `n_class` |
| `str.SRNTokenizer@1` | `logits (B, T, K)` | `labels` text [text] | `characters`, `max_length` (not used to decode), `pad_token` (36) |

The tag `text.confidence` (a confidence per text, in [0, 1]) is registered by the pack.

### 1.3 Notes

1. `ImageProcessor` processes every image of the batch, per image as DTR did for one image tensor: float32, divided by 255 if its maximum is above 1, converted to a Pillow image, to mode `L` or `RGB`, resized with the Pillow filter, back to a tensor, then `(x - mean) / std`. DTR given a 4D batch processed only its first image. DTR's `padding` was never applied and is not an argument. `keep_ratio` resizes to the input height keeping the aspect ratio, with the width capped at the input width, and pads on the right by repeating the last column, as DTR. Three options are written here, not ported: a per-channel `normalize` (CLIP4STR), `channel_order="bgr"` and `resize_method="bilinear_cv2"` (MAERec). `bilinear_cv2` resizes the 8-bit image as OpenCV's `INTER_LINEAR` (half-pixel centres, no antialiasing), computed with torch and rounded to 8 bits; on 64 IIIT5K images it differs from OpenCV 5.1 by at most one grey level.
2. With `use_sequence_first`, `BiLSTMModel` takes and returns `(T, B, D)`, as CRNN does after its permute. `bidirectional`, `dropout` and `num_layers` (in the LMIM configuration) were ignored by DTR and are ignored here.
3. The decoders decode greedily, as DTR did at evaluation: `TextRecognitionAttentionModel` from `[GO]` for `max_length + 1` steps (DTR always ran 26); `ASTERSequenceModelingWrapper` from `<BOS>` (class `num_classes`) for `max_length + 1` steps, with the softmax of each step as output; `DTDModel` from class 0 until every image has predicted class 0 or `maxT` steps; `CustomASRNModel` for `max_length` steps (DTR: always 20) with the left-to-right decoder only. Training with teacher forcing is not ported.
4. `ResNetModel` variant `ASTER` takes 3 channels (`input_channel` must be 3) and outputs the sequence of columns `(B, w, 512)`, after a 2-layer bidirectional LSTM if `with_lstm`. Because of this variant, the output port of `ResNetModel` is `(B, ...)`; for `DTRB` it is still `(B, output_channel, 1, w)`. DTR's `FPN` variant is not ported.
5. `ResNet45Model` with `return_multiscale` outputs a Python list of feature maps (after each stage that changed the spatial size, and the last), which `CAMModel` and `DTDModel` read; the executor passes it as it is. `DTDModel` outputs its scores packed image after image, as DTR did, so the first axis of `predictions` is not the batch; `DANTokenizer` unpacks them with `lengths`. `DTDModel` requires the attention maps on the grid of the feature map. `CustomASRNModel` outputs `(B, max_length, K)`; `AttentionTokenizerModel` rejects scores whose number of steps is not its `max_length` (and the graph check rejects two different `max_length` values bound together), so steps are never grouped across images. In the MORAN configuration both are 20.
6. Tokenizers: `CTCTokenizer` class 0 is the blank, class `i` is `characters[i - 1]`; repeats are merged and blanks removed. `AttentionTokenizer` class 0 is `[GO]`, class 1 is `[s]`; the first `max_length + 1` steps are read and cut at the first `[s]`. `ASTERTokenizer` class `i` is `characters[i]`, cut at `EOS`, `?` outside `characters`. `DANTokenizer` class `i + 1` is `characters[i]`, class 0 skipped, stopped at `EOS` or `PAD`; the confidence is the geometric mean of the best probabilities. `SRNTokenizer` appends `[GO]` and `[s]` when `characters` has no more than `pad_token` entries and stops at `pad_token` (class 36, `[GO]`, in the SRN configuration); like DTR, it then cuts the text at the text of the second-to-last class, which is `[GO]` again, so the cut never applies and a predicted class 37 is written as the literal `[s]` (classes `[0, 37, 1]` give `0[s]1`). `AttentionTokenizerModel` writes the steps of each image with MORAN's alphabet, cuts at `$` and strips spaces. Encoding labels for training is not ported yet.
7. `MAEEncoderModel` outputs the class token first, then the patches in row order. Its position embedding is fixed and saved with the weights. Random masking (pre-training) is not ported; `mask` and `ids_restore` are always `None`, as in DTR at evaluation.

### 1.4 MGP-STR

The MGP-STR nodes need `transformers` as well:

```bash
pip install "tysirai[vision,vlm]"
```

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.MGPSTRModel@1` | `images (B, C, 32, 128)` in [0, 1] | `char_logits`, `bpe_logits`, `wp_logits`, each `(B, max_token_length, labels)` | those of `MgpstrConfig` of `transformers` (defaults: MGP-STR-Base), and `block_norm_eps` (1e-6) |
| `str.MGPSTRCharDecoder@1` | `logits (B, T, K)` | `labels` text [text], `scores (B,)` [text.confidence] | `characters` (the 36 of the released models) |
| `str.MGPSTRSubwordDecoder@1` (external) | `logits (B, T, K)` | `labels`, `scores` | `model`, `revision` (full commit SHA), `end_id`, `remove_spaces` (false) |
| `str.MGPSTRFusion@1` | `labels` and `scores` of the three heads | `labels`, `scores` | none |

1. `MGPSTRModel` wraps `MgpstrForSceneTextRecognition` of `transformers`. `transformers` uses one LayerNorm epsilon for the whole model; the original uses 1e-6 in the transformer blocks and 1e-5 in the A3 modules, so `block_norm_eps` sets the epsilon of the blocks. With it, the logits of the original and of the node agree within 3e-4 on MGP-STR-Base.
2. The decoders follow the test of the original (`test_final.py`): the best class at each step after the first, cut at the end string; the confidence is the product of the step probabilities up to the end, and 0 when the end is missing or nothing is left. The character head ends at `[s]` (class 1). The BPE head is decoded with the slow GPT-2 tokenizer (`openai-community/gpt2`, `end_id` 2) and the WordPiece head with the slow BERT tokenizer (`google-bert/bert-base-uncased`, `end_id` 102, `remove_spaces`), each at a pinned commit and without running code of the repository.
3. `MGPSTRFusion` keeps the answer of the most confident head, the first of characters, BPE, WordPiece on ties; the answer is empty when no head has a confidence above 0.
4. The converted models come from the original release with `catalog/configs/str/<name>/weight_map.yaml`, and their fidelity sets from the original code (`scripts/str_models.py reference`, `scripts/str_original.py`), not from DTR.

### 1.5 PARSeq

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.PARSeqModel@1` | `images (B, 3, 32, 128)` in [-1, 1] | `logits (B, steps, num_classes)` | `img_size`, `patch_size` (4, 8), `num_classes` (95), `max_label_length` (25), `embed_dim` (384), `enc_num_heads`, `enc_mlp_ratio`, `enc_depth`, `dec_num_heads`, `dec_mlp_ratio`, `dec_depth` (1), `decode_ar` (true), `refine_iters` (1) |
| `str.PARSeqTokenizer@1` | `logits (B, T, K)` | `labels` text [text], `scores (B,)` [text.confidence] | `characters` (the 94 of the release) |

1. `PARSeqModel` is ported from baudm/parseq v1.0.0 (Apache-2.0): the encoder is timm's `VisionTransformer` without class token, and the decoder and the test-time forward pass are the original's. With `decode_ar` it decodes one step at a time, then refines `refine_iters` times with the cloze mask; as in the original, the content stream of the refinement uses that mask too. The original stops decoding when every image of the batch has an end, so the refinement reads as many steps as the longest answer of the batch. The earlier steps do not depend on the later ones, and the refinement masks the tokens from the first end on, so each image gets the same logits in any batch (`tests/unit/test_str_parseq.py`). The refinement cuts the content mask to the steps decoded; the original passes it at full length, which only the released depth of 1 (no content stream in the last layer) never reads.
2. `PARSeqTokenizer`: class 0 is the end, class `i` is `characters[i - 1]`; the text is cut at the first end, and the confidence is the product of the step probabilities up to the end, included.
3. The released model and its fidelity set come from the original release and code (`scripts/str_original.py`, runner `parseq`); the original needs timm 0.4.12.

### 1.6 CLIP4STR

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.CLIP4STRModel@1` (external) | `images (B, 3, 224, 224)` normalized with the CLIP statistics | `logits (B, steps, num_classes)` | `model`, `revision` (the CLIP tokenizer repository at a full commit SHA), the CLIP sizes (`image_size` 224, `patch_size` 16, `vision_width` 768, `vision_layers` 12, `vision_heads` 12, `embed_dim` 512, `text_width` 512, `text_layers` 12, `text_heads` 8, `vocab_size` 49408, `text_positions` 77), `context_length` (16), `characters` (the 94 of PARSeq), `caption_charset` (`0-9a-z`), `max_label_length` (25), `dec_num_heads`, `dec_mlp_ratio`, `dec_depth` (1), `refine_iters` (1) |

1. `CLIP4STRModel` is ported from VamosC/CLIP4STR 1.0.0 (`VL4STR`, Apache-2.0). The encoders are `CLIPModel` of transformers with the changes of CLIP4STR: the image features are every token after the final norm and the projection, and the text features are every token of a 16-token context. The two decoders are `PARSeqDecoding` (Section 1.5). The forward pass is the original's at test time: autoregressive decoding with the visual decoder, then with the cross-modal decoder (image features and the text features of the visual answer) for as many steps, then `refine_iters` refinements of both; the output is the logits of the cross-modal decoder, read with `str.PARSeqTokenizer@1`. The original stops the visual decoding when every image of the batch has an end, and runs the cross-modal decoder for as many steps; its first refinement can then read cross-modal tokens that an image decoded alone never has. The node hides, in that refinement, the cross-modal tokens after the steps of each image's own visual decoding, so each image gets the logits it gets alone, in any batch. The released models refine once, at decoder depth 1.
2. The captions are the visual answers cut at the end, in lower case and without the characters outside `caption_charset` (the charset adapter of the original), tokenized with the slow CLIP tokenizer of `model` and padded with zeros. The node is `external`: it loads that tokenizer (`pip install "tysirai[vision,vlm]"`).
3. The released checkpoints are PyTorch Lightning files; `scripts/str_original.py` reads their state dict with a restricted unpickler (`training_checkpoint`) that runs no pickled code. The released models and their fidelity sets come from the original release and code (runner `clip4str`).

### 1.7 MAERec

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.MAERecModel@1` | `images (B, 3, 32, 128)`, BGR, normalized with the ImageNet statistics | `logits (B, steps, num_classes)` | `img_size`, `patch_size` (4, 4), `embed_dim` (768), `depth` (12), `num_heads` (12), `mlp_ratio` (4), `characters` (the 91 of the release), `n_layers` (6), `n_head` (8), `d_inner` (3072), `d_k`, `d_v` (96), `max_seq_len` (48), `n_position` (200) |
| `str.MAERecTokenizer@1` | `logits (B, T, K)` | `labels` text [text], `scores (B,)` [text.confidence] | `characters` (the 91 of the release) |

1. `MAERecModel` is ported from Mountchicken/Union14M (MIT), whose `mmocr-dev-1.x` builds MAERec on MMOCR 1.x (Apache-2.0). The encoder is timm's `VisionTransformer` with its class token (as the original, which subclasses it). The decoder is `MAERecDecoder` with MMOCR's `TFDecoderLayer` (pre-norm, GELU), `MultiHeadAttention` (no bias) and the sinusoidal position table of the checkpoint. The original attends over the whole padded sequence at each of its 48 steps; the node attends over the tokens up to the step, which the causal mask makes equal, and stops when every image has an end, which changes no earlier step.
2. `MAERecTokenizer` is MMOCR's `AttentionPostprocessor` with the dictionary `english_digits_symbols_space.txt`: classes 0 to 90 are the characters, 91 the start and end, 92 the padding (skipped), 93 the unknown (written `<UKN>`). The score is the mean of the character probabilities, as MMOCR's inferencer reports it, and 0 for an empty text.
3. The checkpoint is an MMEngine training file, read with the restricted unpickler of `scripts/str_original.py` (`training_checkpoint`). The released model and its fidelity set come from the original release and code (runner `maerec`, which loads the original MMOCR files on stand-ins for the mmengine and MMOCR registries).

### 1.8 ABINet

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.ABINetModel@1` | `images (B, 3, 32, 128)` in [-1, 1] | `logits (B, max_length, num_classes)` | `num_classes` (95), `max_length` (26), `d_model` (512), `nhead` (8), `d_inner` (2048), `vision_layers` (3), `language_layers` (4), `iter_size` (3), `eos_id` (0) |

1. `ABINetModel` is written here (Section 3): the vision model (a ResNet of 45 layers, three Transformer encoder layers and position attention), the bidirectional cloze language model and the gated fusion, with `iter_size` refinements of the language model and the fusion at test time. The output is the logits of the last fusion, read with `str.PARSeqTokenizer@1` (class 0 is the end, then the 94 characters of PARSeq).
2. The language model reads the softmax of the last prediction up to its length (the first end, included; at least 2); each image is computed on its own, so its labels do not depend on the batch.
3. The released model is the ABINet of the PARSeq release (baudm/parseq v1.0.0, trained on the real data of PARSeq). Its fidelity set comes from the original code run as a black box (`scripts/str_original.py`, runner `abinet`, which gives the original decoder layers the attribute and arguments that recent PyTorch expects).

### 1.9 PBBN

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `str.PBBN@1` | `images (B, C, H, W)` | `features (B, D, h, w)` [features] | `input_channel` (1), `channels` (64), `pyramids` (3), `branches` (3), `strides` (`[2, 2]` per pyramid), `pool_stride` (1) |

1. `PBBN` is the 2D Pyramid Bottleneck Block Network of Bekhouche et al. ("Spatiotemporal CNN with Pyramid Bottleneck Blocks: Application to eye blinking detection", Neural Networks 152, 2022, doi:10.1016/j.neunet.2022.04.010), written from Section 3.3 and Fig. 4 of the paper, without its global pooling and classifier. A starting block (3x3 convolution, batch norm, ReLU, 3x3 max pooling) is followed by `pyramids` PB blocks. Branch b of a block has convolutions of size 2b-1, 2b-3, ..., 3, each with batch norm and ReLU, then a 1x1 convolution with the stride of the block and batch norm; the branches are added, then ReLU. Block i has `channels * 2**i` kernels. The paper names a network by its pyramids and branches: P3B3 has 3 blocks of 3 branches.
2. Two arguments adapt it to text crops. `strides` gives the stride (height, width) of each block: the paper halves both sides in every block, while for CTC the width must keep one frame per position. `pool_stride` is the stride of the max pooling of the starting block: 1 in the paper; 2 halves both sides before the first block, whose large kernels otherwise run at the size of the input (on one L4 and batches of 192 crops of 32 x 100, P3B3 trains 2.3 times faster with it).
3. Not in the paper: the convolutions have no bias, since batch norm follows each of them.
4. `src/tysirai/packs/str/graphs/pbbn-p4b2-ctc.json` and `pbbn-p4b2-bilstm.json` are P4B2 with `pool_stride` 2 and strides `[2, 1]`, which gives 512 channels, height 1 and 50 frames for 32 x 100 crops, with the processing and tokenizer of the VGG CTC models: a linear CTC head (2.1M parameters), or a BiLSTM and a CTC head (5.0M). Their recipes, `src/tysirai/packs/str/recipes/pbbn-ctc-mjst-v1.yaml` and `pbbn-bilstm-mjst-v1.yaml`, train them as `crnn-mjst-v1.yaml` trains CRNN.

The graph `pbbn-p4b2-bilstm.json` (written from the file by `scripts/graph_diagrams.py`):

<!-- graph: src/tysirai/packs/str/graphs/pbbn-p4b2-bilstm.json -->
```mermaid
flowchart LR
  i0(["images: image"])
  n0["processing<br/>str.ImageProcessor@1"]
  n1["feature_extraction<br/>str.PBBN@1"]
  n2["permute<br/>str.PermuteModule@1"]
  n3["avg_pool<br/>str.AdaptiveAvgPoolModule@1"]
  n4["squeeze<br/>str.SqueezeModule@1"]
  n5["sequence_modeling<br/>str.BiLSTMModel@1"]
  n6["prediction<br/>torch.nn.Linear"]
  n7["tokenizer<br/>str.CTCTokenizer@1"]
  i0 -- "images" --> n0
  n0 -- "pixels -> images" --> n1
  n1 -- "features -> x" --> n2
  n2 -- "out -> x" --> n3
  n3 -- "out -> x" --> n4
  n4 -- "out -> features" --> n5
  n5 -- "features -> x" --> n6
  n6 -- "out -> logits" --> n7
  o0(["text:labels"])
  n7 -- "labels" --> o0
```
<!-- /graph -->

## 2. Differences from DTR

1. **MORN.** DTR's `CustomMORNModel` called MORN in its training mode at evaluation: with probability 1/2 it returned the input resized to the target size, otherwise one rectification pass without refinement. Its output was random. `str.CustomMORNModel@1` runs MORAN's test mode with `enhance` refinement passes. The default, `enhance=0`, computes exactly the rectifying branch of DTR, the deterministic part of what DTR computed; `enhance=1` is MORAN's own default. The accuracy that DTR measured for MORAN-STR mixed the two branches, so the converted graph cannot reproduce it exactly.
2. **SRN decoder.** Given a batch of more than one image, DTR's `SRNDecoder` reasoned over the semantic features of the first image for every image of the batch, and returned the semantic scores of the first image only, `(N, K)`. `str.SRNDecoder@1` computes each image on its own; its outputs equal DTR's run on one image at a time, and `semantic_logits` is `(B, N, K)`. DTR's results for ResNet-TEncoder-SRN-STR depend on the batch size of its evaluation for this reason.
3. **DAN confidences.** `str.DANTokenizer@1` returns one tensor `(B,)`; DTR returned a list of 0-d tensors with the same values.
4. **ASRN scores.** `str.CustomASRNModel@1` keeps the batch axis, `(B, max_length, K)`; DTR returned the same values packed, `(B * 20, K)`, and its tokenizer grouped them by its own `max_length`, which mixed images when the two differed. The MORAN configuration sets both to 20, so the labels are the same.
5. **ASTER TPS padding.** The initial `padding_matrix` of `str.ASTERTPSModel@1` is zero, as in aster.pytorch and in the checkpoint `Bekhouche/ASTER-STR`; DTR initialised it to `[[0, 0], [1, 0], [0, 1]]`, which shifts the grid of a model built without a checkpoint. With the checkpoint loaded, both compute with zeros.

## 3. Rewritten modules

Three sources could not be ported under Apache-2.0 (two of DTR, one of baudm/parseq), so the nodes are written here instead:

1. **SRN** (`TransformerEncoderv1`, `SRNDecoder`). DTR took them from chenjun2hao/SRN.pytorch, which has no license (all rights reserved). They are written from the SRN paper (Yu et al., "Towards Accurate Scene Text Recognition with Semantic Reasoning Networks", CVPR 2020, arXiv:2003.12294) and the Transformer encoder layer (Vaswani et al., "Attention Is All You Need", NeurIPS 2017), with standard PyTorch layers. Neither SRN.pytorch nor DTR's copy of it was read. The parameter names and shapes come from the published checkpoint `Bekhouche/ResNet-TEncoder-SRN-STR`; the remaining details (post-norm layers, a final layer normalization of epsilon 1e-6, the fusion `g + s`, which has no gate weights in the checkpoint) were fixed by comparing outputs with DTR's modules run as a black box. The outputs match DTR at full size (largest difference 1e-6).
2. **LMIM encoder** (`MAEEncoderModel`). DTR's version follows the encoder of facebookresearch/mae (CC BY-NC 4.0, non-commercial) as used by zhangyifei01/LMIM (no license). The node is the standard ViT encoder (Dosovitskiy et al., ICLR 2021) built from timm's `PatchEmbed` and `Block`, with the position embedding computed by timm's `build_sincos2d_pos_embed` and reordered to the layout of the checkpoint. The outputs match DTR exactly; the computed position embedding differs from DTR's by 2e-6 (float32 instead of float64), and the checkpoint stores its own.
3. **ABINet** (`ABINetModel`). The ABINet code of baudm/parseq (`strhub/models/abinet`, all files but `system.py`) is under the license of FangShancheng/ABINet, which is for non-commercial purposes, so it is not ported. The node is written from the ABINet paper (Fang et al., "Read Like Humans: Autonomous, Bidirectional and Iterative Language Modeling for Scene Text Recognition", CVPR 2021, arXiv:2103.06495) with standard PyTorch layers (`nn.TransformerEncoderLayer`, `nn.MultiheadAttention`). The parameter names and shapes come from the released checkpoint `abinet-1d1e373e.pt` and the hyperparameters from `configs/model/abinet.yaml`; `system.py` (Apache-2.0) gives the end class and the output. The remaining details (the strides of the ResNet, the U-Net of the position attention, the masks of the language model, the length rule) were fixed by running the original as a black box and comparing the outputs of its modules. Of the original ABINet files, only one call line was seen, in an error traceback. The outputs match the original (largest logit difference 3e-6; the same labels on 64 of 64 IIIT5K images and on the fidelity set).

## 4. Sources and licenses

| Type | Source | License |
|---|---|---|
| `ImageProcessor`, `PermuteModule`, `SqueezeModule`, `AdaptiveAvgPoolModule`, `SRNTokenizer` | DTR | Apache-2.0 |
| `CustomCNNv1` | DTR, from meijieru/crnn.pytorch | Apache-2.0 (DTR), MIT (crnn.pytorch) |
| `PBBN` | Written here from the paper of Bekhouche et al. (Neural Networks 2022) | Apache-2.0 |
| `VGGModel`, `ResNetModel` (`DTRB`), `TPSModel`, `TextRecognitionAttentionModel`, `CTCTokenizer`, `AttentionTokenizer` | DTR, from clovaai/deep-text-recognition-benchmark | Apache-2.0 |
| `BiLSTMModel` | DTR, from clovaai/deep-text-recognition-benchmark and meijieru/crnn.pytorch (sequence-first layout) | Apache-2.0, MIT |
| `ASTERTPSModel`, `ResNetModel` (`ASTER`), `ASTERSequenceModelingWrapper`, `ASTERTokenizer` | DTR, from ayumiymk/aster.pytorch | Apache-2.0 (DTR), MIT (aster.pytorch) |
| `ResNet45Model`, `CAMModel`, `DTDModel`, `DANTokenizer` | DTR, from Wang-Tianwei/Decoupled-attention-network | Apache-2.0 (DTR), MIT (DAN) |
| `CustomMORNModel`, `CustomASRNModel`, `AttentionTokenizerModel` | DTR, from Canjie-Luo/MORAN_v2 | Apache-2.0 (DTR), MIT (MORAN_v2) |
| `MAEEncoderModel` | written here with timm (Section 3) | Apache-2.0 (timm, a dependency) |
| `TransformerEncoderv1`, `SRNDecoder` | written here from the SRN paper (Section 3) | Apache-2.0 |
| `ABINetModel` | written here from the ABINet paper (Section 3) | Apache-2.0 |

`ResNet45Model` comes from DAN, and the ResNet of `ABINetModel` is written here, not taken from FangShancheng/ABINet, whose license is for non-commercial use. The third-party notices are in the `NOTICE` file. `ResNetModel` uses the `BasicBlock` of torchvision.
