# Video nodes

The video nodes make clips of a dataset ready for a video backbone (Sections 1 and 2) and
classify them (Sections 3 to 7); the blink pack adds two temporal nodes and its graphs
(Section 8). They take clips as uint8 RGB frames `(T, 3, H, W)`, for example from
`tysirai.data.video.decode_video` ([data](data.md)). The nodes need the `video` extra:
`pip install 'tysirai[video]'` (PyAV, transformers, torch, torchvision, pillow).

## 1. `video.SampleOrPad@1`

Gives every clip `num_frames` frames. A longer clip keeps the frames at
`numpy.linspace(0, T - 1, num_frames, dtype=int)`; a shorter clip repeats its last frame.

| Port | Type | Content |
|---|---|---|
| in `video` | `B, T, 3, H, W` uint8, or a list of `T, 3, H, W` | clips; the clips of a list may differ in length, and in frame size with `size` |
| out `video` | `B, N, 3, H, W` uint8 | `N = num_frames` |

| Argument | Default | Meaning |
|---|---|---|
| `num_frames` | 16 | frames per clip |
| `size` | none | `[height, width]`: every frame resized to it (bilinear, antialiased), so clips of several frame sizes make one batch; without it, a batch of several frame sizes is refused |

An empty clip is refused with an error that names it. An empty batch is a `(0, T, 3, H, W)`
tensor; an empty list is refused, since it has no frame size.

When this node (or several, with the same `num_frames`) is all that reads the clips of a graph,
evaluation and training turn only the frames it keeps into pixels, so the memory of a clip
follows `num_frames` and not its length. The output is the same. Every frame is still kept when
another node reads the clip too, and in training with `augment.transforms`, since some
transforms draw a value for each frame. A node of your own asks for the same with
`keeps_frames = {"video": "num_frames"}`, if it keeps the frames named above.

## 2. `video.VideoMAEProcessor@1`

`transformers.VideoMAEImageProcessorPil` on every frame: the shortest edge resized to `size`
(bilinear), a center crop of `crop` x `crop`, values rescaled to [0, 1] and normalized.

| Port | Type | Content |
|---|---|---|
| in `video` | `B, T, 3, H, W` uint8 | clips of one length |
| out `pixels` | `B, T, 3, S, S` float32 | `S = crop` |

| Argument | Default | Meaning |
|---|---|---|
| `size` | 224 | shortest edge after the resize |
| `crop` | 224 | side of the center crop |
| `mean`, `std` | ImageNet (0.485, 0.456, 0.406), (0.229, 0.224, 0.225) | normalization |

The defaults are those of the VideoMAE Kinetics checkpoints. Small clips are upsampled: the
32 x 32 eye crops of the blink datasets become 224 x 224. The node uses the PIL backend of
transformers, as the published checkpoints did, so the values match theirs for every resize
factor. It runs on the CPU; the result is moved to the device of the input.

## 3. `video.VideoMAE@1`

`transformers.VideoMAEModel`, built from its configuration; the weights come from a
checkpoint. Role `backbone`, family `videomae`.

| Port | Type | Content |
|---|---|---|
| in `pixels` | `B, T, 3, H, W` float32 | the processor output |
| out `tokens` | `B, N, D` | the tokens of the last layer, `N = T / tubelet_size * S`, `S` patches per frame (196 at 224 x 224) |

| Argument | Default | Meaning |
|---|---|---|
| `num_frames` | 16 | clip length; the fixed sin-cos position table is made for it |
| `config` | VideoMAE-Base | fields of the `config.json` of the checkpoint |

With `use_mean_pooling` (the Kinetics checkpoints) the model has no final LayerNorm, so the
tokens are not normalized.

## 4. `video.TemporalTokens@1`

One token per tubelet: the tokens as `(B, T', S, D)`, averaged over the `S` patches, with
`T' = num_frames / tubelet_size`. A token count that `T'` does not divide is refused. Role
`pooling`, family `mean`. Arguments `num_frames` (16) and `tubelet_size` (2). `glue.Mean@1`
then averages the steps `(B, T', D)` into `(B, D)`.

## 5. `video.VideoMAEClassifierHead@1`

The head of `VideoMAEForVideoClassification` with mean pooling: the mean of all tokens,
`fc_norm` (a LayerNorm whose weights come from the checkpoint) and a linear layer. Outputs
`logits`, and the optional `probs` and `label`, as `cls.LinearHead@1`. Role `head`, family
`linear`. Arguments `dim` (768), `num_classes` (2), `eps` (1e-5).

## 6. `cls.MLPHead@1`

LayerNorm, Linear to `hidden`, GELU, Dropout, Linear to `num_classes`; outputs as
`cls.LinearHead@1`. Role `head`, family `mlp`. Arguments `in_features`, `hidden`,
`num_classes`, `dropout` (0).

## 7. `video.R3D18@1`

torchvision R3D-18 with a new `fc` of `num_classes` (2) outputs; the clips `(B, T, C, H, W)`
are given to it as `(B, C, T, H, W)`. Roles `backbone` (family `r3d`) and `head` (`linear`).
The blink graph feeds it the VideoMAE processor output (ImageNet mean and std, 224 x 224), not
the normalization R3D-18 was trained with.

## 8. The blink pack

Task `video/blink/classification`: a short clip of one eye, blink (1) or not (0). Three nodes
work on one token per step `(B, T', D)`:

1. `blink.TDM@1(dim=768)`: `d_t = h_{t+1} - h_t`, the last difference repeated, and the output
   `h + Linear(d)`; with one step, `h` is given unchanged. Role `temporal`, family
   `temporal_difference`.
2. `blink.TDM@2(dim=768)`: the same differences, and the output `h + W2 GELU(W1 d + b1) + b2`
   with `W1`, `W2` of `D x D`. After the mean over the steps, the term `TDM@1` adds depends only
   on the first and the last two steps; with the GELU, every difference counts. Role `temporal`,
   family `temporal_difference`.
3. `blink.TemporalEncoder@1(dim=768, layers=2, heads=8, ffn=3072, dropout=0.1)`:
   `nn.TransformerEncoder` of post-norm layers with ReLU. Role `temporal`, family
   `transformer_encoder`.

The graphs, in `src/tysirai/packs/blink/graphs/`, all start with `video.SampleOrPad@1` and
`video.VideoMAEProcessor@1`:

| Graph | Temporal difference | Temporal encoder | Head | Frames |
|---|---|---|---|---|
| `videomae-baseline` | no | no | `video.VideoMAEClassifierHead@1` | 16 |
| `videomae-mlp` | no | no | MLP | 16 |
| `blinkvideomae-tdm` | yes | no | MLP | 16 |
| `blinkvideomae-tdm2` | yes, `blink.TDM@2` | no | MLP | 16 |
| `blinkvideomae-enc` | no | 2 layers | MLP | 16 |
| `blinkvideomae-tdm-enc` | yes | 2 layers | MLP | 16 |
| `r3d18` | | | `video.R3D18@1` | 16 |
| `blinkvideomae-tdm-10` | yes | no | MLP | 10 |
| `blinkvideomae-tdm-enc-10` | yes | 2 layers | MLP | 10 |

The MLP head has 384 hidden units and a dropout of 0.3. `tests/equivalence/test_blink_reference.py`
compares the VideoMAE graphs (all but `blinkvideomae-tdm2`, which it has no model for) with the models of the reference code (parameter counts and
logits) when that code is given (`TYSIRAI_BLINK_REFERENCE`).
