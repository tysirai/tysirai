# Video nodes

The video nodes make clips of a dataset ready for a video backbone. They take clips as uint8
RGB frames `(T, 3, H, W)`, decoded by any reader; `tysirai.data.video.decode_video` (#261)
gives them in that form for the clips of a dataset. The
nodes need the `video` extra: `pip install 'tysirai[video]'` (PyAV, transformers, torchvision).

## 1. `video.SampleOrPad@1`

Gives every clip `num_frames` frames. A longer clip keeps the frames at
`numpy.linspace(0, T - 1, num_frames, dtype=int)`; a shorter clip repeats its last frame.

| Port | Type | Content |
|---|---|---|
| in `video` | `B, T, 3, H, W` uint8, or a list of `T, 3, H, W` | clips; the clips of a list may differ in length, not in frame size |
| out `video` | `B, N, 3, H, W` uint8 | `N = num_frames` |

| Argument | Default | Meaning |
|---|---|---|
| `num_frames` | 16 | frames per clip |

An empty clip is refused with an error that names it.

## 2. `video.VideoMAEProcessor@1`

`transformers.VideoMAEImageProcessor` on every frame: the shortest edge resized to `size`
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
32 x 32 eye crops of the blink datasets become 224 x 224. The node uses the torchvision backend
of transformers; it equals the PIL backend within 1e-6 when the resize factor is an integer
(32 to 224), and otherwise a pixel may differ by one uint8 level before normalization.
