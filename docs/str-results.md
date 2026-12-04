# STR models: measured results

The 10 published STR models evaluated with `str/benchmark@v1` (see [Protocols](protocols.md)),
one run per model. The values are word accuracy in percent; `classic`, `harder` and `u14m` are
the unweighted averages of the protocol groups.

## 1. Results

| Model | IIIT5K | SVT | IC03 | IC13 | IC15 | SVTP | CUTE80 | SVHN | COCO-Text-V2 | TextZoom | curve | multi-oriented | artistic | contextless | salient | multi-words | incomplete | incomplete-ori | classic | harder | u14m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGG-CTC-STR | 76.5 | 75.4 | 81.5 | 81.6 | 52.6 | 56.6 | 51.4 | 42.4 | 40.0 | 71.8 | 2.4 | 0.3 | 15.4 | 26.3 | 6.1 | 27.6 | 78.3 | 79.3 | 67.9 | 51.4 | 22.4 |
| CRNN-STR | 80.2 | 82.1 | 83.6 | 81.8 | 59.8 | 66.7 | 59.4 | 30.7 | 41.5 | 72.2 | 3.8 | 0.5 | 19.1 | 22.2 | 8.4 | 21.8 | 79.7 | 86.6 | 73.4 | 48.1 | 22.2 |
| VGG-BiLSTM-CTC-STR | 83.4 | 81.5 | 88.9 | 85.2 | 63.2 | 69.8 | 64.9 | 61.1 | 52.8 | 78.8 | 4.7 | 0.5 | 26.7 | 25.3 | 8.8 | 23.9 | 83.3 | 88.1 | 76.7 | 64.2 | 24.7 |
| ResNet-CTC-STR | 84.2 | 84.2 | 88.1 | 84.9 | 65.9 | 73.8 | 68.8 | 51.6 | 52.5 | 79.5 | 6.4 | 0.7 | 30.8 | 30.3 | 13.3 | 28.5 | 85.2 | 91.1 | 78.6 | 61.2 | 27.9 |
| ResNet-TEncoder-SRN-STR | 84.6 | 83.9 | 88.2 | 84.0 | 65.0 | 71.6 | 68.4 | 40.7 | 51.5 | 78.9 | 6.8 | 0.5 | 28.7 | 25.3 | 9.7 | 21.5 | 84.4 | 89.4 | 78.0 | 57.0 | 25.3 |
| TPS-ResNet-BiLSTM-CTC-STR | 86.5 | 86.1 | 90.7 | 86.5 | 70.0 | 76.7 | 71.2 | 58.6 | 56.5 | 82.4 | 10.5 | 0.9 | 30.3 | 31.2 | 16.3 | 27.6 | 84.9 | 93.4 | 81.1 | 65.8 | 28.8 |
| TPS-ResNet-BiLSTM-Attn-STR | 87.6 | 86.6 | 92.0 | 88.7 | 71.9 | 79.1 | 72.9 | 61.2 | 58.4 | 82.7 | 11.0 | 1.2 | 33.3 | 28.9 | 18.2 | 26.4 | 89.8 | 94.0 | 82.7 | 67.4 | 29.8 |
| TPS-ResNet-BiLSTM-Attn-CS-STR | 90.7 | 86.7 | 92.6 | 92.3 | 72.8 | 77.8 | 74.0 | 62.5 | 59.7 | 86.9 | 11.0 | 1.2 | 34.4 | 39.9 | 21.2 | 34.4 | 89.2 | 94.3 | 83.8 | 69.7 | 33.1 |
| MORAN-STR | 91.1 | 84.5 | 91.2 | 88.8 | 69.2 | 75.5 | 79.5 | 49.2 | 55.2 | 82.6 | 16.4 | 1.2 | 32.3 | 27.5 | 24.4 | 28.6 | 90.4 | 96.4 | 82.8 | 62.3 | 31.5 |
| DAN-STR | 90.3 | 88.7 | 89.8 | 88.1 | 71.6 | 79.4 | 84.0 | 53.6 | 55.1 | 82.5 | 33.4 | 3.7 | 38.7 | 31.3 | 42.0 | 25.1 | 92.2 | 98.3 | 84.6 | 63.7 | 38.1 |

The runs were made with TysirAI 0.0.2, PyTorch 2.9.1 (ROCm 7.2.1) on one AMD Radeon RX 7900
XTX, batch size 64. Every model is named `tysirai/<name>@v1`. The table is written by
`scripts/str_compare.py --markdown OUT` from the run store.

## 2. Complexity

Parameters and FLOPs of one forward pass on the first sample of the protocol (an IIIT5K crop),
counted by `torch.utils.flop_counter` of PyTorch 2.9.1 (see [Evaluation](evaluation.md)).

| Model | Parameters (M) | GFLOPs |
|---|---|---|
| VGG-CTC-STR | 5.57 | 1.23 |
| CRNN-STR | 8.33 | 1.41 |
| VGG-BiLSTM-CTC-STR | 8.45 | 1.37 |
| ResNet-CTC-STR | 44.28 | 10.09 |
| ResNet-TEncoder-SRN-STR | 57.25 | 10.77 |
| TPS-ResNet-BiLSTM-CTC-STR | 48.86 | 10.59 |
| TPS-ResNet-BiLSTM-Attn-STR | 49.56 | 10.72 |
| TPS-ResNet-BiLSTM-Attn-CS-STR | 49.63 | 10.72 |
| MORAN-STR | 20.34 | 1.54 |
| DAN-STR | 18.21 | 7.49 |

## 3. Differences with the DTR study

The same weights were evaluated with DTR in an earlier study. Two models give the same word
accuracy as DTR on every dataset, within a few samples: CRNN-STR and DAN-STR. The other 8 differ,
and each difference has one of two causes, both fixes made when the models were converted
(`configs/str/models.yaml`, field `fixes` and `notes`, and the model cards):

1. **Input range.** The clovaai models (VGG-CTC, VGG-BiLSTM-CTC, ResNet-CTC and the three TPS
   models) and SRN were trained on images normalized to [-1, 1]. The DTR configurations of the
   Hub repositories had no `normalize` argument, so DTR fed [0, 1]. The TysirAI models use
   `normalize: [0.5, 0.5]`. Check: with this fix removed, VGG-CTC-STR gives the same prediction
   as DTR on all 26,032 SVHN crops.
2. **MORAN test mode.** MORAN's rectification network (MORN) runs in its deterministic test
   mode. DTR ran its random training mode, so its MORAN results cannot be reproduced exactly.

DAN-STR had an input range fix too ([0, 1] instead of [-1, 1]); the DTR study already used it.

## 4. SRN tokenizer

`str.SRNTokenizer@1` writes the end class of SRN as the literal `[s]`. None of the 63,840
predictions of ResNet-TEncoder-SRN-STR contains `[s]`, so the scores do not depend on it.
`str.SRNTokenizer@1` is kept; no `@2` is made.

## 5. Same run on two devices

The run id does not depend on the device (see [Evaluation](evaluation.md)), so a run made on two
devices can be compared prediction by prediction.

CRNN-STR on the GPU above and on the CPU of the same machine (batch size 64)
give the same run: all 63,840 predictions are equal, so the metrics and the SHA-256 of every
file of the run are equal too.

CRNN-STR on a GPU of another vendor (an NVIDIA L4, PyTorch 2.15 with CUDA 13.2, batch size 64)
gives a different run id only because the framework version differs (0.0.3; the run above was
made with 0.0.2); graph, weights, protocol and data are the same. 107 of the 63,840 predictions
differ (0.17%), on hard samples where two characters are close in score:

| Dataset | Predictions that differ | Word accuracy (L4 minus first GPU) |
|---|---:|---:|
| COCO-Text-V2 | 30 | -0.007 |
| SVHN | 27 | -0.008 |
| curve | 13 | 0.000 |
| salient | 13 | 0.000 |
| artistic | 4 | -0.111 |
| IC15 | 4 | 0.000 |
| multi-oriented | 4 | 0.000 |
| TextZoom | 4 | 0.000 |
| contextless | 3 | 0.000 |
| multi-words | 3 | 0.000 |
| IIIT5K | 1 | 0.000 |
| incomplete | 1 | 0.000 |

The group means move by at most 0.016 points (Classic 73.37 on both, Harder 48.119 and 48.114,
Union14M 22.232 and 22.216). The kernels of two GPU vendors round differently, so a prediction
whose two best characters are nearly tied can flip; the board therefore names the run of each
row, and a result is reproduced exactly only on the same kind of device.

## 6. Reproduce

```bash
tysirai data scan /path/to/str-datasets
for m in VGG-CTC-STR CRNN-STR VGG-BiLSTM-CTC-STR ResNet-CTC-STR ResNet-TEncoder-SRN-STR \
         TPS-ResNet-BiLSTM-CTC-STR TPS-ResNet-BiLSTM-Attn-STR TPS-ResNet-BiLSTM-Attn-CS-STR \
         MORAN-STR DAN-STR; do
  tysirai evaluate tysirai/$m@v1 --protocol str/benchmark@v1 --device cuda
done
python scripts/str_compare.py --markdown results.md
```
