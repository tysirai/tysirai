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

CRNN-STR was also run on a GPU of another vendor and model (an NVIDIA L4). Three runs, each with
batch size 64 and the same framework version (0.0.3), so the same run id:

| Run | Device | PyTorch |
|---|---|---|
| A | the GPU above | 2.9.1 (ROCm 7.2.1) |
| B | NVIDIA L4 | 2.9.1 (CUDA 12.8) |
| C | NVIDIA L4 | 2.15.0 (CUDA 13.2) |

| Comparison | What differs | Predictions that differ | Classic | Harder | Union14M |
|---|---|---:|---|---|---|
| A and B | the GPU and its software stack (ROCm 7.2.1 against CUDA 12.8) | 106 of 63,840 | 73.37 and 73.37 | 48.119 and 48.116 | 22.232 and 22.216 |
| B and C | the PyTorch version and its CUDA version (12.8 against 13.2) | 36 of 63,840 | 73.37 and 73.37 | 48.116 and 48.114 | 22.216 and 22.216 |

The run of A with framework version 0.0.2 (Section 1) has the same predictions as A. The
differing predictions are on hard samples, where two characters are close in score; the group
means move by at most 0.016 points. A likely cause is that the kernels of the two GPUs, and of
two PyTorch versions, round differently, so a nearly tied prediction can flip; this comparison
does not isolate the kernels. Results can therefore differ across devices and library versions
by a few predictions; the board names the run of each row, with its device and versions.

<details>
<summary>The 106 predictions that differ between A and B</summary>

| Dataset | Sample | First GPU | L4 |
|---|---|---|---|
| artistic | `benchmark_artistic/102` | `roal` | `rodal` |
| artistic | `benchmark_artistic/393` | `white` | `while` |
| artistic | `benchmark_artistic/457` | `behi` | `behl` |
| artistic | `benchmark_artistic/824` | `she` | `shel` |
| COCO-Text-V2 | `valid/1244` | `9` | `8` |
| COCO-Text-V2 | `valid/2399` | `headser` | `headse` |
| COCO-Text-V2 | `valid/2611` | `hes` | `hels` |
| COCO-Text-V2 | `valid/3104` | `creavest` | `creaiest` |
| COCO-Text-V2 | `valid/3277` | `lnosnee` | `lrosnee` |
| COCO-Text-V2 | `valid/3761` | `5` | `f` |
| COCO-Text-V2 | `valid/4341` | `165` | `15` |
| COCO-Text-V2 | `valid/4347` | `12` | `122` |
| COCO-Text-V2 | `valid/4428` | (empty) | `c` |
| COCO-Text-V2 | `valid/4580` | `bome` | `eome` |
| COCO-Text-V2 | `valid/7220` | `58` | `5` |
| COCO-Text-V2 | `valid/7822` | `fr` | `fra` |
| COCO-Text-V2 | `valid/8819` | `1g` | `jg` |
| COCO-Text-V2 | `valid/9030` | `ls` | `is` |
| COCO-Text-V2 | `valid/9291` | `s` | `1` |
| COCO-Text-V2 | `valid/9567` | `cvoca` | `gvvca` |
| COCO-Text-V2 | `valid/9789` | `2ess` | `2esss` |
| COCO-Text-V2 | `valid/9870` | `protenianclc` | `prolenianclc` |
| COCO-Text-V2 | `valid/10049` | `cuealortconeteiznss` | `cuealortconetetiznss` |
| COCO-Text-V2 | `valid/10373` | `socicty` | `socicsy` |
| COCO-Text-V2 | `valid/10692` | `nr` | `or` |
| COCO-Text-V2 | `valid/10693` | `militomtiting` | `militumtiting` |
| COCO-Text-V2 | `valid/10766` | `pr` | `p` |
| COCO-Text-V2 | `valid/11282` | `pent` | `pens` |
| COCO-Text-V2 | `valid/11664` | `5` | `p` |
| COCO-Text-V2 | `valid/11762` | `mashablels` | `mashablets` |
| COCO-Text-V2 | `valid/12441` | `corrpoes` | `conrpoes` |
| COCO-Text-V2 | `valid/12561` | `vg` | `v` |
| COCO-Text-V2 | `valid/13659` | `7j` | `2j` |
| contextless | `benchmark_contextless/15` | `ist2m64` | `ist2m6a` |
| contextless | `benchmark_contextless/391` | `kcochaoluan` | `mcochaoluan` |
| contextless | `benchmark_contextless/429` | `nonts` | `noots` |
| curve | `benchmark_curve/213` | `nontresses` | `nonresses` |
| curve | `benchmark_curve/503` | `gssinaties` | `gssanaties` |
| curve | `benchmark_curve/738` | `set` | `svet` |
| curve | `benchmark_curve/948` | `dizes` | `diies` |
| curve | `benchmark_curve/1250` | `sn` | `sxn` |
| curve | `benchmark_curve/1481` | `dunsy` | `duny` |
| curve | `benchmark_curve/1555` | `fzs` | `fzcs` |
| curve | `benchmark_curve/1575` | `psaritaten` | `pearitaten` |
| curve | `benchmark_curve/1859` | `dag` | `dazg` |
| curve | `benchmark_curve/1866` | `enpags` | `enpas` |
| curve | `benchmark_curve/1967` | `ardoriis` | `ardorins` |
| curve | `benchmark_curve/2061` | `mpamozes` | `mapamozes` |
| curve | `benchmark_curve/2242` | `jt` | `st` |
| IC15 | `test/409` | `mouel` | `moul` |
| IIIT5K | `test/1744` | `benf` | `bent` |
| IIIT5K | `test/2803` | `du` | `ou` |
| multi-oriented | `benchmark_multi_oriented/125` | `tundis` | `tndis` |
| multi-oriented | `benchmark_multi_oriented/368` | `rez` | `rex` |
| multi-oriented | `benchmark_multi_oriented/921` | `aoin` | `aein` |
| multi-oriented | `benchmark_multi_oriented/930` | `skivt` | `skivz` |
| multi-oriented | `benchmark_multi_oriented/1018` | `sohop` | `iohop` |
| multi-words | `benchmark_multi_words/111` | `lnorsplemacy` | `lnorsplrmacy` |
| multi-words | `benchmark_multi_words/199` | `mantintanceanded` | `mantinfanceanded` |
| salient | `benchmark_salient/28` | `weterrais` | `wterrais` |
| salient | `benchmark_salient/99` | `1at` | `1t` |
| salient | `benchmark_salient/235` | `hoordals` | `joordals` |
| salient | `benchmark_salient/331` | `farole` | `faroles` |
| salient | `benchmark_salient/373` | `seois` | `seos` |
| salient | `benchmark_salient/440` | `seoaigs` | `seonigs` |
| salient | `benchmark_salient/482` | `hsrror` | `hsrrok` |
| salient | `benchmark_salient/528` | `gste` | `gse` |
| salient | `benchmark_salient/534` | `taegets` | `taegests` |
| salient | `benchmark_salient/938` | `prowrns` | `prwrns` |
| salient | `benchmark_salient/950` | `j` | `jg` |
| salient | `benchmark_salient/1252` | `senrt` | `stnrt` |
| salient | `benchmark_salient/1450` | `mantomery` | `montomery` |
| salient | `benchmark_salient/1527` | `praglants` | `craglants` |
| SVHN | `test/469` | `5` | `j` |
| SVHN | `test/977` | `1` | `y` |
| SVHN | `test/1637` | `e` | (empty) |
| SVHN | `test/2208` | `y` | `yx` |
| SVHN | `test/3128` | `en` | `e` |
| SVHN | `test/3566` | `ce` | `je` |
| SVHN | `test/3700` | `jt` | `9t` |
| SVHN | `test/4641` | `q` | `9` |
| SVHN | `test/4658` | `3` | `5` |
| SVHN | `test/5615` | `e` | (empty) |
| SVHN | `test/6079` | `cs` | `gs` |
| SVHN | `test/8164` | `1` | `t` |
| SVHN | `test/9302` | `2` | `d` |
| SVHN | `test/9965` | `j` | `1` |
| SVHN | `test/10303` | `2` | `2s` |
| SVHN | `test/10304` | (empty) | `i` |
| SVHN | `test/13559` | (empty) | `i` |
| SVHN | `test/16444` | `y` | `yc` |
| SVHN | `test/17449` | `e` | (empty) |
| SVHN | `test/17799` | `0` | `o` |
| SVHN | `test/19107` | `ten` | `eten` |
| SVHN | `test/21369` | (empty) | `x` |
| SVHN | `test/21471` | `z` | `2` |
| SVHN | `test/23414` | (empty) | `i` |
| SVHN | `test/24208` | `e` | (empty) |
| SVHN | `test/24974` | `z` | `x` |
| SVHN | `test/25754` | `eaten` | `aten` |
| SVHN | `test/25780` | `j` | `i` |
| SVHN | `test/25946` | `j` | `c` |
| TextZoom | `test/8` | `1biolarbty` | `1biolarbts` |
| TextZoom | `test/2064` | `80038266` | `800382665` |
| TextZoom | `test/3031` | `obsquiousaion` | `obsqucousaion` |
| TextZoom | `test/4256` | `3eg` | `jeg` |

</details>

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
