# STR models: measured results

The 22 published STR models and the 8 VLMs of the STR board evaluated with `str/benchmark@v1`
(see [Protocols](../../reference/protocols.md)), one run per model. The VLMs are zero-shot (see [VLMs](../../guides/vlm.md)). Their pretraining data are described in words, not as a list of datasets, so it is not known whether the test images of these public benchmarks were among them; the board cannot mark an overlap for them (`test_overlap` is unknown). The values are word accuracy in percent; `classic`, `harder` and `u14m` are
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
| ASTER-STR | 93.0 | 87.5 | 89.4 | 91.1 | 73.9 | 78.0 | 81.2 | 54.0 | 52.4 | 85.5 | 29.9 | 10.2 | 25.7 | 29.0 | 45.3 | 25.7 | 90.2 | 96.5 | 84.9 | 64.0 | 36.6 |
| MGP-STR-Base-STR | 96.2 | 95.7 | 94.8 | 95.0 | 83.7 | 90.2 | 89.2 | 64.8 | 67.5 | 91.1 | 55.2 | 14.0 | 52.9 | 48.4 | 65.2 | 48.1 | 90.6 | 99.8 | 92.1 | 74.4 | 53.5 |
| MGP-STR-Base-Union14M-STR | 98.1 | 98.3 | 98.1 | 98.3 | 90.0 | 95.5 | 97.9 | 87.2 | 86.9 | 95.1 | 95.3 | 92.9 | 87.7 | 89.9 | 91.7 | 86.6 | 96.6 | 100.0 | 96.6 | 89.7 | 91.5 |
| PARSeq-STR | 98.4 | 97.5 | 97.7 | 98.3 | 89.6 | 94.7 | 98.6 | 87.5 | 81.2 | 95.3 | 92.4 | 90.9 | 82.9 | 89.2 | 86.7 | 86.9 | 98.1 | 100.0 | 96.4 | 88.0 | 89.6 |
| CLIP4STR-B-STR | 98.7 | 98.0 | 97.6 | 98.2 | 90.5 | 96.6 | 99.0 | 87.5 | 83.1 | 95.1 | 96.3 | 95.8 | 86.4 | 92.4 | 90.7 | 88.2 | 95.6 | 99.8 | 96.9 | 88.6 | 92.2 |
| CLIP4STR-B-Synth-STR | 97.0 | 94.4 | 95.3 | 95.2 | 83.8 | 90.5 | 94.4 | 68.8 | 69.2 | 92.2 | 71.0 | 26.0 | 63.3 | 66.5 | 77.9 | 65.7 | 91.8 | 99.9 | 93.0 | 76.7 | 66.0 |
| MAERec-B-STR | 98.4 | 97.5 | 97.2 | 98.5 | 89.2 | 94.1 | 99.0 | 88.0 | 83.1 | 95.2 | 93.3 | 90.1 | 87.2 | 93.1 | 90.9 | 91.4 | 97.1 | 99.9 | 96.3 | 88.8 | 91.9 |
| ABINet-STR | 98.1 | 97.4 | 97.3 | 97.7 | 88.5 | 93.8 | 97.2 | 85.9 | 78.8 | 94.1 | 88.2 | 76.3 | 77.2 | 82.7 | 82.0 | 81.5 | 98.3 | 99.7 | 95.7 | 86.3 | 83.8 |
| ABINet-Synth-STR | 96.4 | 94.4 | 92.6 | 93.5 | 82.1 | 89.3 | 89.6 | 62.3 | 65.4 | 89.8 | 60.9 | 14.1 | 47.6 | 46.9 | 65.8 | 48.4 | 91.9 | 99.5 | 91.1 | 72.5 | 53.6 |
| CRNN-MJST-STR | 82.2 | 82.5 | 89.3 | 84.4 | 62.3 | 68.1 | 62.8 | 58.8 | 51.5 | 78.2 | 3.9 | 0.4 | 24.0 | 27.0 | 6.8 | 23.0 | 83.2 | 86.2 | 75.9 | 62.8 | 24.0 |
| PBBN-CTC-MJST-STR | 63.9 | 55.6 | 70.9 | 68.9 | 34.0 | 34.3 | 33.7 | 26.6 | 26.2 | 59.5 | 0.7 | 0.4 | 6.8 | 21.6 | 2.8 | 25.1 | 63.5 | 64.7 | 51.6 | 37.5 | 17.3 |
| PBBN-BiLSTM-MJST-STR | 81.7 | 81.1 | 88.9 | 85.1 | 61.2 | 67.4 | 59.4 | 54.9 | 50.7 | 77.2 | 3.1 | 0.6 | 21.4 | 27.0 | 4.9 | 24.7 | 82.6 | 83.9 | 75.0 | 60.9 | 23.5 |
| Florence-2-large-STR | 71.3 | 54.4 | 56.9 | 62.2 | 30.7 | 29.8 | 50.3 | 31.2 | 17.7 | 43.4 | 29.3 | 11.6 | 23.9 | 23.1 | 14.9 | 54.6 | 55.1 | 76.5 | 50.8 | 30.8 | 30.4 |
| GOT-OCR-2.0-STR | 96.7 | 93.2 | 95.0 | 95.6 | 84.4 | 87.4 | 92.7 | 80.0 | 72.3 | 91.4 | 72.8 | 40.7 | 60.8 | 73.0 | 70.7 | 83.8 | 92.6 | 99.5 | 92.2 | 81.2 | 70.6 |
| Qwen3-VL-2B-STR | 95.4 | 92.7 | 94.2 | 92.1 | 81.8 | 87.6 | 93.1 | 59.0 | 67.4 | 87.8 | 87.0 | 80.2 | 75.3 | 73.8 | 65.9 | 81.5 | 40.4 | 98.6 | 91.0 | 71.4 | 72.0 |
| Qwen3-VL-8B-STR | 94.3 | 94.1 | 92.2 | 90.8 | 83.6 | 90.2 | 92.0 | 34.7 | 66.2 | 86.0 | 89.5 | 84.4 | 78.3 | 78.4 | 70.8 | 82.4 | 57.7 | 99.2 | 91.0 | 62.3 | 77.4 |
| Qwen2.5-VL-7B-STR | 95.3 | 93.5 | 93.3 | 93.0 | 85.7 | 91.9 | 94.4 | 43.4 | 64.5 | 87.3 | 85.9 | 81.2 | 73.4 | 69.4 | 67.7 | 47.4 | 45.8 | 98.9 | 92.5 | 65.1 | 67.3 |
| LLaVA-NeXT-Mistral-7B-STR | 88.1 | 86.6 | 83.7 | 82.6 | 70.2 | 78.0 | 83.3 | 32.0 | 51.5 | 71.0 | 75.1 | 53.5 | 62.4 | 28.5 | 52.9 | 26.7 | 17.5 | 95.8 | 81.8 | 51.5 | 45.2 |
| InternVL3-8B-STR | 92.1 | 91.3 | 90.1 | 91.1 | 77.6 | 84.0 | 89.6 | 29.9 | 58.0 | 83.5 | 83.3 | 61.5 | 69.1 | 70.9 | 67.1 | 81.7 | 73.8 | 98.7 | 88.0 | 57.2 | 72.5 |
| Qwen3-VL-32B-FP8-STR | 96.7 | 90.0 | 94.0 | 93.8 | 78.5 | 80.9 | 94.4 | 51.6 | 64.8 | 88.2 | 89.2 | 81.6 | 74.6 | 80.9 | 59.1 | 90.2 | 71.2 | 99.1 | 89.8 | 68.2 | 78.1 |

The runs of the first 10 models were made with TysirAI 0.0.2, PyTorch 2.9.1 (ROCm 7.2.1) on one
AMD Radeon RX 7900 XTX, batch size 64. Up to v0.1.6 the evaluator split each batch into one forward pass per image size, and most STR test images have a size of their own, so most forward passes of the STR runs on this page held one image: the batch size set how many images were read at a time. Since v0.1.7 `str.ImageProcessor@1` takes a list of images of different sizes, so a batch is one forward pass; on 256 images of 256 sizes, CRNN-STR gives the same texts both ways. The runs of ASTER-STR and of the first seven VLMs (all but Qwen3-VL-32B-FP8-STR) were made with
TysirAI 0.0.3 (with the VLM nodes of this release), PyTorch 2.15.0 (CUDA 13.2) on one NVIDIA L4
each; the VLMs use the batch size of their configuration (`max_batch`). The runs of the two
MGP-STR models were made with the same setup and the code of the next release (the runs record
0.0.3, the version of the installed package metadata); their predictions equal those of the
original code (AlibabaResearch/AdvancedLiterateMachinery, its `test_final.py` decoding) on
99.96% of the samples, and the accuracies of the two differ by at most 0.07 point per dataset.
The run of PARSeq-STR was made the same way; its predictions equal those of the original code
(baudm/parseq v1.0.0, decoded as its `read.py`) on 99.989% of the samples. The first runs of the two CLIP4STR models were made the same way; their predictions equal those of
the original code (VamosC/CLIP4STR, decoded as its `test.py`, one image at a time) on all the
samples (Section 8). The run of MAERec-B-STR was made the same way; its predictions equal those of
the original code (Mountchicken/Union14M on MMOCR 1.x: its network and attention postprocessor,
on the inputs of our image processor) on 99.984% of the samples (Section 9). The run of
ABINet-STR was made the same way; its predictions equal those of the original code (baudm/parseq
v1.0.0, run as a black box, decoded as its `read.py`) on 99.983% of the samples (Section 10). The runs of ABINet-Synth-STR, of CLIP4STR-B-Synth-STR (run again: the table gives this run, whose predictions differ from those of its first run on 399 samples, for a cause not identified; Section 8 compares the first run), of Qwen3-VL-32B-FP8-STR and of the three models trained by TysirAI (CRNN-MJST-STR, PBBN-CTC-MJST-STR and PBBN-BiLSTM-MJST-STR, see [Training](../../guides/training.md)) were made with PyTorch 2.15.0 (CUDA 13.2) on one NVIDIA L4 each (Qwen3-VL-32B-FP8-STR on three, with `device_map: auto`, since its weights do not fit in one; see [VLMs](../../guides/vlm.md)), with the code of later releases (the runs record 0.0.7, the version of the installed package metadata). Every model is named
`tysirai/<name>` at the version of [catalog/boards/str.yaml](https://github.com/tysirai/catalog/blob/main/boards/str.yaml) (`@v2` for Qwen3-VL-8B,
Qwen2.5-VL-7B, LLaVA-NeXT and InternVL3, `@v1` for the others). The table is written by
`scripts/str_compare.py --markdown OUT` from the run store.

## 2. Complexity

Parameters and FLOPs of one forward pass on the first sample of the protocol (an IIIT5K crop),
counted by `torch.utils.flop_counter` (see [Evaluation](../../guides/evaluation.md)). For a VLM the forward
pass is the whole greedy generation of the answer, and the parameters are those of the external
weights.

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
| ASTER-STR | 20.99 | 1.82 |
| MGP-STR-Base-STR | 147.95 | 49.75 |
| MGP-STR-Base-Union14M-STR | 147.95 | 49.75 |
| PARSeq-STR | 23.83 | 6.58 |
| CLIP4STR-B-STR | 158.26 | 42.15 |
| CLIP4STR-B-Synth-STR | 158.26 | 42.15 |
| MAERec-B-STR | 142.11 | 78.96 |
| ABINet-STR | 36.86 | 14.56 |
| Florence-2-large-STR | 776.51 | 1717.04 |
| GOT-OCR-2.0-STR | 560.53 | 1163.09 |
| Qwen3-VL-2B-STR | 2127.53 | 460.02 |
| Qwen3-VL-8B-STR | 8767.12 | 1597.06 |
| Qwen2.5-VL-7B-STR | 8292.17 | 803.79 |
| LLaVA-NeXT-Mistral-7B-STR | 7566.75 | 18676.74 |
| InternVL3-8B-STR | 7944.37 | 21461.09 |

## 3. Differences with the DTR study

The same weights were evaluated with DTR in an earlier study. Two models give the same word
accuracy as DTR on every dataset, within a few samples: CRNN-STR and DAN-STR. The other 8 differ,
and each difference has one of two causes, both fixes made when the models were converted
(`catalog/configs/str/models.yaml`, field `fixes` and `notes`, and the model cards):

1. **Input range.** The clovaai models (VGG-CTC, VGG-BiLSTM-CTC, ResNet-CTC and the three TPS
   models) and SRN were trained on images normalized to [-1, 1]. The DTR configurations of the
   Hub repositories had no `normalize` argument, so DTR fed [0, 1]. The TysirAI models use
   `normalize: [0.5, 0.5]`. Check: with this fix removed, VGG-CTC-STR gives the same prediction
   as DTR on all 26,032 SVHN crops.
2. **MORAN test mode.** MORAN's rectification network (MORN) runs in its deterministic test
   mode. DTR ran its random training mode, so its MORAN results cannot be reproduced exactly.

DAN-STR had an input range fix too ([0, 1] instead of [-1, 1]); the DTR study already used it.

The VLMs were compared with the DTR predictions sample by sample (`scripts/str_vlm_dtr.py`), on
all 63,840 samples. `Identical` is the share of identical
predictions, `Same result` the share of samples that are correct or wrong in both; `Ours` and
`DTR` are the mean word accuracy over the 17 averaged datasets, both scored by the protocol.

| Model | Identical (%) | Same result (%) | Ours | DTR | Difference |
|---|---:|---:|---:|---:|---:|
| Florence-2-large-STR | 98.37 | 99.66 | 38.85 | 38.87 | -0.01 |
| GOT-OCR-2.0-STR | 99.27 | 99.75 | 81.36 | 81.33 | +0.03 |
| Qwen3-VL-2B-STR | 96.70 | 99.37 | 79.73 | 79.78 | -0.05 |
| Qwen3-VL-8B-STR | 97.63 | 99.16 | 80.33 | 80.34 | -0.01 |
| Qwen2.5-VL-7B-STR | 97.29 | 99.23 | 77.26 | 77.32 | -0.07 |
| LLaVA-NeXT-Mistral-7B-STR | 96.32 | 99.55 | 61.39 | 61.35 | +0.04 |
| InternVL3-8B-STR | 98.26 | 99.59 | 76.15 | 76.11 | +0.04 |

The predictions are not all identical to DTR's (both generate in bfloat16, on other GPUs and
software versions); the mean differs by at most 0.07 point.

The same comparison for the 11 STR models whose weights come from DTR, on the same samples:

| Model | Identical (%) | Same result (%) | Ours | DTR | Cause |
|---|---:|---:|---:|---:|---|
| VGG-CTC-STR | 70.19 | 92.79 | 46.26 | 45.81 | input range |
| CRNN-STR | 98.13 | 99.78 | 47.86 | 47.87 | DTR's file (likely code version) |
| VGG-BiLSTM-CTC-STR | 78.97 | 94.58 | 53.10 | 53.33 | input range |
| ResNet-CTC-STR | 81.94 | 95.23 | 54.63 | 54.06 | input range |
| ResNet-TEncoder-SRN-STR | 66.53 | 93.34 | 52.57 | 51.96 | input range |
| TPS-ResNet-BiLSTM-CTC-STR | 78.56 | 94.03 | 56.89 | 56.18 | input range |
| TPS-ResNet-BiLSTM-Attn-STR | 82.92 | 95.16 | 58.22 | 57.94 | input range |
| TPS-ResNet-BiLSTM-Attn-CS-STR | 80.49 | 94.66 | 60.44 | 60.35 | input range |
| MORAN-STR | 85.09 | 95.19 | 58.10 | 58.85 | MORAN test mode |
| DAN-STR | 99.38 | 99.88 | 61.73 | 61.73 | DTR's file (likely code version) |
| ASTER-STR | 99.52 | 99.93 | 61.29 | 61.30 | DTR's file (likely code version) |

CRNN-STR, DAN-STR and ASTER-STR have the mean of DTR within 0.01 point, but 0.5 to 1.9% of
their predictions differ, on hard samples (mostly SVHN and Union14M). On a sample of these, the
current DTR code with the same weights agrees with us: run on the CPU on 90 samples where the
two differ (25 of CRNN-STR on SVHN and 25 on Union14M curve, 20 of DAN-STR and 20 of ASTER-STR
on SVHN), it gives our prediction on 86 and DTR's file on 4. The most likely cause is that DTR's
file was made with another version of the DTR code, not identified: the weights of CRNN-STR on
the Hub have not changed since May 2025. The 86 samples support this cause; the 4 others do
not, and for them a difference of the port is as possible as a numerical one (this check ran on
the CPU, our runs on GPUs, and our own runs on two GPUs differ on 107 of the 63,840 samples).
Nor does the check exclude a difference of the port on unchecked samples, and the weight
history of DAN-STR
and ASTER-STR was not checked against the date of the file. For the grey input of CRNN-STR, the
differing images of SVHN, COCO-Text-V2, curve and multi-oriented are all RGB, and their grey
image is the same read directly or through RGB.

`tests/fidelity/test_str_dtr.py` keeps these comparisons as a test: the shares
of the two tables, rounded down to 0.1 point, are floors in `tests/fidelity/str_dtr.yaml`, each
with its cause, and a run below a floor fails. The test needs the runs and DTR's prediction
files, which are not public, so it runs on the lab GPU server
(`TYSIRAI_RUNS=RUNS TYSIRAI_DTR_PREDICTIONS=DIR pytest tests/fidelity`) and is skipped elsewhere.
The models converted from their original releases are checked against their original code by
their fidelity sets instead.

## 4. SRN tokenizer

`str.SRNTokenizer@1` writes the end class of SRN as the literal `[s]`. None of the 63,840
predictions of ResNet-TEncoder-SRN-STR contains `[s]`, so the scores do not depend on it.
`str.SRNTokenizer@1` is kept; no `@2` is made.

## 5. Same run on two devices

The run id does not depend on the device (see [Evaluation](../../guides/evaluation.md)), so a run made on two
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

<details markdown>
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

## 6. MGP-STR against the published results

The README of the original (OCR/MGP-STR, commit fb6187e) reports the fused answer ("Fuse") of
each released model. The values below are word accuracy in percent; the test sets of the README
are named as there.

| Model | Dataset (README) | README | TysirAI | Our test set |
|---|---|---|---|---|
| MGP-STR-Base-STR | IIIT | 96.2 | 96.2 | IIIT5K (3000) |
| MGP-STR-Base-STR | SVT | 94.9 | 95.7 | SVT (647) |
| MGP-STR-Base-STR | IC13_857 | 97.6 | 95.0 | IC13 (1095) |
| MGP-STR-Base-STR | IC15_1811 | 87.9 | 83.7 | IC15 (2077) |
| MGP-STR-Base-STR | SVTP | 90.2 | 90.2 | SVTP (645) |
| MGP-STR-Base-STR | CUTE | 89.2 | 89.2 | CUTE80 (288) |
| MGP-STR-Base-Union14M-STR | IIIT | 98.5 | 98.1 | IIIT5K (3000) |
| MGP-STR-Base-Union14M-STR | SVT | 98.5 | 98.3 | SVT (647) |
| MGP-STR-Base-Union14M-STR | IC13_1015 | 98.6 | 98.3 | IC13 (1095) |
| MGP-STR-Base-Union14M-STR | IC15_2077 | 89.9 | 90.0 | IC15 (2077) |
| MGP-STR-Base-Union14M-STR | SVTP | 97.2 | 95.5 | SVTP (645) |
| MGP-STR-Base-Union14M-STR | CUTE | 98.3 | 97.9 | CUTE80 (288) |

1. IC13 and IC15 of the README are other subsets (857, 1015 and 1811 images) than those of
   `str/benchmark@v1` (1095 and 2077), so these rows are not comparable, except IC15_2077 of the
   Union14M model (89.9 against 90.0).
2. On the same images, the predictions of the converted models equal those of the original
   code with the decoding of its `test_final.py` on 99.96% of the 63,840 samples (Section 1).
   So the converted models reproduce the released checkpoints with the released decoding.
   The cause of the other differences with the README is not known: the test data or the
   evaluation of the README may differ (its copies of the test sets, its label filtering), or
   its scores may come from another checkpoint or decoding than those released. The largest is
   SVTP for the Union14M model (1.7 points, 11 images).

## 7. PARSeq against the published results

The README of the original (baudm/parseq, commit 315d19b) reports the word accuracy of the
released `parseq` model on the 36-character set with its `test.py`. The values are in percent;
the test sets of the README are named as there.

| Model | Dataset (README) | README | TysirAI | Our test set |
|---|---|---|---|---|
| PARSeq-STR | IIIT5k | 99.00 | 98.4 | IIIT5K (3000) |
| PARSeq-STR | SVT | 97.84 | 97.5 | SVT (647) |
| PARSeq-STR | IC13_1015 | 98.13 | 98.3 | IC13 (1095) |
| PARSeq-STR | IC15_2077 | 89.22 | 89.6 | IC15 (2077) |
| PARSeq-STR | SVTP | 96.90 | 94.7 | SVTP (645) |
| PARSeq-STR | CUTE80 | 98.61 | 98.6 | CUTE80 (288) |

1. IC13_1015 of the README is another subset than IC13 of `str/benchmark@v1` (1095 images), so
   that row is not comparable.
2. On the same images, the predictions of the converted model equal those of the original code
   with the decoding of its `read.py` on 99.989% of the 63,840 samples (Section 1). So the
   converted model reproduces the released checkpoint with the released decoding.
3. The cause of the other differences with the README is not known. The largest is SVTP (2.2
   points, 14 images): the images that our run reads wrongly are read wrongly by the original
   code too. Our SVTP copy is the DTR mirror, whose card does not name its source, so it may
   differ from the copy of the README; the README scores may also come from another checkpoint
   or evaluation than those released.

## 8. CLIP4STR against the published results

The README of the original (VamosC/CLIP4STR, commit 893ed62) reports the word accuracy of the
released CLIP4STR-B models, trained on MJSynth and SynthText (MJ+ST, `tysirai/CLIP4STR-B-Synth-STR`)
and on the real data of PARSeq (Real(3.3M), `tysirai/CLIP4STR-B-STR`). The values are in
percent; the test sets of the README are named as there, with their sizes.

The TysirAI column gives the first runs (TysirAI 0.0.3); the table of Section 1 has the later run of CLIP4STR-B-Synth-STR.

| Model | Dataset (README) | README | TysirAI | Our test set |
|---|---|---|---|---|
| CLIP4STR-B-Synth-STR | IIIT5K (3,000) | 97.70 | 96.8 | IIIT5K (3000) |
| CLIP4STR-B-Synth-STR | SVT (647) | 95.36 | 94.4 | SVT (647) |
| CLIP4STR-B-Synth-STR | IC13 (1,015) | 96.06 | 95.2 | IC13 (1095) |
| CLIP4STR-B-Synth-STR | IC15 (2,077) | 84.02 | 83.5 | IC15 (2077) |
| CLIP4STR-B-Synth-STR | SVTP (645) | 91.47 | 90.4 | SVTP (645) |
| CLIP4STR-B-Synth-STR | CUTE (288) | 94.44 | 94.4 | CUTE80 (288) |
| CLIP4STR-B-STR | IIIT5K (3,000) | 99.20 | 98.7 | IIIT5K (3000) |
| CLIP4STR-B-STR | SVT (647) | 98.30 | 98.0 | SVT (647) |
| CLIP4STR-B-STR | IC13 (1,015) | 98.23 | 98.2 | IC13 (1095) |
| CLIP4STR-B-STR | IC15 (2,077) | 90.61 | 90.5 | IC15 (2077) |
| CLIP4STR-B-STR | SVTP (645) | 96.90 | 96.6 | SVTP (645) |
| CLIP4STR-B-STR | CUTE (288) | 99.65 | 99.0 | CUTE80 (288) |

1. IC13 of the README has 1,015 images, ours 1,095, so these rows are not comparable. The IC15
   subset of 1,811 images of the README is not in `str/benchmark@v1`.
2. The original code decodes a batch with its refinement over every step of the batch, so the
   prediction of an image depends on the other images of its batch (a short word can read the
   steps that a longer word of the batch adds). The converted model refines each image on its
   own steps only. In batches of 64, the original code gives other predictions than ours on
   0.24% (Real) and 0.56% (MJ+ST) of the samples; one image at a time, it gives ours on all of
   them. So Section 1 compares with the original code one image at a time.
3. On the same images, the predictions of the converted models equal those of the original code
   one image at a time on all the 63,840 samples. So the converted models reproduce the released
   checkpoints with the released decoding.
4. The cause of the other differences with the README is not known. The largest are SVTP, SVT
   and IIIT5K of the MJ+ST model (1.1, 0.9 and 0.9 point). Part of them may come from the
   batches: we ran the original code both ways, and on these test sets it scores up to 0.3
   point more in batches of 64 than one image at a time (IC15 of the MJ+ST model). Two other
   possible causes are not verified: our copies of the test sets are the DTR mirrors, which may
   differ from those of the README, and the README scores may come from another evaluation
   (its label filtering).

## 9. MAERec against the published results

The README of the original (Mountchicken/Union14M, commit 7fbb89a) reports two averages of the
released MAERec-B: the word accuracy over six common benchmarks and over the Union14M-Benchmark.
The values are in percent.

| Model | Average (README) | README | TysirAI | Our test sets |
|---|---|---|---|---|
| MAERec-B-STR | Common benchmarks | 96.2 | 96.1 | IIIT5K, SVT, IC13, IC15, SVTP, CUTE80 |
| MAERec-B-STR | Union14M-Benchmarks | 85.2 | 91.9 | the 7 subsets of `u14m` |

1. The README does not list the test sets of its averages in its text. Its other table names
   IC13 of 1,015 images, while IC13 of `str/benchmark@v1` has 1,095, so the first row is not
   exactly comparable. Our value is the unweighted mean of our six sets.
2. On the same images, the predictions of the converted model equal those of the original code
   (its network and decoding, on inputs resized by `str.ImageProcessor@1` as the MMOCR test
   pipeline: BGR, bilinear without antialiasing) on 99.984% of the 63,840 samples, and the
   accuracies of the two differ by at most 0.07 point per dataset. So the converted model
   reproduces the released checkpoint with the released decoding; the resize of the original
   pipeline (OpenCV) is not part of this comparison.
3. The cause of the difference on the Union14M-Benchmark (6.7 points) is not known. The README
   does not state which subsets enter its average or how they are weighted; it may include
   other subsets than the seven of `u14m`, or another copy of them. This is not verified.

## 10. ABINet against the published results

The README of baudm/parseq reports no accuracy of its ABINet. The PARSeq paper (Bautista and
Atienza, ECCV 2022, arXiv:2207.06966v1, Table 6) reports ABINet trained on the same real data,
36-character word accuracy, mean of four training runs. The values are in percent; the test sets
of the paper are named as there.

| Model | Dataset (paper) | Paper | TysirAI | Our test set |
|---|---|---|---|---|
| ABINet-STR | IIIT5k (3,000) | 98.6 | 98.1 | IIIT5K (3000) |
| ABINet-STR | SVT (647) | 97.8 | 97.4 | SVT (647) |
| ABINet-STR | IC13 (1,015) | 97.8 | 97.7 | IC13 (1095) |
| ABINet-STR | IC15 (2,077) | 88.5 | 88.5 | IC15 (2077) |
| ABINet-STR | SVTP (645) | 93.9 | 93.8 | SVTP (645) |
| ABINet-STR | CUTE (288) | 97.7 | 97.2 | CUTE80 (288) |

1. IC13 of the paper has 1,015 images, ours 1,095, so that row is not comparable.
2. The paper reports the mean and standard deviation of four runs; the release has one
   checkpoint, and which run it is is not stated. On IC15, SVTP and CUTE our values are lower
   than the means by at most one standard deviation (by 0.0, 0.1 and 0.5 point, for standard
   deviations of 0.2, 0.8 and 0.7). On IIIT5k (0.5 point lower, about 16 images, standard
   deviation 0.2) and SVT (0.4 point lower, about 3 images, standard deviation 0.3) they are
   lower by more. The cause of these two is not established. The released PARSeq, from the same
   authors and evaluated on the same copies, is lower than its README by a similar amount on
   the same two sets (0.6 point on IIIT5K, 0.3 on SVT; Section 7), which points to our copies
   of the test sets (the paper reconciles the annotations of IIIT5k and SVT by hand) more than
   to the checkpoint; this is not verified.
3. On the same images, the predictions of the converted model equal those of the original code
   (run as a black box, Section 3 of [STR nodes](index.md)) on 99.983% of the 63,840
   samples. So the converted model reproduces the released checkpoint with the released
   decoding.
4. The paper counts 36.858 M parameters and 7.289 GFLOPs (fvcore, which counts one multiply-add
   as one operation). We count 36.86 M parameters and 14.56 GFLOPs, two per multiply-add.

## 11. Reproduce

```bash
tysirai data scan /path/to/str-datasets
for m in VGG-CTC-STR CRNN-STR VGG-BiLSTM-CTC-STR ResNet-CTC-STR ResNet-TEncoder-SRN-STR \
         TPS-ResNet-BiLSTM-CTC-STR TPS-ResNet-BiLSTM-Attn-STR TPS-ResNet-BiLSTM-Attn-CS-STR \
         MORAN-STR DAN-STR ASTER-STR MGP-STR-Base-STR MGP-STR-Base-Union14M-STR PARSeq-STR \
         CLIP4STR-B-STR CLIP4STR-B-Synth-STR MAERec-B-STR ABINet-STR ABINet-Synth-STR \
         CRNN-MJST-STR PBBN-CTC-MJST-STR PBBN-BiLSTM-MJST-STR \
         Florence-2-large-STR GOT-OCR-2.0-STR Qwen3-VL-2B-STR; do
  tysirai evaluate tysirai/$m@v1 --protocol str/benchmark@v1 --device cuda
done
for m in Qwen3-VL-8B-STR Qwen2.5-VL-7B-STR LLaVA-NeXT-Mistral-7B-STR InternVL3-8B-STR; do
  tysirai evaluate tysirai/$m@v2 --protocol str/benchmark@v1 --device cuda
done
# about 35 GB of weights: needs several GPUs (device_map: auto), three 24 GB GPUs in the study
tysirai evaluate tysirai/Qwen3-VL-32B-FP8-STR@v1 --protocol str/benchmark@v1 --device cuda
python scripts/str_compare.py --markdown results.md
```
