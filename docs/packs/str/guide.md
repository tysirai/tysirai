# Scene text recognition: guide

This page goes through the STR pack from start to end: the task, the datasets, running a model on an image, evaluating it under the protocol, an example of results, and training a model. It holds what is specific to scene text recognition and links to the general pages for the rest.

A small version that runs on a CPU without any dataset is the notebook [str.ipynb](https://github.com/tysirai/examples/blob/main/str/str.ipynb) of `tysirai/examples` ([open in Colab](https://colab.research.google.com/github/tysirai/examples/blob/main/str/str.ipynb)): five published models on rendered words.

```bash
pip install "tysirai[vision,text,data,report]"   # add vlm for the VLMs, train for Section 6
```

## 1. The task

1. **Input and output.** The input is one image cropped to one word or one line of text in a natural scene. The output is its text (task `str/recognition`, output `text:labels`). Finding the text in a whole image (detection, spotting) is not part of this pack. The papers of this task are collected under the id `scene-text-recognition` in the [literature tables](https://tysirai.com/literature/).
2. **Images.** The protocol gives every model the image as stored, decoded as RGB. The processor node of each model converts and resizes it, stretched to the input size of the model. No crop or detector is shared, since the datasets are word crops already.
3. **Normalization.** The prediction and the label are put in lowercase and only the characters `a-z0-9` are kept before scoring. A model that reads case and punctuation is therefore not rewarded for them here.
4. **Metrics.** Word accuracy (primary), the share of images whose normalized prediction equals the normalized label, and 1 - NED, which also counts a nearly right word ([protocols](../../reference/protocols.md), Section 2).

## 2. Datasets

TysirAI hosts none of these datasets. You get each one from its official source, under its terms, and `tysirai data scan` recognizes your copy from its card ([datasets](../../guides/data.md)).

| Group of the protocol | Datasets | Cards | Test images | Averaged |
|---|---|---|---:|---|
| Classic suite | IIIT5K, SVT, IC03, IC13, IC15, SVTP, CUTE80 | `tysirai/<name>-STR@v1` | 8,862 | yes |
| Harder real-world sets | SVHN, COCO-Text-V2 (valid split), TextZoom | `tysirai/<name>-STR@v1` | 44,100 | yes |
| Union14M-Benchmark | curve, multi-oriented, artistic, contextless, salient, multi-words, incomplete | `tysirai/Union14M-L-STR@v1` (7 splits) | 9,383 | yes |
| Union14M-Benchmark, repository split | incomplete-ori | `tysirai/Union14M-L-STR@v1` | 1,495 | no |
| Training data | MJSynth (7,224,586 crops), SynthText (5,522,808 crops), Union14M-L (3,230,742 crops) | `tysirai/MJSynth-STR@v1`, `tysirai/SynthText-STR@v1`, `tysirai/Union14M-L-STR@v1` | | |

1. **One protocol.** `str/benchmark@v1` holds the 18 test sets above, 63,840 images in all ([protocols](../../reference/protocols.md), Section 3).
2. **Where to get them.** The official source and the terms of each dataset are in [STR dataset licenses](dataset-licenses.md) and on its card (`acquire` and `license`). Most sources state no terms; CUTE80, SVHN and SynthText forbid commercial use.
3. **Copies.** The cards recognize the parquet copies made for the DTR study. These pages do not yet explain how to rebuild those copies from the official sources, so the evaluation of Section 4 needs copies made elsewhere. The notebook above needs none.
4. **Labels.** The original labels are used, with their known errors. SVHN labels the digit 0 as "10"; the protocol maps it to "0" before scoring.
5. **Scan and read.**

```bash
tysirai data scan /path/to/your/str-datasets
tysirai data list                      # the cards, the terms, the splits found locally
```

```python
import tysirai

test = tysirai.load_dataset("tysirai/IIIT5K-STR@v1", split="test")
test[0]  # {"sample_id": "test/0", "image": <PIL image>, "text": "PRIVATE"}
```

## 3. Use a model

The published STR models are in the [STR collection](https://huggingface.co/collections/tysirai/tysirai-str-6b109b8f57307b60fc08e4b9) of the Hub. All have the same input and output, so one replaces another by name.

| Models | Kind | Described in |
|---|---|---|
| `tysirai/CRNN-STR@v1`, `VGG-CTC-STR`, `VGG-BiLSTM-CTC-STR`, `ResNet-CTC-STR`, `TPS-ResNet-BiLSTM-CTC-STR`, `TPS-ResNet-BiLSTM-Attn-STR`, `TPS-ResNet-BiLSTM-Attn-CS-STR`, `ResNet-TEncoder-SRN-STR`, `MORAN-STR`, `DAN-STR`, `ASTER-STR` | converted from the DTR checkpoints | [STR nodes](index.md), Sections 1.1 to 1.3 |
| `tysirai/MGP-STR-Base-STR@v1`, `MGP-STR-Base-Union14M-STR`, `PARSeq-STR`, `CLIP4STR-B-STR`, `CLIP4STR-B-Synth-STR`, `MAERec-B-STR`, `ABINet-STR`, `ABINet-Synth-STR` | converted from their original release | [STR nodes](index.md), Sections 1.4 to 1.8 |
| `tysirai/CRNN-MJST-STR@v1`, `PBBN-CTC-MJST-STR`, `PBBN-BiLSTM-MJST-STR` | trained with TysirAI (Section 6) | [training](../../guides/training.md), Section 1.2 |
| `tysirai/Florence-2-large-STR@v1`, `GOT-OCR-2.0-STR`, `Qwen3-VL-2B-STR`, `Qwen3-VL-32B-FP8-STR`, and at `@v2` `Qwen3-VL-8B-STR`, `Qwen2.5-VL-7B-STR`, `LLaVA-NeXT-Mistral-7B-STR`, `InternVL3-8B-STR` | VLMs, zero-shot | [VLMs](../../guides/vlm.md), Section 3 |

The sources and licenses of the converted models are in [STR nodes](index.md), Section 4, and on each model card.

```python
import tysirai
from torchvision.io import read_image

model = tysirai.load("tysirai/PARSeq-STR@v1").eval()
image = read_image("word.png")  # (3, H, W), uint8 RGB, one word
out = model(images=image[None])  # a batch of one image
print(out["text:labels"])  # ["hello"]
```

1. The input is a batch of images `(B, 3, H, W)` of any size; the graph resizes and normalizes them. Give the word crop, not the whole photograph.
2. The other steps (downloading a model, `tysirai describe`, the fidelity check, a GPU) are in [using a published model](../../start/using-models.md).
3. A model can be exported to ONNX or TensorFlow Lite ([export](../../guides/export.md)); the [str folder](https://github.com/tysirai/examples/tree/main/str) of `tysirai/examples` has a demo that runs one model in the browser.

## 4. Evaluate a model

An evaluation runs one model on the protocol with your local copies, and writes one run with every prediction ([evaluation and runs](../../guides/evaluation.md)).

### 4.1 The protocol

```bash
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --device cuda
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --datasets SVT,curve   # two test sets only
```

```python
import tysirai

run = tysirai.evaluate("tysirai/CRNN-STR@v1", "str/benchmark@v1", device="cuda")
run.metrics["datasets"]["IIIT5K"]
```

A part of the scores of CRNN-STR, from its row of the board (snapshot `2026.6`, values rounded here, as fractions):

```json
{
  "datasets": {
    "IIIT5K": {"word_accuracy": 0.802, "one_minus_ned": 0.925, "n": 3000},
    "SVHN": {"word_accuracy": 0.307, "one_minus_ned": 0.314, "n": 26032},
    "curve": {"word_accuracy": 0.038, "one_minus_ned": 0.340, "n": 2426}
  },
  "groups": {
    "classic": {"word_accuracy": 0.734, "word_accuracy_weighted": 0.745},
    "harder": {"word_accuracy": 0.481, "word_accuracy_weighted": 0.382},
    "u14m": {"word_accuracy": 0.222, "word_accuracy_weighted": 0.208}
  }
}
```

1. **Two averages.** The score of a group is the unweighted mean over its datasets; `_weighted` weights each dataset by its number of images. They differ most for the harder sets (0.481 against 0.382), where SVHN has 26,032 of the 44,100 images. The tables and the board use the unweighted mean.
2. **Two metrics.** On the curved words, CRNN reads 4% of the words exactly, with a 1 - NED of 0.340: it gets a part of the characters right. Word accuracy alone does not show it.
3. **A first try.** `--limit 100` scores a few images only. Such a run is never put on a board.
4. **Settings.** `--set` changes an argument of the model for one run, for example `--set processing.keep_ratio=true`, or the prompt of a VLM. It gives another run, which the board does not take.

### 4.2 One board row

The [STR leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard) ranks the models by the unweighted mean word accuracy over the 17 averaged test sets; `incomplete-ori` is shown and not averaged. One row is one run:

```bash
tysirai evaluate tysirai/CRNN-STR@v1 --protocol str/benchmark@v1 --device cuda
tysirai leaderboard build str --out board/
```

`leaderboard build` reads the runs of your store and writes the rows with their confidence intervals ([leaderboards](../../reference/leaderboards.md)). It needs one run of every model of the board, 30 for `str`, and stops with the list of the missing ones. For a board of your own models, copy [boards/str.yaml](https://github.com/tysirai/catalog/blob/main/boards/str.yaml), keep the models you ran under `models`, and give the file in place of `str`. The data is part of the run id: a copy with other files gives another run, which the board does not take.

## 5. Results

The 12 first rows of snapshot `2026.6` of the board, of 30. Word accuracy in percent, higher is better; the interval is the 95% bootstrap interval of the mean.

| Rank | Model | Mean | 95% interval | Rank group | Classic | Harder | Union14M | Parameters (M) |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | CLIP4STR-B-STR | 93.5 | 93.2 to 93.8 | 1 | 96.9 | 88.6 | 92.2 | 158.3 |
| 2 | MGP-STR-Base-Union14M-STR | 93.3 | 93.0 to 93.6 | 1 | 96.6 | 89.7 | 91.5 | 148.0 |
| 3 | MAERec-B-STR | 93.1 | 92.8 to 93.4 | 2 | 96.3 | 88.8 | 91.9 | 142.1 |
| 4 | PARSeq-STR | 92.1 | 91.8 to 92.5 | 3 | 96.4 | 88.0 | 89.6 | 23.8 |
| 5 | ABINet-STR | 89.1 | 88.7 to 89.5 | 4 | 95.7 | 86.3 | 83.8 | 36.9 |
| 6 | GOT-OCR-2.0-STR | 81.4 | 80.8 to 81.9 | 5 | 92.2 | 81.2 | 70.6 | 560.5 |
| 7 | Qwen3-VL-32B-FP8-STR | 81.2 | 80.7 to 81.7 | 5 | 89.8 | 68.2 | 78.1 | 33,359.3 |
| 8 | Qwen3-VL-8B-STR | 80.3 | 79.8 to 80.8 | 6 | 91.0 | 62.3 | 77.4 | 8,767.1 |
| 9 | Qwen3-VL-2B-STR | 79.7 | 79.2 to 80.2 | 7 | 91.0 | 71.4 | 72.0 | 2,127.5 |
| 10 | CLIP4STR-B-Synth-STR | 79.0 | 78.5 to 79.5 | 8 | 93.0 | 76.7 | 66.0 | 158.3 |
| 11 | Qwen2.5-VL-7B-STR | 77.3 | 76.8 to 77.7 | 9 | 92.5 | 65.1 | 67.3 | 8,292.2 |
| 12 | InternVL3-8B-STR | 76.2 | 75.6 to 76.7 | 10 | 88.0 | 57.2 | 72.5 | 7,944.4 |

How to read it:

1. **Rank groups.** Rows of the same rank group are not significantly different: CLIP4STR-B and MGP-STR (Union14M) share group 1, so their order says little. With 63,840 test images the intervals are narrow, and most rows have a group of their own.
2. **The classic suite says little now.** The five first models are within 1.2 points on the classic suite (95.7 to 96.9) and 8.4 points apart on the Union14M-Benchmark (83.8 to 92.2). A claim made on the classic suite alone does not carry to the harder sets.
3. **Training data counts as much as the model.** The same CLIP4STR-B scores 93.5 when trained on real images and 79.0 when trained on MJSynth and SynthText; on the Union14M-Benchmark the two are 26.2 points apart. Compare two methods only when their training data is the same.
4. **Size.** PARSeq is 1.4 points below the first row with 23.8 M parameters, against 158.3 M. The VLMs of the table have 3.5 to 211 times the parameters of CLIP4STR-B and are below the five first models.
5. **VLMs and seen images.** The VLMs are zero-shot, and their pretraining data is not listed, so it is not known whether they have seen the test images of these public benchmarks.
6. **Published values.** The models are run on our copies with the normalization of Section 1, so the numbers are not always those of the papers. The comparison, model by model, is in [STR results](results.md), Sections 6 to 10.

Where the rest is:

| What | Where |
|---|---|
| The 30 models on each of the 18 test sets, complexity, the differences with the DTR study | [STR results](results.md) |
| The live board, with 1 - NED and the scores of each test set | [Space](https://huggingface.co/spaces/tysirai/STR-Leaderboard) |
| The rows and every prediction of each snapshot | [results dataset](https://huggingface.co/datasets/tysirai/STR-Leaderboard-results) |
| What papers report on these datasets | [literature tables](https://tysirai.com/literature/), topic `scene-text-recognition` |

## 6. Train a model

The pack has three recipes, in `src/tysirai/packs/str/recipes/`. Each trains a CTC model from scratch on MJSynth and SynthText with the settings of the clova training code: Adadelta, batches of 192 crops of 32 x 100, 300,000 steps ([training](../../guides/training.md), Sections 1 to 1.2).

| Recipe | Model trained | Published as |
|---|---|---|
| `crnn-mjst-v1.yaml` | CRNN (8.3 M parameters) | `tysirai/CRNN-MJST-STR@v1` |
| `pbbn-ctc-mjst-v1.yaml` | PBBN P4B2 with a CTC head (2.1 M) | `tysirai/PBBN-CTC-MJST-STR@v1` |
| `pbbn-bilstm-mjst-v1.yaml` | PBBN P4B2 with a BiLSTM and a CTC head (5.0 M) | `tysirai/PBBN-BiLSTM-MJST-STR@v1` |

```bash
tysirai data scan /path/to/MJSynth_STR /path/to/SynthText_STR
tysirai train src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml --out runs/crnn-mjst
tysirai evaluate file://runs/crnn-mjst/model --protocol str/benchmark@v1
```

The data and loss part of the recipe is what is specific to STR:

```yaml
model: tysirai/CRNN-STR@v1
init: scratch
data:
  train:
    - {dataset: tysirai/MJSynth-STR@v1, split: train}
    - {dataset: tysirai/SynthText-STR@v1, split: train}
  media: image
  target: text
  resize: [32, 100]
  filter_targets: true
loss: {type: ctc, logits: "permute_2:out"}
```

1. **`loss.logits`** names the inner output that the CTC loss reads, as `node:port`: the input of the `str.CTCTokenizer` node of the model.
2. **`filter_targets`** keeps the samples whose label the decoder can read: every character in its alphabet, at most its `max_length` characters, and no more frames than the model gives. Without it, one label that cannot be aligned stops the training.
3. **`init: scratch`** draws new weights; the published weights of `tysirai/CRNN-STR@v1` are not loaded.
4. **No validation split.** The recipes train for a fixed number of steps and keep the last model, so no test set chooses the epoch.

Word accuracy (%) of the three trained models on `str/benchmark@v1`, next to the published CRNN weights:

| Model | Classic | Harder | Union14M |
|---|---:|---:|---:|
| CRNN-STR (published weights, trained on MJSynth only) | 73.4 | 48.1 | 22.2 |
| CRNN-MJST-STR | 75.9 | 62.8 | 24.0 |
| PBBN-CTC-MJST-STR | 51.6 | 37.5 | 17.3 |
| PBBN-BiLSTM-MJST-STR | 75.0 | 60.9 | 23.5 |

What is not there yet:

1. **Recipes for the other models.** Only CTC models have a recipe. PARSeq, CLIP4STR and the others are evaluated with their released weights.
2. **Training on real data.** No recipe trains on real images, such as the training split of Union14M-L, although the first rows of Section 5 are models trained on real images.
3. **Fine-tuning a VLM.** The VLMs are evaluated zero-shot only.

A model trained elsewhere can be ported as a node ([adding a model](../../guides/adding-a-model.md)) or converted from its checkpoint ([converting checkpoints](../../guides/converting-checkpoints.md)), then evaluated as in Section 4.
