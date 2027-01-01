# VLMs

A vision-language model (VLM) is a graph of three nodes, like any other model: a prompt, the generation, and a parser. The prompt and the parser are in the graph, so they are saved with every run and visible in the configuration.

```bash
pip install "tysirai[vlm]"
```

## 1. A VLM as a graph

```json
{
  "schema": "graph/1",
  "task": "str/recognition",
  "inputs": {"images": "image"},
  "nodes": {
    "prompt": {"type": "vlm.ChatPrompt@1",
               "args": {"text": "Read the word in the image. Answer with the word only.",
                        "name": "str_word_v1"},
               "inputs": {"images": "images"}},
    "generate": {"type": "vlm.External@1",
                 "args": {"model": "<repository>", "revision": "<full commit SHA>",
                          "max_new_tokens": 32, "dtype": "bfloat16"},
                 "inputs": {"chat": "prompt:chat"}},
    "parse": {"type": "str.WordParser@2", "args": {"mode": "extract"},
              "inputs": {"text": "generate:text"}}
  },
  "outputs": {"text:labels": "parse:labels", "text:clean": "parse:clean"}
}
```

### 1.1 By the name of the repository

A vision-language model that `transformers` supports also loads by its name, without a graph of your
own. It answers one question for each image:

```python
import tysirai

name = "HuggingFaceTB/SmolVLM-256M-Instruct@d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
model = tysirai.load(name).to("cuda")
out = model(images=[image], questions=["What is in the image?"])  # uint8 tensors (3, H, W)
print(out["text"], out["cut"])
```

The dtype is that of the repository, and an answer has at most 128 tokens; `cut` marks an answer that
reached this limit before it ended. A repository without a chat template needs a graph with its own `input_mode`. Such a
model is saved without its weights only, and one from a local folder is not saved.

## 2. Nodes

| Type | Inputs | Outputs | Arguments |
|---|---|---|---|
| `vlm.ChatPrompt@1` | `images (B, C, H, W)`, or a list of images of different sizes | `chat` [chat] | `text` (the instruction), `system` (optional system message), `name` (label of the prompt in reports) |
| `vlm.QuestionPrompt@1` | `images` as `vlm.ChatPrompt`, `questions` [text], one per image | `chat` [chat] | `text` (optional instruction after each question), `system`, `name` |
| `vlm.External@1` (kind `external`) | `chat` [chat] | `text` [text] | `model` (repository id), `revision` (full commit SHA), `engine` (`transformers`), `max_new_tokens` (32), `dtype` (`float32`, `bfloat16`, `float16`; default `float32`), `padding_side` (`left`), `input_mode` (`chat`, `prompt`, `image_only`; default `chat`), `stop_strings` (optional), `max_batch` (optional), `device_map` (optional: `auto`, `balanced`, `balanced_low_0`, `sequential`) |
| `vlm.External@2` (kind `external`) | as `vlm.External@1` | `text` [text], `cut (B)` bool [text.cut] | as `vlm.External@1` |
| `vlm.External@3` (kind `external`) | as `vlm.External@1` | as `vlm.External@2` | as `vlm.External@1`, with `source` (`host`, `repository`, `commit`, and `files` with their SHA-256) in place of `model` and `revision` |
| `vlm.YesNoScore@1` (kind `external`) | `images (B, C, H, W)`, or a list of images of different sizes | `probs (B, K)` [multilabel.probs] | `model`, `revision`, `dtype`, `max_batch`, `device_map` (as `vlm.External`), `questions` (one per class), `image_size` (optional square side), `system` (optional system message) |
| `vlm.ChoiceScore@1` (kind `external`) | `images` as `vlm.YesNoScore` | `probs (B, K)` [cls.probs] | as `vlm.YesNoScore`, with `question` (holds `{options}` once) and `choices` (the class names, 2 to 26) in place of `questions` |
| `vlm.YesNoScore@2`, `vlm.ChoiceScore@2` (kind `external`) | as `@1` | `probs` as `@1`, `mass` [answer.mass] and `first` [answer.first], both `(B, K)` for yes/no and `(B)` for a choice | as `@1` |
| `str.WordParser@2` | `text` [text] | `labels` [text], `clean (B)` bool [text.clean] | `mode` (`extract`, `trim` or `strip`; default `extract`), `chars` (for `trim`; default `"'.,!?`) |
| `medvqa.AnswerParser@1` | `text` [text] | `answers` [text], `clean (B)` bool [text.clean] | none |

1. `vlm.ChatPrompt` builds one conversation per image: the optional system message, then a user message with the image and the instruction. The chat template of the model is applied by its processor in `vlm.External`. It handles each image on its own, so its input accepts a list of images of different sizes (`Node.ragged`): the evaluator then passes a batch of consecutive samples as they are, without grouping them by size.
2. `vlm.External` loads the model with `AutoModelForImageTextToText` and `AutoProcessor` from its own repository, at the given commit. Only `safetensors` weights are loaded and no code of the repository is run. Decoding is greedy (`do_sample=False`, one beam); the generation configuration of the repository, at that commit, applies otherwise. A local folder with the name of the repository is refused, so the commit always applies.
    - `input_mode`: `chat` applies the chat template of the processor (general VLMs); `prompt` sends the text of the user message as a plain prompt with the image (task tokens such as Florence-2's `<OCR>`); `image_only` sends the image alone, and the processor builds the prompt (GOT-OCR 2.0).
    - `stop_strings` stops generation at a string; when it is one known token, that token is the end token instead (and the padding token if the tokenizer has none), so a batch answers like single images, and no stop-string criteria are built at every call unless the generation configuration of the repository sets stop strings of its own (they are then replaced).
    - `max_batch` splits a batch into chunks of at most that many conversations, in order. It bounds the memory; since the composition of a batch can change the numerics, it is part of the graph.
    - `device_map` places the model over all visible GPUs with `transformers` (through `accelerate`), for a model too large for one GPU; the device the graph was moved to is then ignored, and the model is never moved. Left out, nothing changes: the graph and its hash stay the same.
    - A pre-quantized repository, such as `Qwen/Qwen3-VL-32B-Instruct-FP8`, loads quantized, as its configuration at the pinned commit says; `dtype` is then the dtype of the layers left unquantized.
    - `vlm.External@3` is `vlm.External@2` with the files fetched by TysirAI: the SHA-256 of the weights, the tokenizer and the chat template are in the graph, and a changed file is refused. For a decoder-only model with a text prompt, it refuses a processor that pads a batch on another side than `padding_side`, since its answers in a batch would be wrong. `tysirai.load` of a repository makes this node (Section 1.1).
3. The weights are loaded on the first call, on the device the graph was moved to. They are not part of the graph's state dict: the repository and the commit identify them. Complexity reports still count their parameters and bytes.
4. `str.WordParser` turns an answer into one word:
    - `strip`: the answer without the surrounding white space; the protocol's normalization does the rest.
    - `trim`: the answer without the surrounding white space, then without the characters of `chars` at both ends (the post-processing of the DTR study).
    - `extract`: a clean answer (item 5) as it is; else the first non-empty line; in it, the first quoted span (`"..."`, curly double quotes, `` `...` ``, `**...**`, `'...'`) if there is one, else the text after the last colon followed by a space; then without the punctuation at both ends. A single quote counts only outside a word. It fits a model that answers with a sentence around the word; `trim` fits a model that follows the prompt, and is what the models of the board use.
    - `str.WordParser@1` differs in `extract` only: it cuts an answer that is one word with a colon or quotes (`12:30` gives `30`, `ROCK'N'ROLL` gives `N`).
5. `clean` is true when the answer, without the surrounding white space, is one non-empty token without quotes or punctuation at its ends. The rate of false values over a dataset is the rate of answers that did not follow the prompt.
   `clean` does not say that the answer is complete: it is about the format of the answer, and a sentence cut in the middle can be one clean line. `vlm.External@2` gives the same answers as `@1` and `cut`, true for an answer that reached `max_new_tokens` before an end token or its stop string. A cut answer can still parse: "The person looks to be about 35", cut after the 3, gives the age 3. Publish it as the graph output `text:cut` (`"text:cut": "generate:cut"`) and the evaluator writes `"cut": true` in the record of the sample, gives the number of cut answers per dataset under `cut` in `metrics.json`, and prints it when it is not 0. The scores do not change. A high count means that `max_new_tokens` is too low for the model. A model whose generation configuration forces an end token at the limit (Florence-2) is cut whenever it reaches the limit.
6. `vlm.YesNoScore` scores a multi-label task without generation: each image is asked every question of `questions` (one conversation per pair, through the chat template), the model is run once on each conversation, and the score of a class is `sigmoid(log P(yes) - log P(no))` at the first answer token, each side summing its spellings that are one token (`Yes`, `yes`, ...). A ranking metric such as AUROC needs such a score; a generated yes or no gives only two values. `image_size` resizes each image to a square first, which bounds the image tokens of models with a dynamic resolution. The chest X-ray pack gives its questions (`tysirai.packs.cxr.vlm.yesno_questions`, prompt `cxr_yesno_v1`).
7. `vlm.QuestionPrompt` asks each image its own question (visual question answering): the user message holds the image, then the question, then the instruction on a new line when there is one. The protocol feeds the questions from a `text` media of the card ([protocols](../reference/protocols.md), Section 14). The medical VQA pack gives the instruction `medvqa_short_v1` (`Answer with one word or a short phrase.`, `tysirai.packs.medvqa.MEDVQA_SHORT_V1`) and `medvqa.AnswerParser`, which keeps the first non-empty line of the answer, trimmed; `clean` is false when the answer had more lines.
8. `vlm.ChoiceScore` scores a multiclass task without generation: `{options}` in `question` is replaced by one line per class, `A. <choice>`, in the order of `choices` (the order of the task), each image is asked that one question, and the probability of a class is the softmax over the options of `log P(letter)` at the first answer token, each letter summing its spellings that are one token (`A`, ` A`). The probabilities sum to 1 over the classes. A letter that is not one token, or two letters that share a token, are refused. Since the scores can depend on the position of an option, a model is best also scored with the options in another order; the brain pack does so for MedGemma (`scripts/brain_medgemma.py order`).
9. A score of items 6 and 8 compares the counted answers with each other only. When a model starts with another word ("The image shows...", or a reasoning token), these answers can hold one part in 10,000 of the probability, and the score still looks normal. `vlm.YesNoScore@2` and `vlm.ChoiceScore@2` give the same `probs` as `@1`, and two more outputs: `mass`, the probability of all counted spellings together at the first answer token, and `first`, the most likely first token as text. Publish them as `"answer:mass": "score:mass"` and `"answer:first": "score:first"`: the evaluator then writes both in the record of each sample, and `metrics.json` has `answer_mass` per dataset: the `median`, the share of the questions `below_half` (a mass below 0.5) and the five most frequent `first` tokens with their share. The scores do not change. The run prints a warning when the median is below 0.5; the prompt then does not fit the model, and the score rests on unlikely words. Use `@2` for a new model.

## 3. The VLMs of the STR board

The seven VLMs of the DTR study are published as `tysirai/<name>`, at `@v1` for Florence-2-large, GOT-OCR 2.0 and Qwen3-VL-2B and at `@v2` for the other four (`catalog/configs/str/vlms.yaml`, built with `scripts/str_vlms.py`): Florence-2-large, GOT-OCR 2.0, Qwen3-VL-2B, Qwen3-VL-8B, Qwen2.5-VL-7B, LLaVA-NeXT (Mistral 7B) and InternVL3-8B. Each is a graph of the three nodes with the settings of the study: the instruction "What word is written in this image? Reply with only the word, nothing else." (Florence-2: the task token `<OCR>`; GOT-OCR 2.0: the prompt of its processor), greedy decoding, at most 16 new tokens, `bfloat16` weights, batches of 16 images (4 for GOT-OCR 2.0, Qwen2.5-VL-7B, LLaVA-NeXT and InternVL3, and 2 for Qwen3-VL-8B; the `v2` of the four 7B and 8B models differs from their `v1` only by this setting, since 16 images do not fit in a 24 GB GPU: the batch sizes were measured on the largest images of the benchmark), and the parser in mode `trim`. The repositories hold no weights: their cards list the repository and commit of the VLM (`external`) with its license, and `model_type: vlm`.

`tysirai/Qwen3-VL-32B-FP8-STR` is Qwen3-VL-32B-Instruct in FP8 (`Qwen/Qwen3-VL-32B-Instruct-FP8`), with the same settings, batches of 2 images, and `device_map: auto`: its weights (about 35 GB) do not fit in one 24 GB GPU, so it runs over several (three L4 GPUs in the DTR study). It is on the board, as its eighth VLM.

## 4. The VLMs of the age protocols

Five VLMs of the STR board answer the age protocols zero-shot (`catalog/configs/age/vlms.yaml`, built with `scripts/age_vlms.py`): Qwen3-VL-2B, Qwen3-VL-8B, Qwen2.5-VL-7B, LLaVA-NeXT (Mistral 7B) and InternVL3-8B, with the repository, commit, license and batch size of their STR entry. Two are left out: GOT-OCR 2.0 takes no instruction, and Florence-2-large knows only its task tokens (asked for the age, it answers "person"; its detailed caption gives at most a range, never one number).

1. The input is the aligned face crop of the protocol prefix (`face`).
2. The prompt `age_integer_v1`: "How old is the person in this image? Reply with only one integer, the age in years, nothing else."
3. Greedy decoding, at most 8 new tokens, `bfloat16` weights.
4. The parser `age.IntegerParser@1` (role `parser`, family `integer`) reads the first integer of the answer (`3.5` gives 3). An answer without a number gives NaN: the evaluator counts it in `failures` and does not score it. The output `text:clean` marks the answers that were only an integer.
5. The fidelity set is made from 8 drawn faces (shapes, no photograph of a person).

## 5. The VLMs of the medical VQA protocols

Five VLMs of the STR board answer the medical VQA protocols `medvqa/vqa-rad@v1` and `medvqa/slake@v1` zero-shot (`catalog/configs/medvqa/vlms.yaml`, built with `scripts/medvqa_vlms.py`): Qwen3-VL-2B, Qwen3-VL-8B, Qwen2.5-VL-7B, InternVL3-8B and LLaVA-NeXT (Mistral 7B), with the repository, commit and license of their STR entry.

1. The inputs are the image as stored and its question ([protocols](../reference/protocols.md), Section 14).
2. The prompt `medvqa_short_v1`: the question, then "Answer with one word or a short phrase." (`vlm.QuestionPrompt@1`).
3. Greedy decoding, at most 32 new tokens, `bfloat16` weights, 2 conversations at once (8 for Qwen3-VL-2B), which fit a 24 GB GPU with the largest images of VQA-RAD.
4. The parser `medvqa.AnswerParser@1` keeps the first non-empty line of the answer; the protocol normalizes case, spaces and end punctuation before scoring.
5. The fidelity set is made from 8 synthetic grayscale images, each with a fixed question; the questions are stored in `inputs.json` ([fidelity](../reference/fidelity.md)).
6. Results, exact match after normalization, on the test splits (VQA-RAD: 451 questions, 251 closed and 200 open; SLAKE, English: 1061 questions, 416 closed and 645 open). One run per model, on an AMD Radeon RX 7900 XTX.

| Model | VQA-RAD | closed | open | SLAKE | closed | open |
|---|---|---|---|---|---|---|
| Qwen3-VL-2B | 0.499 | 0.725 | 0.215 | 0.486 | 0.748 | 0.318 |
| Qwen3-VL-8B | 0.508 | 0.737 | 0.220 | 0.549 | 0.762 | 0.412 |
| Qwen2.5-VL-7B | 0.539 | 0.729 | 0.300 | 0.490 | 0.733 | 0.333 |
| InternVL3-8B | 0.539 | 0.773 | 0.245 | **0.662** | **0.829** | **0.553** |
| LLaVA-NeXT (Mistral 7B) | 0.419 | 0.629 | 0.155 | 0.380 | 0.565 | 0.260 |

7. We can observe that closed questions (yes/no and other fixed choices) are answered far better than open ones by every model, and that exact match is strict for open answers: a correct answer worded differently counts as wrong. InternVL3-8B leads on SLAKE; on VQA-RAD, Qwen2.5-VL-7B and InternVL3-8B tie overall, with InternVL3-8B better on closed and Qwen2.5-VL-7B on open questions.
8. Larger VLMs. Five larger VLMs have configs too (Qwen3-VL-32B, Qwen3-VL-30B-A3B, Qwen2.5-VL-32B, InternVL3-38B and Qwen2.5-VL-72B, at the commits of their chest X-ray runs), not yet published. One run per model on an AMD Instinct MI300X, the same prompt and parser, exact match:

| Model | VQA-RAD | closed | open | SLAKE | closed | open |
|---|---|---|---|---|---|---|
| Qwen3-VL-32B | 0.550 | 0.753 | 0.295 | 0.626 | 0.796 | 0.516 |
| Qwen3-VL-30B-A3B | 0.594 | 0.837 | 0.290 | 0.620 | 0.825 | 0.488 |
| Qwen2.5-VL-32B | **0.654** | 0.853 | **0.405** | 0.599 | 0.827 | 0.453 |
| InternVL3-38B | 0.565 | 0.793 | 0.280 | 0.616 | 0.764 | 0.521 |
| Qwen2.5-VL-72B | 0.623 | 0.853 | 0.335 | 0.629 | **0.849** | 0.487 |

9. We can observe that size helps on VQA-RAD (Qwen2.5-VL-32B reaches 0.654, against 0.539 for the best small model) but less on SLAKE, where InternVL3-8B (0.662) stays ahead of every larger model. The 72B model does not beat the 32B model of the same family on VQA-RAD.

## 6. Run identity

The run identity holds the hash of the graph (see [Evaluation and runs](evaluation.md)). For a VLM, the graph holds the prompt text, the repository and commit of the model, the generation settings and the parser mode: changing any of them gives another run.

## 7. Not yet supported

1. Serving engines (vLLM, SGLang) through the `runtime` section.
2. Models that need code from their repository (`trust_remote_code`).
3. Sampling and beam search.
