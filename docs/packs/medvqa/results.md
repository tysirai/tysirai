# Medical VQA results

The five medical VQA models ([medical VQA](index.md)) on the boards `medvqa-vqa-rad` and `medvqa-slake` of the catalog ([leaderboards](../../reference/leaderboards.md)). The Space [tysirai/Medical-VQA-Leaderboard](https://huggingface.co/spaces/tysirai/Medical-VQA-Leaderboard) shows them, from the results in [tysirai/Medical-VQA-RAD-Leaderboard-results](https://huggingface.co/datasets/tysirai/Medical-VQA-RAD-Leaderboard-results) and [tysirai/Medical-VQA-SLAKE-Leaderboard-results](https://huggingface.co/datasets/tysirai/Medical-VQA-SLAKE-Leaderboard-results). The tables give snapshot `2026.1`: exact match after normalization, in percent, with its 95% bootstrap interval over the questions; the rank is the rank group: a row joins the group of the first row of that group when the paired bootstrap interval of their difference, question by question, contains 0 ([leaderboards](../../reference/leaderboards.md), Section 4). One run per model, on an NVIDIA L4, with TysirAI 0.1.4.

## 1. VQA-RAD

`medvqa/vqa-rad@v1`, the official test split: 451 questions on radiology images, 251 closed and 200 open.

| Rank | Model | Exact match (%) | 95% interval | Closed | Open | Token recall |
|---|---|---|---|---|---|---|
| 1 | Qwen2.5-VL-7B | 54.55 | 49.89 to 59.20 | 73.31 | 31.00 | 57.77 |
| 1 | InternVL3-8B | 54.10 | 49.89 to 58.31 | 77.69 | 24.50 | 59.20 |
| 1 | Qwen3-VL-8B | 50.33 | 45.90 to 54.77 | 73.71 | 21.00 | 55.06 |
| 1 | Qwen3-VL-2B | 49.89 | 45.90 to 54.55 | 72.51 | 21.50 | 53.20 |
| 2 | LLaVA-NeXT (Mistral 7B) | 41.69 | 37.03 to 45.90 | 62.55 | 15.50 | 43.50 |

## 2. SLAKE

`medvqa/slake@v1`, the English questions of the official test split: 1,061 questions on CT, MRI and X-ray images, 416 closed and 645 open.

| Rank | Model | Exact match (%) | 95% interval | Closed | Open | Token recall |
|---|---|---|---|---|---|---|
| 1 | InternVL3-8B | 66.16 | 63.34 to 68.99 | 82.93 | 55.35 | 70.07 |
| 2 | Qwen3-VL-8B | 54.95 | 51.93 to 57.78 | 76.20 | 41.24 | 60.83 |
| 3 | Qwen2.5-VL-7B | 48.92 | 45.99 to 51.84 | 72.84 | 33.49 | 51.16 |
| 3 | Qwen3-VL-2B | 48.44 | 45.62 to 51.56 | 75.00 | 31.32 | 53.95 |
| 4 | LLaVA-NeXT (Mistral 7B) | 38.08 | 35.25 to 40.90 | 56.73 | 26.05 | 41.85 |

## 3. Notes

1. The models are used zero-shot with the prompt `medvqa_short_v1`, greedy decoding and `bfloat16` weights ([VLMs](../../guides/vlm.md), Section 5, items 2 and 3). Their cards state the training data as undisclosed, so whether VQA-RAD (public since 2018) or SLAKE (since 2021) was in it is not known, and the boards do not mark an overlap.
2. We can observe that closed questions are answered far better than open ones by every model. Exact match is strict for open answers: a correct answer worded differently counts as wrong, which the token recall shows in part.
3. On VQA-RAD the first four models share one rank group: the paired difference of each with Qwen2.5-VL-7B is not significant, and only LLaVA-NeXT is significantly lower. On SLAKE, InternVL3-8B is ahead of every other model.
4. The first runs of these models, on another GPU ([VLMs](../../guides/vlm.md), Section 5, item 6), differ from the board runs by at most 3 answers of VQA-RAD and 2 of SLAKE per model, for example Qwen2.5-VL-7B 53.88 against 54.55 on VQA-RAD. Greedy decoding in `bfloat16` can change a few borderline answers from one GPU type to another; the differences are well inside the intervals. The board numbers are the reference.
5. Larger VLMs (up to 72B parameters) were run on the same protocols but are not published as models, so they have no board row; their scores are in [VLMs](../../guides/vlm.md), section 8.
