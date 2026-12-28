# Medical VQA results

The five medical VQA models ([medical VQA](index.md)) on the boards `medvqa-vqa-rad` and `medvqa-slake` of the catalog ([leaderboards](../../reference/leaderboards.md)). The Space [tysirai/Medical-VQA-Leaderboard](https://huggingface.co/spaces/tysirai/Medical-VQA-Leaderboard) shows them, from the results in [tysirai/Medical-VQA-RAD-Leaderboard-results](https://huggingface.co/datasets/tysirai/Medical-VQA-RAD-Leaderboard-results) and [tysirai/Medical-VQA-SLAKE-Leaderboard-results](https://huggingface.co/datasets/tysirai/Medical-VQA-SLAKE-Leaderboard-results). The tables give snapshot `2026.2`: exact match after normalization, in percent, with its 95% bootstrap interval, which resamples whole images, since the questions on one image are not independent; the rank is the rank group, from one test over all pairs of rows ([leaderboards](../../reference/leaderboards.md), Section 4, item 13). Snapshot `2026.1` has the same runs, with intervals over the questions. One run per model, on an NVIDIA L4, with TysirAI 0.1.4.

## 1. VQA-RAD

`medvqa/vqa-rad@v1`, the official test split: 451 questions on radiology images, 251 closed and 200 open.

| Rank | Model | Exact match (%) | 95% interval | Closed | Open | Token recall |
|---|---|---|---|---|---|---|
| 1 | Qwen2.5-VL-7B | 54.55 | 48.88 to 60.26 | 73.31 | 31.00 | 57.77 |
| 1 | InternVL3-8B | 54.10 | 49.18 to 58.94 | 77.69 | 24.50 | 59.20 |
| 1 | Qwen3-VL-8B | 50.33 | 45.07 to 56.04 | 73.71 | 21.00 | 55.06 |
| 1 | Qwen3-VL-2B | 49.89 | 44.05 to 55.34 | 72.51 | 21.50 | 53.20 |
| 2 | LLaVA-NeXT (Mistral 7B) | 41.69 | 36.24 to 46.93 | 62.55 | 15.50 | 43.50 |

## 2. SLAKE

`medvqa/slake@v1`, the English questions of the official test split: 1,061 questions on CT, MRI and X-ray images, 416 closed and 645 open.

| Rank | Model | Exact match (%) | 95% interval | Closed | Open | Token recall |
|---|---|---|---|---|---|---|
| 1 | InternVL3-8B | 66.16 | 63.52 to 68.61 | 82.93 | 55.35 | 70.07 |
| 2 | Qwen3-VL-8B | 54.95 | 51.62 to 58.08 | 76.20 | 41.24 | 60.83 |
| 3 | Qwen2.5-VL-7B | 48.92 | 46.19 to 51.75 | 72.84 | 33.49 | 51.16 |
| 3 | Qwen3-VL-2B | 48.44 | 45.49 to 51.23 | 75.00 | 31.32 | 53.95 |
| 4 | LLaVA-NeXT (Mistral 7B) | 38.08 | 35.26 to 40.63 | 56.73 | 26.05 | 41.85 |

## 3. Notes

1. The models are used zero-shot with the prompt `medvqa_short_v1`, greedy decoding and `bfloat16` weights ([VLMs](../../guides/vlm.md), Section 5, items 2 and 3). Their cards state the training data as undisclosed, so whether VQA-RAD (public since 2018) or SLAKE (since 2021) was in it is not known, and the boards do not mark an overlap.
2. We can observe that closed questions are answered far better than open ones by every model. Exact match is strict for open answers: a correct answer worded differently counts as wrong, which the token recall shows in part.
3. On VQA-RAD the first four models share one rank group: only LLaVA-NeXT is significantly lower than the first model. On SLAKE, InternVL3-8B is ahead of every other model.
4. The first runs of these models, on another GPU ([VLMs](../../guides/vlm.md), Section 5, item 6), differ from the board runs by at most 3 answers of VQA-RAD and 2 of SLAKE per model, for example Qwen2.5-VL-7B 53.88 against 54.55 on VQA-RAD. Greedy decoding in `bfloat16` can change a few borderline answers from one GPU type to another; the differences are well inside the intervals. The board numbers are the reference.
5. Larger VLMs (up to 72B parameters) were run on the same protocols but are not published as models, so they have no board row; their scores are in [VLMs](../../guides/vlm.md), Section 5.
