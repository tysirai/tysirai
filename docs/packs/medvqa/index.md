# Medical visual question answering

The pack `medvqa` asks a vision-language model a question about a medical image and scores its answer.

**Example.** The [medvqa folder of tysirai/examples](https://github.com/tysirai/examples/tree/main/medvqa) asks three questions about one public chest radiograph to Qwen3-VL-2B on a CPU. It installs a pinned release and opens in Colab.

## Models

Each model is the VLM blueprint ([VLMs](../../guides/vlm.md)): `vlm.QuestionPrompt@1` asks each image its own question, `vlm.External@1` generates the answer with the weights of the VLM's own repository, and `medvqa.AnswerParser@1` keeps the first non-empty line of the answer. The five models answer zero-shot with the prompt `medvqa_short_v1`:

| Model | Hub |
|---|---|
| Qwen3-VL-2B | [tysirai/Qwen3-VL-2B-MedVQA](https://huggingface.co/tysirai/Qwen3-VL-2B-MedVQA) |
| Qwen3-VL-8B | [tysirai/Qwen3-VL-8B-MedVQA](https://huggingface.co/tysirai/Qwen3-VL-8B-MedVQA) |
| Qwen2.5-VL-7B | [tysirai/Qwen2.5-VL-7B-MedVQA](https://huggingface.co/tysirai/Qwen2.5-VL-7B-MedVQA) |
| InternVL3-8B | [tysirai/InternVL3-8B-MedVQA](https://huggingface.co/tysirai/InternVL3-8B-MedVQA) |
| LLaVA-NeXT-Mistral-7B | [tysirai/LLaVA-NeXT-Mistral-7B-MedVQA](https://huggingface.co/tysirai/LLaVA-NeXT-Mistral-7B-MedVQA) |

## Datasets and protocols

| Protocol | Dataset | Questions |
|---|---|---|
| `medvqa/vqa-rad@v1` | VQA-RAD (`VQA-RAD-VQA`), the official test split | 451 (251 closed, 200 open) |
| `medvqa/slake@v1` | SLAKE (`SLAKE-VQA`), the English questions of the test split | 1,061 (416 closed, 645 open) |

The answers are scored by exact match and token recall after normalization, over all, closed and open questions ([protocols](../../reference/protocols.md), Section 14). SLAKE is read through the records reader `medvqa.slake`, which gives one row per question.

## Boards

`boards/medvqa-vqa-rad.yaml` and `boards/medvqa-slake.yaml` in the catalog rank the five models by exact match. The scores of snapshot `2026.1` are in [Medical VQA results](results.md); the Space is [tysirai/Medical-VQA-Leaderboard](https://huggingface.co/spaces/tysirai/Medical-VQA-Leaderboard). The Hub collection [TysirAI medical VQA](https://huggingface.co/collections/tysirai/tysirai-medical-vqa-6b2994c9432bf09c8ec2c391) holds the Space, the two results datasets, the five models and the cards of VQA-RAD and SLAKE (cards only: the data is not redistributed).
