"""Stage MedGemma 4B, zero-shot, for the tumor type of the brain pack (#586).

    python scripts/brain_medgemma.py stage STAGING_DIR [--device cuda] [--order 2,1,0]
    python scripts/brain_medgemma.py check STAGED_DIR [--device cuda]
    python scripts/brain_medgemma.py order PREDICTIONS PREDICTIONS_OTHER --order 2,1,0

1. `stage` writes `MedGemma-4B-ZeroShot-Brain`: a graph of one node, `vlm.ChoiceScore@1`, over
   google/medgemma-4b-it at a pinned commit (its weights stay in that repository), the fidelity
   set of 8 synthetic images and the card. `--order` writes the same model with the options in
   another order, given as the indices of `CLASSES` (`2,1,0`: reversed), as
   `MedGemma-4B-ZeroShot-Brain-order210` (not published), for `order`.
2. `check` asks the model of transformers directly (greedy `generate`, the same conversations)
   on the fidelity images and counts the answers whose letter is the class of highest
   probability of ours.
3. `order` compares two prediction files of `brain/figshare@v1` (the `predictions/Figshare.jsonl`
   of the protocol order and of the order `--order`): the balanced accuracy of each, the number
   of slices given each class and the share of slices given the same class. A large difference
   means the scores depend on the position of an option, not only its name.

The prompt is ours, fixed before any score on Figshare was seen and not tuned: the system message
of the examples of the MedGemma README and one question listing the three classes, with the class
names of the other zero-shot models of the pack.

Built on: tysirai (GraphModel, make_fidelity_set, make_card), transformers (`check`), torch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).parent))  # the other scripts, with -P or -I too

NAME = "MedGemma-4B-ZeroShot-Brain"
REPO = "google/medgemma-4b-it"
REVISION = "290cda5eeccbee130f987c4ad74a59ae6f196408"
CLASSES = ["meningioma", "glioma", "pituitary tumor"]
"""The order of the protocol: labels 0, 1, 2 are the Figshare labels 1, 2, 3."""
SYSTEM = "You are an expert radiologist."
"""The system message of the examples of the MedGemma README."""
QUESTION = (
    "What type of brain tumor does this MRI slice show?\n{options}\n"
    "Answer with the letter of the correct option only."
)
MAX_BATCH = 16
LICENSES = {
    "code": "Apache-2.0 (transformers)",
    "weights": "Health AI Developer Foundations terms of use",
    "training_data": "partly not published (public and proprietary de-identified medical data; "
    "the README of the repository)",
}
LINEAGE = {
    "paper": 'Sellergren et al., "MedGemma Technical Report", arXiv:2507.05201, 2025',
    "original_code": f"https://huggingface.co/{REPO}",
    "original_weights": f"https://huggingface.co/{REPO} (commit {REVISION})",
    "training_data": [{"dataset": "MedGemma training data", "role": "pretrain"}],
}
EXTERNAL = {"repository": REPO, "revision": REVISION, "license": LICENSES["weights"]}


def graph(classes: list[str] = CLASSES) -> dict[str, Any]:
    """The `graph/1` document; `classes` other than `CLASSES` only for `order`."""
    return {
        "schema": "graph/1",
        "task": "medical/classification/multiclass",
        "inputs": {"images": "image"},
        "nodes": {
            "score": {
                "type": "vlm.ChoiceScore@1",
                "args": {
                    "model": REPO,
                    "revision": REVISION,
                    "question": QUESTION,
                    "choices": classes,
                    "dtype": "bfloat16",
                    "system": SYSTEM,
                    "max_batch": MAX_BATCH,
                },
                "inputs": {"images": "images"},
            }
        },
        "outputs": {"cls:probs": "score:probs"},
    }


def permutation(text: str) -> list[int]:
    """`2,1,0` as `[2, 1, 0]`, checked to hold each class index once."""
    order = [int(i) for i in text.split(",")]
    if sorted(order) != list(range(len(CLASSES))):
        raise SystemExit(f"--order: each of 0 to {len(CLASSES) - 1} once, not {text!r}")
    return order


def cmd_stage(options: argparse.Namespace) -> None:
    from brain_models import FIDELITY, RESEARCH
    from cxr_models import staged, synthetic_images

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    order = permutation(options.order)
    name = NAME + ("" if order == [0, 1, 2] else "-order" + "".join(map(str, order)))
    classes = [CLASSES[i] for i in order]
    model = GraphModel(graph(classes))
    with staged(Path(options.staging) / name) as partial:
        folder = model.save_pretrained(partial)
        model = model.to(options.device).eval()
        make_fidelity_set(model, {"images": synthetic_images()}, folder / FIDELITY)
        make_card(
            folder,
            name=f"tysirai/{name}",
            version="v1",
            licenses=LICENSES,
            lineage=LINEAGE,
            fidelity={"set": FIDELITY, "tolerances": {"cls:probs": {"atol": 2e-2}}},
            model_type="vlm",
            external=[EXTERNAL],
            notes=[
                f"Zero-shot use of {REPO} (commit {REVISION[:12]}) for the tumor type of "
                "Figshare; the weights are loaded from that repository and are not copied here.",
                f"Prompt (ours): the system message '{SYSTEM}' (the examples of the MedGemma "
                "README) and the question 'What type of brain tumor does this MRI slice show?' "
                f"with the options A. {classes[0]}, B. {classes[1]}, C. {classes[2]}, and "
                "'Answer with the letter of the correct option only.'; fixed before any score "
                "on Figshare was seen. The processor of the model resizes each slice to "
                "896 x 896.",
                "The probability of a class is the softmax over the three options of the "
                "probability of its letter at the first answer token (vlm.ChoiceScore@1), with "
                "bfloat16 weights; no text is generated.",
                "Pretrained by Google on public and proprietary de-identified medical data; the "
                "README of the repository lists no brain MRI dataset, and part of the data is "
                "not published, so whether Figshare slices are among it is not known.",
                f"The fidelity outputs were produced on {options.device_name or options.device} "
                "from synthetic images; a VLM can score differently on another device or "
                "library version.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print(name, Path(options.staging) / name)


def cmd_check(options: argparse.Namespace) -> None:
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from tysirai.core.model import GraphModel

    fidelity = Path(options.staged, "fidelity")
    images = next(iter(load_file(fidelity / "inputs.safetensors").values()))
    ours = GraphModel(json.loads(Path(options.staged, "config.json").read_text("utf-8")))
    node = ours.executor.node("score")
    pictures = node._pictures(images)
    processor = AutoProcessor.from_pretrained(REPO, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        REPO, revision=REVISION, dtype=torch.bfloat16, use_safetensors=True
    ).to(options.device)
    expected = load_file(fidelity / "expected.safetensors")["cls:probs"]
    agree = 0
    for picture, probs in zip(pictures, expected, strict=True):
        chat = node._conversation(picture, node.questions[0])
        batch = processor.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(options.device)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=4, do_sample=False)
        answer = processor.decode(out[0, batch["input_ids"].shape[1] :], skip_special_tokens=True)
        letter = "ABC"[int(probs.argmax())]
        agree += answer.strip()[:1] == letter
        print(f"generated {answer.strip()!r}, highest probability {letter} {probs.tolist()}")
    print(f"{agree} of {len(pictures)} generated letters are the class of highest probability")


def cmd_order(options: argparse.Namespace) -> None:
    from sklearn.metrics import balanced_accuracy_score

    def read(path: str, order: list[int]) -> dict[str, tuple[int, int]]:
        rows = {}
        for line in Path(path).read_text("utf-8").splitlines():
            row = json.loads(line)
            probs = [0.0] * 3
            for position, label in enumerate(order):  # option `position` is class `label`
                probs[label] = row["prediction"][position]
            rows[row["sample_id"]] = (row["label"], max(range(3), key=probs.__getitem__))
        return rows

    order = permutation(options.order)
    first, second = read(options.first, [0, 1, 2]), read(options.second, order)
    if set(first) != set(second):
        raise SystemExit("the two runs are of other slices")
    ids = sorted(first)
    labels = [first[i][0] for i in ids]
    other = ", ".join(f"{'ABC'[k]}. {CLASSES[c]}" for k, c in enumerate(order))
    for name, rows in (("protocol order", first), (other, second)):
        found = [rows[i][1] for i in ids]
        counts = ", ".join(f"{CLASSES[c]} {found.count(c)}" for c in range(3))
        score = balanced_accuracy_score(labels, found)
        print(f"{name}: balanced accuracy {score:.4f}; predicted {counts}")
    same = sum(first[i][1] == second[i][1] for i in ids)
    print(f"same class for {same} of {len(ids)} slices ({same / len(ids):.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stage")
    p.add_argument("staging")
    p.add_argument("--device", default="cuda")
    p.add_argument("--device-name", help="name of the device for the card note")
    p.add_argument("--order", default="0,1,2", help="the options as indices of CLASSES")
    p = sub.add_parser("check")
    p.add_argument("staged")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("order")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--order", default="2,1,0", help="the order of the second run")
    options = parser.parse_args()
    {"stage": cmd_stage, "check": cmd_check, "order": cmd_order}[options.command](options)


if __name__ == "__main__":
    main()
