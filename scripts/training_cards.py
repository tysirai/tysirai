"""The training record of a model trained by TysirAI, on its Hugging Face page.

    python scripts/training_cards.py ORG/NAME --version V --run RUN_DIR --recipe-file PATH
                                     --commit SHA [--apply]

`RUN_DIR` is the output folder of `tysirai train` (`train.json`, `recipe.json`, `log.jsonl` and
`model/`). The script checks that the head is the version given and that the run trained it
(the SHA-256 of `model/config.json` and `model/model.safetensors` are those the manifest at
the head records), and that the log reaches the steps of the recipe. It then writes
`training.json` (the recipe as it was run, the code commit, the hardware and the final loss)
and the README generated again with its Training section, in one commit whose parent is the
head it read. The board results already in the README (`model-index`) are kept.

`--recipe-file` is the path of the recipe in the repository and `--commit` the full commit of
the code that ran it: the README links the recipe at that commit. When the recipe trains a
graph file of the repository, the git blob id that `tysirai train` recorded for it
(`graph_blob` in `train.json`) must equal the blob of that file at the commit. The record
holds no local path: the hardware is the GPU, CUDA, PyTorch and Python versions of `train.json`.

Without `--apply` the script prints the Training section and writes nothing. The record is
host metadata, outside the manifest: publishing a new version removes it, as it regenerates
the README.

The README and the record exist only on Hugging Face, so this maintainer script calls
huggingface_hub directly, as `board_cards.py` does.
Built on: tysirai.hosts.exporters.huggingface, huggingface_hub.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub import ModelCard as HubCard
from huggingface_hub.utils import EntryNotFoundError

from tysirai.hosts.exporters.huggingface import (
    README_NAME,
    TRAINING_NAME,
    TRAINING_SCHEMA,
    export_readme,
    training_section,
)
from tysirai.hosts.integrity import HOST_MANIFEST, sha256_file
from tysirai.models.cards import CARD_NAME, ModelCard

WEIGHTS = "model.safetensors"
TRAINED = ("config.json", WEIGHTS)  # the graph and the weights the run produced


def _text(repo: str, filename: str, revision: str) -> str | None:
    try:
        return Path(hf_hub_download(repo, filename, revision=revision)).read_text(encoding="utf-8")
    except EntryNotFoundError:
        return None


REPOSITORY = "tysirai/tysirai"  # the README links the recipe there


def at_commit(commit: str, path: str) -> str | None:
    """The git blob id of `path` in the public repository at `commit`, or None when it is not a
    file there (a folder, or a commit that was never pushed), as the GitHub contents API
    gives it."""
    url = f"https://api.github.com/repos/{REPOSITORY}/contents/{quote(path)}?ref={commit}"
    try:
        with urlopen(url, timeout=30) as response:
            entry = json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    if isinstance(entry, dict) and entry.get("type") == "file":
        return str(entry["sha"])
    return None


def record(run: Path, model: str, version: str, recipe_file: str, commit: str) -> dict[str, Any]:
    """The training record of the run folder `run` for `model@version`."""
    train = json.loads((run / "train.json").read_text(encoding="utf-8"))
    recipe = json.loads((run / "recipe.json").read_text(encoding="utf-8"))
    losses = []
    with (run / "log.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                losses.append(json.loads(line))
    total = train["steps"]  # the steps run: recipe.steps, or epochs times the batches
    if recipe.get("steps") not in (None, total) or not losses or losses[-1]["step"] != total:
        sys.exit(f"{run}: the log does not reach the {total} steps of the recipe")
    env = train["environment"]
    last = [x["loss"] for x in losses[-1000:]]
    return {
        "schema": TRAINING_SCHEMA,
        "model": model,
        "version": version,
        "recipe_file": recipe_file,
        "code_commit": commit,
        "recipe": recipe,
        "environment": {  # versions only; a CPU run has no GPU or CUDA
            label: str(value)
            for label, value in (
                ("GPU", env.get("gpu")),
                ("CUDA", env.get("cuda")),
                ("PyTorch", env["libraries"]["torch"]),
                ("Python", env["python"]),
            )
            if value
        },
        "loss": {"final": losses[-1]["loss"], "mean_last_1000": sum(last) / len(last)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="model repository, e.g. tysirai/CRNN-MJST-STR")
    parser.add_argument("--version", required=True, help="the version the run trained, e.g. v1")
    parser.add_argument("--run", type=Path, required=True, help="output folder of the training")
    parser.add_argument("--recipe-file", required=True, help="path of the recipe in the repo")
    parser.add_argument("--commit", required=True, help="full commit of the code that ran it")
    parser.add_argument("--apply", action="store_true", help="commit the record and the README")
    args = parser.parse_args()

    api = HfApi()
    head = str(api.model_info(args.model).sha)
    manifest = json.loads(_text(args.model, HOST_MANIFEST, head) or "{}")
    version = manifest.get("version")
    if not version:
        sys.exit(f"{args.model}: no manifest at the head {head}")
    if version != args.version:
        sys.exit(f"{args.model}: the head is {version}, not {args.version}")
    if TRAINING_NAME in manifest.get("files", {}):  # a file of the version, not a record
        sys.exit(f"{args.model}: {TRAINING_NAME} is a file of {version}; not replaced")
    for name in TRAINED:  # the same graph and weights, not only the same weights
        published = manifest.get("files", {}).get(name)
        if sha256_file(args.run / "model" / name) != published:
            sys.exit(f"{args.model}@{version}: the run's {name} is not the published one")
    card_text = _text(args.model, CARD_NAME, head)
    if card_text is None:
        sys.exit(f"{args.model}: no {CARD_NAME} at {head}")
    card = ModelCard.parse(yaml.safe_load(card_text), source=f"{args.model}@{head}")
    doc = record(args.run, args.model, version, args.recipe_file, args.commit)
    section = training_section(doc, card)  # checks the record before anything is written
    model = str(doc["recipe"].get("model", ""))
    cited = [args.recipe_file, *([model] if model.startswith("src/tysirai/") else [])]
    for path in cited:  # paths the exporter accepted; the README links them at the commit
        blob = at_commit(args.commit, path)
        if blob is None:
            sys.exit(f"{path} is not a file of {REPOSITORY} at {args.commit} (push it first)")
        if path == model:  # the graph the run read must be the file at the commit
            read = json.loads((args.run / "train.json").read_text(encoding="utf-8"))
            if read.get("graph_blob") != blob:
                sys.exit(
                    f"{path}: the run read blob {read.get('graph_blob')}, "
                    f"not the file at {args.commit} ({blob})"
                )
    old = _text(args.model, README_NAME, head)
    results = HubCard(old).data.eval_results if old else None  # the board results, kept
    readme = export_readme(card, results or None, doc)
    HubCard(readme).validate()
    if not args.apply:
        print(section)
        print(f"would write {args.model}@{version}: {TRAINING_NAME} and {README_NAME}")
        return
    api.create_commit(
        args.model,
        [
            CommitOperationAdd(TRAINING_NAME, (json.dumps(doc, indent=2) + "\n").encode("utf-8")),
            CommitOperationAdd(README_NAME, readme.encode("utf-8")),
        ],
        commit_message=f"Training record of {version}",
        parent_commit=head,  # fails if the head moved since it was read
    )
    print(f"wrote {args.model}@{version}: {TRAINING_NAME} and {README_NAME}")


if __name__ == "__main__":
    main()
