"""Board results on the model cards: the `model-index` of every model of a board snapshot.

    python scripts/board_cards.py BOARD_FOLDER --snapshot 2026.2 [--repo ORG/NAME] [--apply]

`BOARD_FOLDER` is a built board (`board.json`, `results.jsonl`), the one published as the
snapshot tag `--snapshot` of its results dataset (`tysirai/<NAME>-Leaderboard-results` unless
`--repo` is given). For every row, the Hugging Face README of the model is generated again from
its card with the scores of the row (`board_results`): one result per dataset and metric and
the board average, citing the snapshot and the run. The values are never typed by hand.

Without `--apply` the script only says which READMEs would change. With it, each changed
README is committed to the head of the model repository. The tags, and so the published
versions, do not change: the README is host metadata, outside the manifest. A model whose
latest version is not the one of the board is skipped (the head README describes the latest
version), as is a snapshot tag that does not exist. Publishing a new version regenerates the
README without results; run this script again after the next board snapshot.

Every changed README is first sent to the Hub's metadata check (also without `--apply`); an
invalid `model-index` stops the script before anything is written for that model.

Built on: tysirai.hosts.exporters.huggingface, huggingface_hub.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub import ModelCard as HubCard
from huggingface_hub.utils import EntryNotFoundError

from tysirai.api import fetch
from tysirai.eval.protocol import load_protocol
from tysirai.hosts.exporters.huggingface import README_NAME, board_results, export_readme
from tysirai.models.cards import ModelCard
from tysirai.runs.store import canonical_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("board", type=Path, help="folder of the built board")
    parser.add_argument("--snapshot", required=True, help="tag of the published board")
    parser.add_argument(
        "--repo", help="results dataset (default tysirai/<NAME>-Leaderboard-results)"
    )
    parser.add_argument("--apply", action="store_true", help="commit the changed READMEs")
    args = parser.parse_args()

    board = json.loads((args.board / "board.json").read_text(encoding="utf-8"))
    text = (args.board / "results.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    name = board["spec"]["name"]
    repo = args.repo or f"tysirai/{name.upper()}-Leaderboard-results"
    protocol = load_protocol(board["protocol"]["ref"])
    if canonical_hash(protocol.model_dump(mode="json")) != board["protocol"]["sha256"]:
        sys.exit(f"the board was built with another {protocol.ref} than the installed one")
    api = HfApi()
    tags = {t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags}
    if args.snapshot not in tags:
        sys.exit(f"{repo} has no tag {args.snapshot!r}; publish the snapshot first")

    changed = skipped = 0
    for row in rows:
        model = row["model"]
        with warnings.catch_warnings():  # the latest version, on purpose
            warnings.simplefilter("ignore")
            folder, resolved = fetch(model)
        if resolved is None or resolved.version != row["version"]:
            latest = resolved.version if resolved else None
            print(f"skip {model}: the board has {row['version']}, the latest is {latest}")
            skipped += 1
            continue
        card = ModelCard.load(folder)
        results = board_results(row, protocol, board=name, repo=repo, snapshot=args.snapshot)
        readme = export_readme(card, results)
        try:
            current = Path(hf_hub_download(model, README_NAME)).read_text(encoding="utf-8")
        except EntryNotFoundError:
            current = None
        if current == readme:
            print(f"same {model}")
            continue
        HubCard(readme).validate()  # the Hub's own check of the metadata, before any write
        changed += 1
        print(f"{'write' if args.apply else 'would write'} {model}: {len(results)} results")
        if args.apply:
            api.upload_file(
                path_or_fileobj=readme.encode("utf-8"),
                path_in_repo=README_NAME,
                repo_id=model,
                commit_message=f"Results of the {name} board {args.snapshot}",
            )
    print(f"{len(rows)} models: {changed} changed, {skipped} skipped")


if __name__ == "__main__":
    main()
