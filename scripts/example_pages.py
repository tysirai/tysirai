"""The usage example and the Hub task of the published model pages on Hugging Face.

    python scripts/example_pages.py [ORG/NAME ...] [--outputs FOLDER] [--diff] [--apply]

Without names, every model of the organization. The script replaces two parts of a `README.md`:
the usage example (from its code block to `## Interface`), by the one that the exporter writes
today, and the `pipeline_tag` line of the header, when the page has none. Everything else, such
as the board results, the training section, the licenses and the notes, stays byte for byte, and
no model version is made. A page is skipped when its example is not one the exporter wrote for
this card, so that a text written by hand is never lost; another sample file is no difference.

`--outputs` also puts the file `FOLDER/<NAME>.md` of a model on its page: the section `### Output`,
what a run of exactly this example gave, with the version of tysirai. Without a file the section of
the page stays, as long as its example does not change.

Without `--apply` nothing is written; `--diff` prints the changed lines. Each page is one commit
whose parent is the head that was read, so that a page changed in between is not overwritten.

The README exists only on Hugging Face, so this maintainer script calls huggingface_hub directly,
as `board_cards.py` does.
Built on: tysirai.hosts.exporters.huggingface, huggingface_hub.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub import ModelCard as HubCard
from huggingface_hub.utils import EntryNotFoundError

from tysirai.hosts.exporters.huggingface import (
    HUB_TASKS,
    README_NAME,
    _example,
    keep_output,
    split_output,
    with_output,
)
from tysirai.models.cards import CARD_NAME, ModelCard

START, END = "```python\n", "## Interface\n"
SAMPLE = re.compile(r"samples-v\d+/samples/[\w./-]+|(?<=Input file: )\[[\w./-]+\]")
"""Where an example names its sample file: an earlier page can have another file or tag."""


def changed_page(text: str, card: ModelCard, output: str | None = None) -> str:
    """The page with today's example and Hub task, and with the section `output` when given. Raises
    `ValueError` when its example is not one of the exporter's for this card."""
    old, text = text, split_output(text)[0]
    header, body = re.fullmatch(r"(---\n.*?\n---\n)(.*)", text, re.DOTALL).groups()  # type: ignore[union-attr]
    before, _, rest = body.partition(START)
    example, _, after = (START + rest).partition(END)
    new = "\n".join(_example(card)) + "\n"
    call = "\n".join(_example(card, call_only=True)) + "\n"
    if example != call and SAMPLE.sub("", example) != SAMPLE.sub("", new):
        raise ValueError("its example is not the one of the exporter")
    task = HUB_TASKS.get(card.task)
    if task and not re.search(r"^pipeline_tag:", header, re.MULTILINE):
        header, count = re.subn(
            r"^tags:$", f"pipeline_tag: {task}\ntags:", header, count=1, flags=re.MULTILINE
        )
        if count != 1:
            raise ValueError("its header has no tags")
    page = header + before + new + END + after
    if output is None:
        return keep_output(page, old)
    if example != new:
        raise ValueError("its example is not today's: change it first, then run it")
    section = "\n" + output.rstrip() + "\n"
    if split_output(f"{section}\n{END}") != (f"\n{END}", section):
        raise ValueError("its output file is not one section ### Output")
    return with_output(page, section)


def _text(repo: str, filename: str, revision: str) -> str:
    # bytes: reading as text would change the line ends of the page
    return Path(hf_hub_download(repo, filename, revision=revision)).read_bytes().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("models", nargs="*", metavar="ORG/NAME")
    parser.add_argument("--outputs", type=Path, help="folder of NAME.md, the outputs to show")
    parser.add_argument("--diff", action="store_true", help="print the changed lines")
    parser.add_argument("--apply", action="store_true", help="write to Hugging Face")
    args = parser.parse_args()
    api = HfApi()
    models = args.models or sorted(m.id for m in api.list_models(author="tysirai"))
    counts = {"changed": 0, "same": 0, "skipped": 0, "failed": 0}
    for model in models:
        try:
            head = str(api.model_info(model).sha)
            try:
                data = yaml.safe_load(_text(model, CARD_NAME, head))
                old = _text(model, README_NAME, head)
                file = args.outputs and args.outputs / f"{model.split('/')[-1]}.md"
                output = file.read_text(encoding="utf-8") if file and file.is_file() else None
                new = changed_page(old, ModelCard.parse(data, source=f"{model}@{head}"), output)
            except (EntryNotFoundError, ValueError, AttributeError) as exc:
                print(f"skip {model}: {str(exc).splitlines()[0]}")
                counts["skipped"] += 1
                continue
            if new == old:
                print(f"same {model}")
                counts["same"] += 1
                continue
            if args.diff:
                lines = difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
                print("\n".join(lines))
            print(f"{'write' if args.apply else 'would write'} {model}")
            if args.apply:
                HubCard(new).validate()  # the Hub's own check of the metadata, before the write
                api.upload_file(
                    path_or_fileobj=new.encode("utf-8"),
                    path_in_repo=README_NAME,
                    repo_id=model,
                    commit_message="Output of the usage example"
                    if output
                    else "Usage example with its inputs",
                    parent_commit=head,  # fails if the head moved since it was read
                )
            counts["changed"] += 1
        except OSError as exc:  # a Hub or network error stops only its model
            print(f"failed {model}: {exc}")
            counts["failed"] += 1
    print(", ".join(f"{n} {name}" for name, n in counts.items()))
    if counts["failed"]:
        sys.exit("run the script again for the models that failed")


if __name__ == "__main__":
    main()
