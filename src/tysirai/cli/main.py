"""Root command of the `tysirai` command line interface.

Exit codes: 0 success, 1 invalid graph or model, 2 usage error.

Built on: typer, rich.
"""

from __future__ import annotations

import json
import re
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Column, Table

from tysirai import __version__, service
from tysirai.core.schema import load_yaml
from tysirai.service import ServiceError, UsageError
from tysirai.signals import exit_on_signals

app = typer.Typer(
    name="tysirai",
    help="TysirAI: find, run, train, evaluate and compare models built as graphs.",
    no_args_is_help=True,
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},  # sub-apps inherit it
)
# No emoji codes and no automatic highlighting: printed values must appear as they are.
console = Console(emoji=False, highlight=False)
errors = Console(stderr=True, emoji=False, highlight=False)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"tysirai {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """TysirAI command line interface."""
    exit_on_signals(wait=True)
    _printable_output()


def _printable_output() -> None:
    """A path or a name that the code page of the output cannot hold no longer crashes the
    command after its work (#806): a file or a pipe gets UTF-8, as with PYTHONUTF8=1, and a
    terminal an escape such as `\\u6a21`."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding in ("utf8", "utf8sig") or not hasattr(stream, "reconfigure"):
            continue
        if stream.isatty():
            stream.reconfigure(errors="backslashreplace")
        else:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def _fail(exc: ServiceError, label: str = "error") -> NoReturn:
    """Print the error of a service function; exit with 2 for a wrong request, else 1."""
    for problem in exc.problems or [str(exc)]:
        errors.print(f"[bold red]{label}[/]: {escape(problem)}")
    raise typer.Exit(2 if isinstance(exc, UsageError) else 1) from None


def _warn(messages: list[str]) -> None:
    for message in messages:
        errors.print(f"[yellow]warning[/]: {escape(message)}")


@app.command()
def validate(
    file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Graph file (JSON or YAML).")
    ],
    migrate: Annotated[
        bool, typer.Option("--migrate", help="Print the document migrated to the current schema.")
    ] = False,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    shape: Annotated[
        list[str] | None,
        typer.Option(
            "--shape",
            help="Size of a graph input without the batch, NAME=16 or NAME=3x32x100[:dtype]; "
            "each node is then tried on these sizes. Repeatable.",
        ),
    ] = None,
) -> None:
    """Validate a graph file without loading any weights."""
    try:
        result = service.validate(file, trust_code=trust_code, shapes=_input_shapes(shape or []))
    except ServiceError as exc:
        _fail(exc)
    problems, doc = result["errors"], result["document"]
    if as_json:
        typer.echo(json.dumps({"file": str(file), "valid": not problems, "errors": problems}))
    elif problems:
        errors.print(f"[bold red]invalid[/]: {escape(str(file))}")
        for p in problems:
            errors.print(f"  - {escape(p)}")
    elif migrate and doc is not None:
        typer.echo(json.dumps(doc, indent=2))
    else:
        console.print(f"[bold green]valid[/]: {escape(str(file))}")
    raise typer.Exit(1 if problems else 0)


def _input_shapes(given: list[str]) -> dict[str, dict[str, Any]]:
    """`NAME=3x32x100[:dtype]` values of `--shape` as the `shapes` of `service.validate`."""
    shapes: dict[str, dict[str, Any]] = {}
    for item in given:
        name, _, rest = item.partition("=")
        size, _, dtype = rest.partition(":")
        try:
            dims = [int(d) for d in size.lower().split("x")]
        except ValueError:
            dims = []
        if not name or not dims:
            raise typer.BadParameter(f"{item!r}: expected NAME=16 or NAME=3x32x100[:dtype]")
        shapes[name] = {"shape": dims, **({"dtype": dtype} if dtype else {})}
    return shapes


@app.command()
def describe(
    path: Annotated[Path, typer.Argument(exists=True, help="Saved model folder or graph file.")],
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List the public inputs, outputs and parameters of a model or graph."""
    try:
        result = service.describe(path, trust_code=trust_code)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(result["slots"], indent=2))
        return
    table = Table(title=escape(result["config"]))
    for col in ("Slot", "Name", "Type", "Tag"):
        table.add_column(col)
    for s in result["slots"]:
        table.add_row(*(escape(s[k] or "") for k in ("kind", "name", "type", "semantic")))
    console.print(table)


class RenderFormat(StrEnum):
    dot = "dot"
    mermaid = "mermaid"
    png = "png"
    svg = "svg"


@app.command()
def render(
    file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Graph file (JSON or YAML).")
    ],
    fmt: Annotated[
        RenderFormat, typer.Option("--format", "-f", help="Output format.")
    ] = RenderFormat.dot,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "--out",
            "-o",
            help="Output file; text formats print to stdout if omitted.",
        ),
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
) -> None:
    """Render a graph as Graphviz DOT, Mermaid, or an image (needs graphviz)."""
    from tysirai.core.graph import GraphError
    from tysirai.core.schema import SchemaError

    try:
        result = service.render(file, fmt.value, output, trust_code=trust_code)
    except ServiceError as exc:  # an invalid graph is labelled as validate labels it
        _fail(exc, "invalid" if isinstance(exc.__cause__, (SchemaError, GraphError)) else "error")
    if result["text"] is not None:
        if output is None:
            typer.echo(result["text"], nl=False)
        return
    console.print(f"written: {escape(result['written'])}")


@app.command("search")
def search_command(
    words: Annotated[
        list[str] | None, typer.Argument(help="Words that must all appear; none lists everything.")
    ] = None,
    kind: Annotated[str | None, typer.Option(help=f"One of: {', '.join(service.KINDS)}.")] = None,
    license: Annotated[
        str | None,
        typer.Option(help="Exact license name; for a model, that of its weights."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Find models, datasets, protocols and boards in the catalogs."""
    try:
        items = service.search(" ".join(words or ()), kind, license)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(items, indent=2))
        return
    table = Table("Kind", Column("Name", overflow="fold"), "Task", "Title or board")
    for item in items:
        task = item.get("task") or ", ".join(item.get("tasks", ()))
        title = item.get("title") or item.get("board") or ""
        for p in item.get("protocols", ()):  # of a dataset, with the boards that rank on each
            on = f" (board {', '.join(p['boards'])})" if p["boards"] else ""
            title += f"\n{p['name']}: {p['label']}, {p['task']}{on}"
        table.add_row(item["kind"], escape(item["name"]), escape(task), escape(title))
    console.print(table)
    console.print(f"{len(items)} found")
    _warn(
        [
            f"{item['name']}: license not checked: {item['licenses_unknown']}"
            for item in items
            if "licenses_unknown" in item
        ]
    )


@app.command("literature")
def literature_command(
    topic: Annotated[
        str | None,
        typer.Argument(help="Topic, e.g. facial-age-estimation; without it, the topics."),
    ] = None,
    dataset: Annotated[str | None, typer.Option(help="Dataset, e.g. MORPH-II.")] = None,
    metric: Annotated[str | None, typer.Option(help="Metric, e.g. mae or cs@5.")] = None,
    year: Annotated[int | None, typer.Option(help="Year of the paper.")] = None,
    status: Annotated[
        str | None, typer.Option(help=f"One of: {', '.join(service.STATUSES)}.")
    ] = None,
    query: Annotated[str, typer.Option(help="Words that must all appear.")] = "",
    limit: Annotated[
        int, typer.Option(min=1, max=service.MAX_REPORTED, help="Most results to show.")
    ] = 50,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Show the results that papers report on a topic, copied from the papers and not run here."""
    try:
        answer = service.literature(topic, dataset, metric, year, status, query, limit)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(answer, indent=2))
        return
    if topic is None:
        topics = Table(
            Column("Topic", overflow="fold"),
            Column("Papers", justify="right"),
            Column("Values", justify="right"),
        )
        for row in answer["topics"]:
            topics.add_row(escape(row["topic"]), str(row["papers"]), str(row["values"]))
        console.print(topics)
        console.print(f"Tables: {escape(answer.get('version', 'no version'))}")
        return
    table = Table(
        "Year", "Method", "Dataset", "Metric", Column("Value", justify="right"), "Status", "Paper"
    )
    for row in answer["results"]:
        paper = answer["papers"][row["paper"]]
        table.add_row(
            str(paper["year"]), escape(str(row["method"] or "")), escape(row["dataset"]),
            escape(row["metric"]), str(row["value"]), row["status"], escape(paper["title"]),
        )  # fmt: skip
    console.print(table)
    unchecked = sum(not row["checked"] for row in answer["results"])
    console.print(
        f"{len(answer['results'])} of {answer['total']} results, {unchecked} not yet compared "
        f"with the paper by a person; tables: {escape(answer.get('version', 'no version'))}"
    )
    console.print("Values under different protocols are not comparable; --json shows them.")
    if "hint" in answer:
        hint = answer["hint"]
        message = f"no dataset {dataset} in {topic}; it has: {', '.join(hint['datasets'])}"
        if hint["topics_with_dataset"]:
            message += f"; topics with this dataset: {', '.join(hint['topics_with_dataset'])}"
        _warn([message])


models_app = typer.Typer(help="Download, rebuild and check published models.", no_args_is_help=True)
app.add_typer(models_app, name="models")


@models_app.command("get")
def models_get(
    name: Annotated[
        str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1, or an hf:// address.")
    ],
    backend: Annotated[
        str | None,
        typer.Option(
            help="Build of the model to download: torch, onnx, ... (default: the one of its card)."
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Download a model into the local cache; print its folder and resolved version."""
    try:
        result = service.models_get(name, backend=backend)
    except ServiceError as exc:
        _fail(exc)
    _warn(result.pop("warnings"))  # printed after the download, so they are not lost in its output
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    if result["name"] is not None:
        console.print(f"name: {escape(result['name'])}")
        console.print(f"host: {escape(result['host'])}")
    console.print(f"folder: {escape(result['folder'])}")


@models_app.command("save")
def models_save(
    name: Annotated[
        str, typer.Argument(help="Model name, also of transformers or timm, or an address.")
    ],
    folder: Annotated[Path, typer.Argument(help="New or empty folder.")],
    full: Annotated[
        bool,
        typer.Option(
            "--full",
            help="Put the weights into the folder, so it loads without network (default: a model "
            "of another library keeps them in its repository).",
        ),
    ] = False,
    task: Annotated[
        str | None,
        typer.Option(help="For a model of another library: classification or features."),
    ] = None,
) -> None:
    """Save a model as a TysirAI folder. A model of another library also gets a draft card."""
    try:
        result = service.models_save(name, folder, full=full, task=task)
    except ServiceError as exc:
        _fail(exc)
    _warn(result["warnings"])
    console.print(f"saved: {escape(result['name'])}")
    console.print(f"folder: {escape(result['folder'])}")


@models_app.command("rebuild")
def models_rebuild(
    name: Annotated[str, typer.Argument(help="Rebuild model name, e.g. tysirai/X-STR@v1.")],
    original: Annotated[
        list[Path],
        typer.Option(help="Original file, one per source of the card, in its order. Repeatable."),
    ],
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
) -> None:
    """Make the weights of a rebuild model from its original files, into the local cache, so
    that it loads by name."""
    try:
        out = service.models_rebuild(name, original, trust_code=trust_code)
    except ServiceError as exc:
        _fail(exc)
    console.print(f"rebuilt: {escape(out)}")


@models_app.command("check")
def models_check(
    name: Annotated[str, typer.Argument(help="Model name, an hf:// address, or a model folder.")],
    weights: Annotated[
        Path | None,
        typer.Option(help="Folder made by rebuild, for a rebuild model without weights."),
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    backend: Annotated[
        str | None,
        typer.Option(help="Build of the model: torch, onnx, ... (default: the one of its card)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Run a model on its fidelity set; exit with 1 and list the outputs that differ."""
    try:
        result = service.models_check(name, trust_code=trust_code, weights=weights, backend=backend)
    except ServiceError as exc:
        _fail(exc)
    _warn(result.pop("warnings"))
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        raise typer.Exit(0 if result["ok"] else 1)
    table = Table("Output", "Result", "Max |diff|", "Detail")
    for r in result["results"]:
        diff = "" if r["max_abs_diff"] is None else f"{r['max_abs_diff']:.3g}"
        shown = "[green]ok[/]" if r["ok"] else "[bold red]differs[/]"
        table.add_row(escape(r["name"]), shown, diff, escape(r["detail"]))
    console.print(table)
    made = result["comparison"]
    if made is None:
        told = "the card records no comparison"
    elif "not_compared" in made:
        told = f"not compared: {made['not_compared']}"
    else:
        largest = ", ".join(f"{k} {v:.3g}" for k, v in made["max_difference"].items())
        told = f"{made['original']}, {made['inputs']}, largest difference: {largest}"
    console.print(f"original code (from the card, not run again): {escape(told)}")
    if result["ok"]:
        console.print(f"{escape(result['name'])}: fidelity set passed")
        return
    failing = ", ".join(r["name"] for r in result["results"] if not r["ok"])
    errors.print(f"[bold red]fidelity check failed[/]: {escape(failing)}")
    raise typer.Exit(1)


data_app = typer.Typer(help="Find and check local copies of datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("scan")
def data_scan(
    paths: Annotated[
        list[Path] | None,
        typer.Argument(help="Folders to scan (default: data_roots of the configuration)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    verify: Annotated[
        bool,
        typer.Option(
            "--verify", help="Hash every file again, also those whose size and time are recorded."
        ),
    ] = False,
    protocol: Annotated[
        str | None,
        typer.Option(
            "--protocol",
            help="Check only the files that a protocol of one dataset needs, e.g. "
            "org/dataset/age@v2; nothing is recorded.",
        ),
    ] = None,
) -> None:
    """Recognize copies of the catalog datasets, check their files, record them locally."""
    try:
        result = service.data_scan(paths or (), verify=verify, protocol=protocol)
    except ServiceError as exc:
        _fail(exc)
    if protocol is not None:
        _show_protocol_scan(result, as_json)
        return
    copies, broken, lost = result["copies"], result["damaged"], result["lost"]
    bad = bool(broken) or bool(lost)
    if as_json:
        typer.echo(json.dumps({k: result[k] for k in ("copies", "damaged", "lost")}, indent=2))
        raise typer.Exit(1 if bad else 0)
    table = Table(
        Column("Dataset", no_wrap=True), "Folder", "Complete splits", "Missing", "Changed", "Extra"
    )
    for c in sorted(copies, key=lambda c: (c["name"], c["version"], c["variant"], c["root"])):
        changed = f"[bold red]{len(c['changed'])}[/]" if c["changed"] else "0"
        table.add_row(
            escape(f"{c['name']}@{c['version']}"),
            escape(c["root"]),
            escape(", ".join(c["splits_ok"]) or "-"),
            str(len(c["missing"])),
            changed,
            str(len(c["extra"])),
        )
    console.print(table)
    console.print(f"{len(copies)} copies found; recorded in {escape(result['registry'])}")
    for c in broken:
        for rel in c["changed"]:
            errors.print(
                f"[bold red]changed[/]: {escape(c['name'])}@{escape(c['version'])}: {escape(rel)}"
            )
    for c in lost:
        errors.print(
            f"[bold red]no longer found[/]: {escape(c['name'])}@{escape(c['version'])} in "
            f"{escape(c['root'])}; its files were removed or changed"
        )
    if bad:
        raise typer.Exit(1)


def _show_protocol_scan(result: dict[str, Any], as_json: bool) -> None:
    ready = any(c["ready"] for c in result["copies"])
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        raise typer.Exit(0 if ready else 1)
    if not result["copies"]:
        errors.print(f"no files of {escape(result['protocol'])} found")
    for c in result["copies"]:
        table = Table("Test set", "Needed", "Found", title=escape(c["root"]))
        for name, n in c["tests"].items():
            table.add_row(escape(name), str(n["needed"]), str(n["found"]))
        console.print(table)
        state = "ready" if c["ready"] else f"not ready, {len(c['missing'])} files missing"
        if c["changed"]:
            state += f"; {len(c['changed'])} files are not of the card"
        console.print(f"{escape(result['protocol'])}: {c['found']} of {c['needed']} files; {state}")
    if not ready:
        raise typer.Exit(1)


@data_app.command("overlap")
def data_overlap(
    left: Annotated[str, typer.Argument(help="DATASET:SPLIT, e.g. tysirai/IC03-STR@v1:test.")],
    right: Annotated[str, typer.Argument(help="DATASET:SPLIT to search in.")],
    out: Annotated[Path, typer.Option("--out", help="Report to write (a new JSON file).")],
    control: Annotated[
        str | None,
        typer.Option("--control", help="DATASET:SPLIT known to hold no image of RIGHT."),
    ] = None,
    max_distance: Annotated[
        int, typer.Option("--max-distance", help="Bits that a likely copy can differ in, of 64.")
    ] = 4,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Search the images of one split in another, by content; write the pairs found."""
    try:
        report = service.data_overlap(left, right, out, control, max_distance)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    table = Table("Images of", "Samples", "Closest at (bits)")
    for side in ("left", "control"):
        if side in report:
            where = f"{report[side]['dataset']}:{report[side]['split']}"
            closest = min(map(int, report["nearest"][side]), default="-")
            table.add_row(escape(where), str(report[side]["n"]), str(closest))
    console.print(table)
    for level, meaning in ((1, "the same pixels"), (2, "likely copies, to look at")):
        found = report["pairs"][str(level)]
        console.print(
            f"level {level}, {meaning}: {found['pairs']} pairs, {found['left']} left images"
        )
    console.print(f"written to {escape(report['out'])}")


@data_app.command("audit")
def data_audit(
    name: Annotated[str, typer.Argument(help="Dataset, e.g. tysirai/UTKFace@v2.")],
    others: Annotated[
        list[str] | None,
        typer.Option("--with", help="Another dataset to search for the same files; repeat it."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Report what can make results on a dataset wrong, such as test images that are in train."""
    try:
        report = service.data_audit(name, others or ())
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    sizes = ", ".join(f"{split} ({n:,})" for split, n in report["splits"].items())
    console.print(escape(f"{report['dataset']}: {sizes}"), soft_wrap=True)
    for split, why in report["absent"].items():
        console.print(escape(f"  not checked: {split}: {why}"), soft_wrap=True)
    if not report["images"]:
        console.print("  the samples have no image file, so identical ones are not searched")
    for item in report["findings"]:
        mark = "[bold red]problem[/]" if item["level"] == "problem" else "note   "
        share = f" ({item['samples'] / item['of']:.1%})" if item["of"] else ""
        count = f"{item['samples']:,} of {item['of']:,}{share}: " if item["of"] else ""
        console.print(
            f"{mark} {escape(item['where'])}: {escape(count + item['text'])}", soft_wrap=True
        )
        for sample in item["examples"]:
            console.print(f"          {escape(sample)}", soft_wrap=True)
    if not report["findings"]:
        console.print("nothing found")
    console.print(
        "Only files that are equal byte by byte are found. The same image in another size or "
        "format: tysirai data overlap",
        soft_wrap=True,
    )


@data_app.command("make")
def data_make(
    name: Annotated[str, typer.Argument(help="Dataset, e.g. tysirai/CIFAR-10@v1.")],
    source: Annotated[
        Path, typer.Option("--from", help="Folder of the official files, as downloaded.")
    ],
    out: Annotated[Path, typer.Option("--out", help="Folder to write (new).")],
    variant: Annotated[
        str | None,
        typer.Option("--variant", help="Variant to write (default: the one with a maker)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Write a dataset from its official files, when its card has a maker, and record the copy."""
    try:
        copy = service.data_make(name, source, out, variant)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(copy, indent=2))
        return
    console.print(
        f"{escape(copy['name'])}@{escape(copy['version'])} {escape(copy['variant'])}: "
        f"{escape(', '.join(copy['splits_ok']))} written to {escape(copy['root'])}"
    )


def _show_archives(result: dict[str, Any], verb: str, as_json: bool) -> None:
    """The plan or the result of a download or an extraction."""
    from tysirai.data.archives import NO_RULE

    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    console.print(f"{escape(result['dataset'])}, license: {escape(result['license'])}")
    if about := result.get("alternative"):
        same = {True: "yes", False: "no"}.get(about["same_as_official"], "unknown")
        console.print(f"[bold]Not the official files:[/] {escape(about['what'])}")
        console.print(f"  from: {escape(about['url'])}, by {escape(about['by'])}")
        console.print(f"  same as the official files: {same}")
        for key, label in (("differs", "differs"), ("license_note", "license")):
            if about[key]:
                console.print(f"  {label}: {escape(about[key])}")
    for name in result["ready"]:
        console.print(f"  {escape(name)}: already there")
    for name, item in result["todo"].items():
        count = "" if verb == "download" else f"{item['files']} files, "
        console.print(f"  {escape(name)}: {count}{item['size'] / 1e6:,.0f} MB")
    for name, why in result["skipped"].items():
        console.print(f"  {escape(name)}: left alone, {escape(why)}")
    for name in result["missing"]:
        why = f", no address; look at {result['source']}" if verb == "download" else ""
        console.print(f"  [bold red]{escape(name)}: missing[/]{escape(why)}")
    folder = escape(result["folder"])
    if not result["done"]:
        console.print(f"Nothing is written yet. Add --yes to {verb} into {folder}")
    elif NO_RULE in result["skipped"].values():
        console.print(f"[bold red]not complete:[/] {folder}")
    elif not result["missing"]:
        console.print(f"complete: {folder}")
    for name, item in result.get("alternatives", {}).items():
        console.print(
            f"  also, not official: --alternative {escape(name)} ({escape(item['what'])})"
        )


_ONLY = typer.Option(
    "--only", help="Only the archives of this name, e.g. 'wiki*'; repeat it for several."
)
_YES = typer.Option("--yes", help="Do it; without it, only the plan is shown.")


@data_app.command("init")
def data_init(
    path: Annotated[
        str,
        typer.Argument(help="Folder or file of your data, or hf://datasets/user/name."),
    ],
    name: Annotated[str | None, typer.Option(help="Name of the dataset, e.g. me/photos.")] = None,
    version: Annotated[str, typer.Option(help="Its version.")] = "v1",
    inputs: Annotated[
        str | None,
        typer.Option(help="Columns a model gets, comma-separated, when they cannot be guessed."),
    ] = None,
    task: Annotated[str, typer.Option(help="Its task, e.g. facial-age-estimation.")] = "unknown",
    to: Annotated[Path | None, typer.Option(help="Folder for the parquet files.")] = None,
    subset: Annotated[
        str | None, typer.Option(help="One subset (configuration) of a dataset of Hugging Face.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Make a dataset from your images, audio or tables: parquet files and a draft card. Your files
    stay as they are, and nothing is sent anywhere."""
    try:
        made = service.data_init(
            path, name, version=version, inputs=_listed(inputs), task=task, to=to, subset=subset
        )
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(made, indent=2))
        return
    splits = ", ".join(f"{split} ({size:,})" for split, size in made["splits"].items())
    labels = ", ".join(f"{label} ({kind})" for label, kind in made["labels"].items())
    for line in (
        f"{made['dataset']}: {splits}", f"inputs: {', '.join(made['inputs'])}", f"labels: {labels}",
        f"a draft card, check the labels and the license: {made['card']}",
    ):  # fmt: skip
        console.print(line, markup=False, soft_wrap=True)


def _listed(text: str | None) -> list[str]:
    return [part.strip() for part in (text or "").split(",") if part.strip()]


@data_app.command("folds")
def data_folds(
    dataset: Annotated[str, typer.Argument(help="Dataset, e.g. me/photos@v1.")],
    name: Annotated[str, typer.Option(help="Name of the folds, e.g. age/my-5fold@v1.")],
    kind: Annotated[str, typer.Option(help="kfold, holdout or leave_one_out.")] = "kfold",
    folds: Annotated[int | None, typer.Option(help="kfold: the number of folds, or 5.")] = None,
    test: Annotated[float | None, typer.Option(help="holdout: share of the test part.")] = None,
    repeats: Annotated[int, typer.Option(help="Divide again this many times.")] = 1,
    group: Annotated[
        str | None, typer.Option(help="Label whose samples stay together, e.g. patient.")
    ] = None,
    stratify: Annotated[
        str | None, typer.Option(help="Label with similar shares in every fold.")
    ] = None,
    val: Annotated[
        float | None, typer.Option(help="Share of the training samples for validation.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the draw.")] = 0,
    split: Annotated[str | None, typer.Option(help="Split to divide, when it has several.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Divide a dataset for cross-validation and save which sample is in which fold, for
    protocols."""
    try:
        made = service.data_folds(
            dataset, name, kind=kind, folds=folds, test=test, repeats=repeats, group=group,
            stratify=stratify, val=val, seed=seed, split=split,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(made, indent=2))
        return
    parts = list(made["folds"][0])
    table = Table("Fold", *parts)
    for i, sizes in enumerate(made["folds"]):
        table.add_row(str(i), *(f"{sizes[part]:,}" for part in parts))
    console.print(table)
    console.print(f"saved as {made['benchmark']}", markup=False)


@data_app.command("publish")
def data_publish(
    dataset: Annotated[str, typer.Argument(help="Dataset, e.g. me/photos@v1.")],
    files: Annotated[
        bool, typer.Option("--files", help="The data files too, not only the card.")
    ] = False,
    public: Annotated[
        bool, typer.Option("--public", help="Everybody can read it; without this it is private.")
    ] = False,
    to: Annotated[
        Path | None, typer.Option(help="A folder in place of Hugging Face, e.g. a shared disk.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Publish the card of a dataset, its protocols and its folds to Hugging Face, with your login
    (`hf auth login`), or to a folder."""
    try:
        made = service.data_publish(dataset, public=public, files=files, to=to)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(made, indent=2))
        return
    what = "the card and the files" if files else "the card, without the files"
    console.print(f"{what}: {made['address']}", markup=False, soft_wrap=True)


@data_app.command("download")
def data_download(
    name: Annotated[
        str, typer.Argument(help="Dataset, e.g. tysirai/UTKFace@v2, or file://CARD_FOLDER.")
    ],
    to: Annotated[Path, typer.Option("--to", help="Folder for the archives.")],
    alternative: Annotated[
        str | None,
        typer.Option(
            "--alternative", help="Data of the card from somebody other than the authors, by name."
        ),
    ] = None,
    only: Annotated[list[str] | None, _ONLY] = None,
    yes: Annotated[bool, _YES] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Download the archives of a dataset from the addresses of its card, and check them."""
    try:
        result = service.data_download(name, to, yes, alternative, only or ())
    except ServiceError as exc:
        _fail(exc)
    _show_archives(result, "download", as_json)


@data_app.command("extract")
def data_extract(
    name: Annotated[
        str, typer.Argument(help="Dataset, e.g. tysirai/UTKFace@v2, or file://CARD_FOLDER.")
    ],
    source: Annotated[Path, typer.Option("--from", help="Folder of the archives.")],
    to: Annotated[
        Path | None, typer.Option("--to", help="Folder to write into (default: that of --from).")
    ] = None,
    alternative: Annotated[
        str | None,
        typer.Option("--alternative", help="The archives of an alternative of the card."),
    ] = None,
    only: Annotated[list[str] | None, _ONLY] = None,
    yes: Annotated[bool, _YES] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Extract the archives of a dataset into the folder tree of its card; replace nothing."""
    try:
        result = service.data_extract(name, source, to, yes, alternative, only or ())
    except ServiceError as exc:
        _fail(exc)
    _show_archives(result, "extract", as_json)
    if result["missing"]:
        raise typer.Exit(1)


@data_app.command("list")
def data_list(
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List the datasets of the catalogs, their terms, and the splits available locally."""
    try:
        rows = service.data_list()
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    table = Table(Column("Dataset", no_wrap=True), "Splits", "Terms", "Local splits")
    for row in rows:
        splits = ", ".join(f"{k} ({v})" for k, v in row["splits"].items())
        table.add_row(
            escape(row["name"]),
            escape(splits),
            escape(row["license"]),
            escape(", ".join(row["local"]) or "-"),
        )
    console.print(table)


@data_app.command("prepare")
def data_prepare(
    name: Annotated[str, typer.Argument(help="Dataset, e.g. tysirai/UTKFace@v2.")],
    field: Annotated[
        str, typer.Option("--field", help="A field made from another one, e.g. face.")
    ],
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    batch_size: Annotated[int, typer.Option(help="Samples per batch.")] = 64,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Make a field of a dataset once, for every sample, and keep it for later runs."""
    try:
        done = service.data_prepare(
            name, field, device=device, batch_size=batch_size,
            progress=lambda line: errors.print(escape(line), soft_wrap=True),
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(done, indent=2))
        return
    what = f"{done['dataset']} {done['field']}, from {done['from']} by {done['by']}"
    console.print(escape(what), soft_wrap=True)
    console.print(f"  {done['samples']:,} samples, {done['made']:,} made now")
    if done["not_found"]:
        console.print(f"  {done['not_found']:,} samples where the model found nothing")
    if done["left_out"]:
        console.print(f"  {done['left_out']:,} samples have no {escape(done['from'])}")
    for folder in done["folders"]:
        console.print(f"  {escape(folder)}", soft_wrap=True)


@data_app.command("show")
def data_show(
    name: Annotated[str, typer.Argument(help="Dataset, e.g. tysirai/UTKFace@v2.")],
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Show one dataset: its fields, splits and protocols, and what is on this computer."""
    try:
        about = service.data_show(name)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(about, indent=2))
        return

    def section(title: str, rows: list[tuple[str, str]]) -> None:
        if rows:
            console.print(f"\n[bold]{title}[/]")
            width = max(len(left) for left, _ in rows)
            for left, right in rows:
                line = f"  {left.ljust(width)}  {right}".rstrip()
                console.print(escape(line), soft_wrap=True)

    def origin(field: dict[str, Any]) -> str:
        kind, _, source = field["from"].partition(" ")
        if kind == "field":
            return f"made from {source} by {field['by']}"
        if kind == "alternative":
            return (
                f"{field['type']}, not from the authors ({source}), "
                f"for {field['samples']:,} samples"
            )
        return field["type"] + (", sensitive" if field.get("sensitive") else "")

    console.print(f"[bold]{escape(about['name'])}[/]  {escape(about['title'])}", soft_wrap=True)
    if about["status"] != "active":
        console.print(f"[bold red]{escape(about['status'])}[/]")
    console.print(f"license: {escape(about['license'])}", soft_wrap=True)
    section("Fields", [(f["name"], origin(f)) for f in about["fields"]])
    section("Splits", [(k, f"{size:,} samples") for k, size in about["splits"].items()])
    section("Protocols", [(p["name"], "draft" if p["draft"] else "") for p in about["protocols"]])
    copies = []
    for copy in about["copies"]:
        bad = [f"{copy[k]} {k}" for k in ("missing", "changed") if copy[k]]
        state = ", ".join(bad) or "complete"
        copies.append((copy["variant"], f"{copy['root']}  {state if copy['there'] else 'gone'}"))
    section("On this computer, at the last scan", copies or [("nothing", "")])
    if about["absent"]:
        console.print(f"  splits without a copy: {escape(', '.join(about['absent']))}")
        console.print(f"  official page: {escape(about['source'])}", soft_wrap=True)
    for command in about["get"]:
        console.print(f"  to get it: {escape(command)}", soft_wrap=True)


def _overrides(set_args: list[str] | None) -> dict[str, Any]:
    """`--set NODE.ARG=VALUE` options as `{"node.arg": value}`; the value is read as JSON when
    it parses (true, 3, [1, 2]), else as text."""
    overrides: dict[str, Any] = {}
    for item in set_args or []:
        key, sep, text = item.partition("=")
        node, _, arg = key.partition(".")
        if not sep or not node or not arg:
            errors.print(f"[bold red]error[/]: --set {escape(item)}: expected NODE.ARG=VALUE")
            raise typer.Exit(2)
        try:
            overrides[key] = json.loads(text)
        except json.JSONDecodeError:
            overrides[key] = text
    return overrides


def _shard(shard: str | None) -> tuple[int, int] | None:
    """`--shard I/N` as `(I, N)`."""
    if shard is None:
        return None
    given = re.fullmatch(r"([0-9]+)/([0-9]+)", shard)  # ASCII digits: int() takes them all
    if given is None:
        errors.print(f"[bold red]error[/]: --shard {escape(shard)}: expected I/N, e.g. 2/4")
        raise typer.Exit(2)
    return int(given[1]), int(given[2])


def _classes(given: str | None) -> dict[str, str | int] | str | None:
    """`--classes FILE.yaml|same-order`: the mapping in the file, or the word."""
    from tysirai.eval.classes import SAME_ORDER

    if given is None or given == SAME_ORDER:
        return given
    import yaml

    try:
        found = load_yaml(Path(given).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        errors.print(f"[bold red]error[/]: --classes {escape(given)}: {escape(str(exc))}")
        raise typer.Exit(2) from None
    if not isinstance(found, dict) or not all(
        isinstance(k, str) and isinstance(v, str | int) and not isinstance(v, bool)
        for k, v in found.items()
    ):
        errors.print(
            f"[bold red]error[/]: --classes {escape(given)}: expected `class of the protocol: "
            "name or number of the class of the model` lines"
        )
        raise typer.Exit(2)
    return found


@app.command("evaluate")
def evaluate_command(
    name: Annotated[str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1.")],
    protocol: Annotated[str, typer.Option(help="Protocol, e.g. str/benchmark@v1.")],
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    batch_size: Annotated[int, typer.Option(help="Samples per batch.")] = 64,
    limit: Annotated[
        int | None, typer.Option(help="Only the first N samples of each dataset.")
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    datasets: Annotated[
        str | None,
        typer.Option(help="Only these datasets of the protocol, comma-separated, e.g. SVT,IC13."),
    ] = None,
    set_args: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Change a node argument: NODE.ARG=VALUE, the value read as JSON when it parses "
            "(true, 3, [1, 2]), else as text. Repeatable.",
        ),
    ] = None,
    shard: Annotated[
        str | None,
        typer.Option(
            help="Make shard I of N of the run, e.g. 2/4 (one per GPU); the shard that finishes "
            "last completes the run."
        ),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option(help="Build of the model: torch, onnx, ... (default: the one of its card)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    allow_withdrawn: Annotated[
        bool,
        typer.Option("--allow-withdrawn", help="Read a dataset that its card marks withdrawn."),
    ] = False,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Only check that the evaluation can run, with one batch in a temporary folder; "
            "nothing is downloaded, and no run is written.",
        ),
    ] = False,
    samples: Annotated[
        Path | None,
        typer.Option(
            help="Generation protocols: the folder of the samples, kept after the run. Those made "
            "by `tysirai sample` with the settings of the protocol are scored."
        ),
    ] = None,
    corruptions: Annotated[
        str | None,
        typer.Option(
            help="Also score the model on changed images (noise, blur, JPEG, less contrast, less "
            "light): a set, e.g. corruptions/basic@v1. One pass per change and level."
        ),
    ] = None,
    task: Annotated[
        str | None,
        typer.Option(
            help="For a model of another library that can do more than one thing: classification "
            "or features (default: what its settings say)."
        ),
    ] = None,
    classes: Annotated[
        str | None,
        typer.Option(
            metavar="FILE.yaml|same-order",
            help="For a model of another library: a file with the class of the model (its name or "
            "number) for each class of the protocol whose name differs, or same-order for a model "
            "without names whose classes have the order of the protocol.",
        ),
    ] = None,
) -> None:
    """Evaluate a model on a protocol; the run is written to the run store (or reused)."""
    say = None if as_json else (lambda message: console.print(escape(message)))
    overrides = _overrides(set_args)
    part = _shard(shard)
    names = [d.strip() for d in datasets.split(",") if d.strip()] if datasets else None
    given = _classes(classes)
    try:
        targets = service.protocol_names(protocol)  # one for each label of a protocol file
        if check:  # the same for every shard
            checks = [
                found
                for one in targets
                for found in service.check_evaluation(
                    name, one, device=device, batch_size=batch_size, limit=limit,
                    trust_code=trust_code, datasets=names, overrides=overrides or None,
                    allow_withdrawn=allow_withdrawn, backend=backend, task=task, classes=given,
                    corruptions=corruptions,
                )
            ]  # fmt: skip
            _print_checks(checks, as_json)
        results = [
            service.evaluate(
                name, one, device=device, batch_size=batch_size, limit=limit,
                trust_code=trust_code, progress=say,
                datasets=names, overrides=overrides or None, shard=part,
                allow_withdrawn=allow_withdrawn, samples=samples, backend=backend, task=task,
                corruptions=corruptions,
                classes=given,
            )
            for one in targets
        ]  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        shown = [
            {"id": r["id"], "reused": r["reused"], **r["metrics"]}
            if r["complete"]
            else {"shard": shard, "complete": False}  # a shard, the run not complete yet
            for r in results
        ]
        typer.echo(json.dumps(shown[0] if len(shown) == 1 else shown, indent=2))
        return
    for one, result in zip(targets, results, strict=True):
        if result["complete"]:
            if len(targets) > 1:
                console.print(escape(one), soft_wrap=True)
            _show_scores(result)


def _score(metric: str, value: float | None) -> str:
    """The value of a metric as the tables show it."""
    from tysirai.eval.metrics.card import cards_named

    if value is None:
        return "-"
    # the deviation over the folds (`accuracy_std`) has the unit of its metric
    cards = cards_named(metric) or cards_named(metric.removesuffix("_std"))
    if {c.unit for c in cards} == {"share"}:  # a name of two units: as it is
        return f"{100 * value:.2f}"  # shares shown as percentages
    return f"{value:.3f}"  # years, pixels and scores as they are


def _head(metric: str, title: str) -> str:
    """The title of the column of a metric, with the symbol of its physical unit."""
    from tysirai.eval.metrics.card import unit_symbol

    unit = unit_symbol(metric) or unit_symbol(metric.removesuffix("_std"))
    return f"{title} ({unit})" if unit else title


def _show_scores(result: dict[str, Any]) -> None:
    titles = {"word_accuracy": "Word accuracy", "one_minus_ned": "1 - NED", "mae": "MAE"}
    titles |= {"epsilon_error": "Epsilon-error", "class_accuracy": "Accuracy", "one_off": "One-off"}
    averages = result["metrics"]["averages"]
    shown = sorted(
        {m for v in averages.values() for m in v if not m.endswith("_weighted")},
        key=lambda m: (list(titles).index(m) if m in titles else len(titles), m),
    )

    table = Table("Group", *(_head(m, titles.get(m, m.upper())) for m in shown))
    for group, values in averages.items():
        table.add_row(escape(group), *(_score(m, values[m]) if m in values else "" for m in shown))
    console.print(table)
    if "corruptions" in result["metrics"]:
        from tysirai.eval.corruptions import table as corruption_table

        for line in corruption_table(result["metrics"]):
            console.print(escape(line), soft_wrap=True)
    reused = " (reused)" if result["reused"] else ""
    console.print(f"run {result['id']}{reused}: {escape(result['path'])}")


@app.command("evaluate-suite")
def evaluate_suite_command(
    name: Annotated[str, typer.Argument(help="Model name, see `tysirai describe`.")],
    suite: Annotated[str, typer.Argument(help="Suite, e.g. face/age@v1, or its YAML file.")],
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    batch_size: Annotated[int, typer.Option(help="Samples per batch.")] = 64,
    limit: Annotated[
        int | None, typer.Option(help="Only the first N samples of each dataset.")
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Evaluate a model on every protocol of a suite and average the scores; each protocol gives a
    run of its own, and one that exists is used again."""
    say = None if as_json else (lambda message: console.print(escape(message)))
    try:
        made = service.evaluate_suite(
            name, suite, device=device, batch_size=batch_size, limit=limit,
            trust_code=trust_code, progress=say,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(made, indent=2))
        return
    metrics = list(made["average"])
    table = Table("Protocol", *(_head(m, m) for m in metrics), "Run")
    for protocol, scores in made["scores"].items():
        shown = [_score(m, scores[m]) for m in metrics]
        table.add_row(escape(protocol), *shown, made["runs"][protocol])
    table.add_row("average", *(_score(m, v) for m, v in made["average"].items()), "")
    console.print(table)


@app.command("evaluate-checkpoints")
def evaluate_checkpoints_command(
    out: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="Folder of a training (--out).")
    ],
    protocol: Annotated[str, typer.Option(help="Protocol on a validation split.")],
    every: Annotated[int, typer.Option(help="Every Nth checkpoint; the last one always.")] = 1,
    allow_test: Annotated[
        bool,
        typer.Option("--allow-test", help="Allow splits that may be test samples; recorded."),
    ] = False,
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    batch_size: Annotated[int, typer.Option(help="Samples per batch.")] = 64,
    limit: Annotated[
        int | None, typer.Option(help="Only the first N samples of each dataset.")
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Evaluate the checkpoints of a training on a protocol, one row per checkpoint; the runs go
    to the run store, so a second call evaluates only the new ones."""
    try:
        rows = service.evaluate_checkpoints(
            out, protocol, every=every, allow_test=allow_test, device=device,
            batch_size=batch_size, limit=limit, trust_code=trust_code,
            progress=None if as_json else lambda m: errors.print(escape(m)),
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    names = list(rows[0]["averages"] or rows[0]["datasets"])
    table = Table("Step", *(f"{escape(n)}: {rows[0]['metric']}" for n in names), "Run")
    for row in rows:
        found = row["averages"] or row["datasets"]
        shown = ["-" if found[n] is None else f"{found[n]:.4f}" for n in names]
        table.add_row(str(row["step"]), *shown, row["run"])
    console.print(table)


@app.command("sample")
def sample_command(
    name: Annotated[str, typer.Argument(help="Generative model, e.g. file://runs/flow/model.")],
    out: Annotated[Path, typer.Option("--out", help="Folder of the samples.")],
    n: Annotated[int, typer.Option("--n", "-n", help="Samples to draw.")],
    first_seed: Annotated[int, typer.Option(help="Seed of the first sample; one per sample.")] = 0,
    solver: Annotated[
        str | None,
        typer.Option(help="euler (flow_matching) or ancestral (ddpm); default: the one that fits."),
    ] = None,
    steps: Annotated[int, typer.Option(help="Steps of the solver.")] = 50,
    batch_size: Annotated[int, typer.Option(help="Samples per batch, at most 128.")] = 64,
    precision: Annotated[
        str, typer.Option(help="Precision of the network: no (as the weights), fp16 or bf16.")
    ] = "no",
    condition: Annotated[
        list[str] | None,
        typer.Option(
            help="Class of the samples, by the graph input that takes it, e.g. y=7; with y=0,1,2 "
            "the samples take them in turn. Repeatable."
        ),
    ] = None,
    guidance: Annotated[
        float,
        typer.Option(help="How strongly the samples follow the class; 1 is without guidance."),
    ] = 1.0,
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Keep the finished parts.")] = False,
    shard: Annotated[
        str | None,
        typer.Option(help="Draw shard I of N, e.g. 2/4 (one per GPU), into the same folder."),
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    backend: Annotated[
        str | None,
        typer.Option(help="Build of the model: torch, onnx, ... (default: the one of its card)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Draw samples from a generative model, one seed per sample."""
    say = None if as_json else (lambda message: console.print(escape(message)))
    form = "NAME=CLASS, with whole numbers, e.g. y=7 or y=0,1,2"
    classes = {}
    for key, text in _pairs(condition, "--condition", form).items():
        if re.fullmatch(r"-?[0-9]+(,-?[0-9]+)*", text) is None:
            errors.print(f"[bold red]error[/]: --condition {escape(key)}={escape(text)}: "
                         f"expected {form}", soft_wrap=True)  # fmt: skip
            raise typer.Exit(2)
        classes[key] = [int(v) for v in text.split(",")]
    try:
        result = service.sample(
            name, out, n=n, first_seed=first_seed, solver=solver, steps=steps,
            batch_size=batch_size, device=device, resume=resume, shard=_shard(shard),
            trust_code=trust_code, progress=say, precision=precision, backend=backend,
            condition=classes, guidance=guidance,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    console.print(f"{result['done']} of {result['parts']} parts in {escape(result['path'])}")


@app.command("benchmark-latency")
def benchmark_latency_command(
    name: Annotated[str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1.")],
    protocol: Annotated[str, typer.Option(help="Protocol of the dataset.")] = "str/benchmark@v1",
    dataset: Annotated[
        str | None, typer.Option(help="Dataset of the protocol (default: its first).")
    ] = None,
    n: Annotated[int, typer.Option("-n", help="Images timed.")] = 200,
    warmup: Annotated[int, typer.Option(help="Images run before timing.")] = 10,
    repeats: Annotated[int, typer.Option(help="Timed passes over the images.")] = 2,
    batch_size: Annotated[int, typer.Option(help="Images per call.")] = 1,
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
) -> None:
    """Time a model on a text or image classification protocol; print its latency, throughput
    and peak memory as JSON."""
    try:
        result = service.benchmark_latency(
            name, protocol, dataset, n=n, warmup=warmup, repeats=repeats,
            batch_size=batch_size, device=device, trust_code=trust_code,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    typer.echo(json.dumps(result, indent=2))


@app.command("export")
def export_command(
    name: Annotated[str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1.")],
    to: Annotated[
        str, typer.Option("--to", help="Format: onnx, tflite or layers (layers.json).")
    ] = "onnx",
    out: Annotated[
        Path | None, typer.Option("--out", help="Empty folder (default <name>-<version>-<format>).")
    ] = None,
    start: Annotated[
        str | None, typer.Option(help="Value the network reads (node:port), if not found.")
    ] = None,
    end: Annotated[
        list[str] | None, typer.Option(help="Value the network gives (node:port); repeatable.")
    ] = None,
    atol: Annotated[float, typer.Option(help="Least atol on floating-point outputs.")] = 1e-4,
    rtol: Annotated[float, typer.Option(help="Least rtol on floating-point outputs.")] = 1e-4,
    precision: Annotated[
        str, typer.Option(help="float32, or for ONNX fp16 or int8, whose outputs differ.")
    ] = "float32",
    calibrate: Annotated[
        str | None,
        typer.Option(help="For int8: dataset@version:split to measure ranges on, not a test."),
    ] = None,
    samples: Annotated[int, typer.Option(help="Samples drawn from --calibrate.")] = 500,
    seed: Annotated[int, typer.Option(help="Seed of that draw.")] = 0,
    blocks: Annotated[
        bool, typer.Option("--blocks", help="For layers: also the outputs after each block.")
    ] = False,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the manifest as JSON.")] = False,
) -> None:
    """Export the network of a model (ONNX, TensorFlow Lite, list of layers), checked on its
    fidelity set."""
    say = None if as_json else (lambda message: console.print(escape(message)))
    try:
        result = service.export(
            name, out, to=to, start=start, ends=end or (), atol=atol, rtol=rtol,
            precision=precision, calibrate=calibrate, samples=samples, seed=seed, blocks=blocks,
            trust_code=trust_code, progress=say,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    manifest = result["manifest"]
    if as_json:
        typer.echo(json.dumps(manifest, indent=2))
        return
    check, python = manifest["check"], manifest["python"]
    diffs = ", ".join(f"{k} {v:.3g}" for k, v in check["max_abs_diff"].items())
    if check["equal"]:
        console.print(f"same outputs on the {check['samples']} samples of the fidelity set")
        for key in check.get("differ", ()):  # the text or the class hides it
            console.print(
                f"[yellow]warning:[/yellow] {escape(key)} of the network differs by up to "
                f"{check['max_abs_diff'][key]:.3g}, more than the tolerance"
            )
    else:
        differ = ", ".join(r["name"] for r in check["outputs"] if not r["ok"])
        console.print(
            f"{escape(differ)} differ on the {check['samples']} samples of the fidelity set, as "
            f"{precision} may: measure the score with tysirai evaluate"
        )
    console.print(f"network outputs, max |diff|: {escape(diffs)}")
    if network := manifest.get("network"):
        console.print(f"in the file: {network[0]} to {network[-1]}")
    for one in manifest.get("weights_of", ()):
        console.print(
            f"weights of {one['node']}: a copy of {one['repository']}@{one['commit'][:8]}, license "
            f"{escape(str(one['license'] or 'not known'))}, which also holds for this file"
        )
    console.print(f"left in Python: before {python['before']}, after {python['after']}")
    console.print(f"written: {escape(result['file'])}")


@app.command("train")
def train_command(
    recipe: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Recipe file.")],
    out: Annotated[Path, typer.Option("--out", help="Folder of the run.")],
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue from the last checkpoint in --out.")
    ] = False,
    stop_after: Annotated[
        int | None,
        typer.Option(help="Stop after this many more steps, with a checkpoint."),
    ] = None,
    device: Annotated[
        str | None, typer.Option(help="cpu, or the default GPU when set to None.")
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    seed: Annotated[
        int | None, typer.Option(help="The seed of a pairs/1 recipe (its triplets file too).")
    ] = None,
    track: Annotated[
        str | None,
        typer.Option(
            help="mlflow: also log the curves to MLflow (MLFLOW_TRACKING_URI, or its local "
            "default; the mlflow extra)."
        ),
    ] = None,
    workers: Annotated[
        int,
        typer.Option(
            min=0,
            help="Processes that read and augment the images ahead, for each GPU; 0: one thread. "
            "The result is the same.",
        ),
    ] = 0,
    allow_withdrawn: Annotated[
        bool,
        typer.Option("--allow-withdrawn", help="Read a dataset that its card marks withdrawn."),
    ] = False,
    fields: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="FIELD=VALUE: set a field of a recipe/1 recipe by its dotted name "
            "(optimizer.lr=0.001); the value is read as JSON, else as YAML. Repeatable.",
        ),
    ] = None,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Only check that the training can run, with one batch in a temporary folder; "
            "nothing is downloaded, and no output is written.",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="With --check: as JSON.")] = False,
) -> None:
    """Train the model of a recipe (needs the train extra); the model is written to OUT/model."""
    if as_json and not check:
        _fail(service.UsageError("--json shows the result of --check"))
    try:
        if check:
            checks = service.check_training(
                recipe, out, resume=resume, device=device, trust_code=trust_code,
                allow_withdrawn=allow_withdrawn, overrides=_fields(fields or []),
            )  # fmt: skip
            _print_checks(checks, as_json)
        folder = service.train(
            recipe, out, resume=resume, device=device, stop_after=stop_after,
            trust_code=trust_code, progress=lambda m: errors.print(escape(m)), seed=seed,
            track=track, workers=workers, allow_withdrawn=allow_withdrawn,
            overrides=_fields(fields or []),
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if _main_process():
        typer.echo(folder)


def _fields(given: list[str]) -> dict[str, Any]:
    """`FIELD=VALUE` options as a mapping, each value read as JSON, else as YAML (PyYAML reads
    `1e-05` as a text, JSON as a number: #809)."""
    import json

    import yaml

    out: dict[str, Any] = {}
    for item in given:
        key, sep, value = item.partition("=")
        if not sep or not key:
            _fail(service.UsageError(f"--set {item!r}: expected FIELD=VALUE"))
        try:
            out[key] = json.loads(value)
            continue
        except ValueError:
            pass
        try:
            out[key] = load_yaml(value)
        except yaml.YAMLError as exc:
            _fail(service.UsageError(f"--set {item!r}: the value is not YAML ({exc})"))
    return out


@app.command("sweep")
def sweep_command(
    out: Annotated[Path, typer.Option("--out", help="Folder of the sweep.")],
    file: Annotated[
        Path | None,
        typer.Argument(
            exists=True, dir_okay=False, help="Sweep file (sweep/1); not needed with --show."
        ),
    ] = None,
    device: Annotated[
        list[str] | None,
        typer.Option(help="A device for one run at a time (cuda:0); repeat it to run several."),
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    show: Annotated[
        bool, typer.Option("--show", help="Print the last result in --out again; train nothing.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Train every configuration of a sweep file (a recipe and values of its fields) and rank
    them by the score of `select`; a complete configuration is skipped, so the same command
    continues a stopped sweep."""
    from tysirai.train.sweep import ranking_lines

    try:
        summary = service.sweep(
            file, out, devices=device, trust_code=trust_code,
            progress=lambda m: errors.print(escape(m)), show=show,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if json_out:
        typer.echo(json.dumps(summary, indent=2))
        return
    rows = summary["configurations"]
    for row in rows:
        values = ", ".join(f"{k}={v}" for k, v in row["values"].items())
        typer.echo(f"{row['name']}  {row['status']:<8} {values}")
    failed = sum(r["status"] == "failed" for r in rows)
    typer.echo(f"{len(rows) - failed} of {len(rows)} configurations complete; {out / 'sweep.json'}")
    for line in ranking_lines(summary):
        typer.echo(line)
    if failed:
        raise typer.Exit(1)


def _main_process() -> bool:
    """False in the other processes of `accelerate launch`: each runs the whole command, and
    only one prints its result."""
    import importlib.util

    if importlib.util.find_spec("accelerate") is None:
        return True
    from accelerate.state import PartialState

    return bool(PartialState().is_main_process)


def _pairs(items: list[str] | None, option: str, form: str) -> dict[str, str]:
    """`NAME=VALUE` options as a dict; exit with code 2 on a malformed one."""
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            errors.print(f"[bold red]error[/]: {option} {escape(item)}: expected {form}")
            raise typer.Exit(2)
        out[name] = value
    return out


@app.command("run")
def run_command(
    pipeline: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Pipeline file (JSON or YAML).")
    ],
    stream: Annotated[
        bool, typer.Option("--stream", help="Live: every node in its thread, late frames skipped.")
    ] = False,
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, npu:0, ...")] = None,
    slot: Annotated[
        list[str] | None, typer.Option("--slot", help="Replace a component: NAME=MODEL.")
    ] = None,
    set_args: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Change a node argument: NODE.ARG=VALUE, for example video.camera=1; the value "
            "read as JSON when it parses, else as text. Repeatable.",
        ),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option(
            help="Build of every model of the graph: torch, onnx, ... (default: that of its card)."
        ),
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    place: Annotated[
        list[str] | None,
        typer.Option(
            "--place",
            help="Put a node or a component on a device: NAME=DEVICE, for example age=cuda:1. "
            "Repeatable; the other nodes run on --device.",
        ),
    ] = None,
    do: Annotated[
        list[str] | None,
        typer.Option(
            "--do",
            help='A command run once before the run starts, for example "gallery people/". '
            "Repeatable.",
        ),
    ] = None,
) -> None:
    """Run a pipeline file: its source, its graph and its sinks. With --stream, type `pause`,
    `resume`, `set NODE.ARG VALUE` or a command of a pack and Enter while it runs."""
    import sys

    slots = _pairs(slot, "--slot", "NAME=MODEL")
    placement = _pairs(place, "--place", "NAME=DEVICE")
    try:
        counts = service.run(
            pipeline, stream=stream, device=device, overrides=_overrides(set_args),
            slots=slots, trust_code=trust_code, commands=sys.stdin if stream else None,
            do=do or [], place=placement, backend=backend,
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    errors.print(
        f"read {counts['read']}, processed {counts['processed']}, skipped {counts['skipped']}, "
        f"paused {counts['paused']}; ended: {counts['ended']}"
    )


def _print_checks(checks: list[dict[str, Any]], as_json: bool) -> NoReturn:
    """Show the checks and exit: 1 when one failed, else 0."""
    failed = any(c["status"] == "fail" for c in checks)
    if as_json:
        typer.echo(json.dumps(checks, indent=2))
        raise typer.Exit(1 if failed else 0)
    color = {"ok": "green", "warn": "yellow", "fail": "red", "not checked": "yellow"}
    for c in checks:
        status = c["status"]
        console.print(
            f"[bold {color[status]}]{status:4}[/] {escape(c['area'])}: {escape(c['detail'])}"
        )
        if c["fix"]:
            console.print(f"     fix: {escape(c['fix'])}")
    if skipped := sum(c["status"] == "not checked" for c in checks):
        console.print(f"{skipped} of {len(checks)} checks were not made")
    raise typer.Exit(1 if failed else 0)


@app.command("doctor")
def doctor_command(
    stack: Annotated[
        Path | None,
        typer.Argument(
            exists=True,
            dir_okay=False,
            help="Graph file of the stack; without it, the machine only.",
        ),
    ] = None,
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, npu:0, ...")] = None,
    slot: Annotated[
        list[str] | None, typer.Option("--slot", help="Replace a component: NAME=MODEL.")
    ] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    source: Annotated[
        str | None, typer.Option("--input", help="A video file, or the number of a camera.")
    ] = None,
    fps: Annotated[float | None, typer.Option(help="The frame rate the stack must follow.")] = None,
    place: Annotated[
        list[str] | None,
        typer.Option("--place", help="As for run: NAME=DEVICE, checked as the run would place it."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Check this machine and a stack before a run, and suggest a fix for each problem; the
    doctor changes nothing, except downloads into the caches. Exit code 1 when a check fails."""
    checks = service.doctor(
        stack, device=device, slots=_pairs(slot, "--slot", "NAME=MODEL"),
        trust_code=trust_code, source=source, fps=fps,
        place=_pairs(place, "--place", "NAME=DEVICE"),
    )  # fmt: skip
    _print_checks(checks, as_json)


protocol_app = typer.Typer(
    help="Check a protocol, or give it to somebody else.", no_args_is_help=True
)
app.add_typer(protocol_app, name="protocol")


def _show_export(about: dict[str, Any], as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(about, indent=2))
        return
    sets = ", ".join(f"{name} {n:,}" for name, n in about["test_sets"].items())
    readable = ", anybody with the file can read them" if about["names"] == "readable" else ""
    lines = [
        f"{about['protocol']}  of {about['dataset']}",
        f"  files it reads {sets}",
        f"  metrics       {', '.join(about['metrics'])}",
        *([f"  model         {about['model']}"] if about["model"] else []),
        *([f"  not in tysirai {', '.join(about['requires'])}"] if about["requires"] else []),
        f"  license       {about['license']}",
        f"  file names    {about['names']}{readable}",
        "  files, no data and no code",
        *(f"    {name}  {size:,} bytes" for name, size in about["files"].items()),
    ]
    for line in lines:
        console.print(escape(line), soft_wrap=True)


@protocol_app.command("check")
def protocol_check(
    name: Annotated[
        str, typer.Argument(help="Your YAML file, my.yaml, or e.g. tysirai/UTKFace/age@v2.")
    ],
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow the functions of Python files it names.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Show what a protocol gives: its fields, its sets of samples, and what it still needs."""
    try:
        about = service.protocol_check(name, trust_code=trust_code)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(about, indent=2))
        return
    lines = [
        f"{about['protocol']}  of {about['dataset']}",
        f"  a sample has  {', '.join(about['returns'])}",
    ]
    for key, item in about["sets"].items():
        size = "size not known" if item["samples"] is None else f"{item['samples']:,} samples"
        scored = "  scored by evaluate" if key in about["scored"] else ""
        lines += [f"  {key:<13} {size}{scored}", *(f"    split {s}" for s in item["split"])]
    lines += [f"  label         {label}" for label in about["labels"]]
    lines += [
        f"  load_dataset  {about['data'] or 'ready'}",
        f"  evaluate      {'not ready: ' + about['evaluate'] if about['evaluate'] else 'ready'}",
    ]
    for line in lines:
        console.print(escape(line), soft_wrap=True)


@protocol_app.command("export")
def protocol_export(
    name: Annotated[str, typer.Argument(help="Protocol, e.g. tysirai/UTKFace/age@v2.")],
    out: Annotated[Path, typer.Option("--out", help="The zip file to write.")],
    yes: Annotated[bool, _YES] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Write a protocol, its card and its lists into one zip file, without data."""
    try:
        about = service.protocol_export(name, out, yes)
    except ServiceError as exc:
        _fail(exc)
    _show_export(about, as_json)
    if not as_json:
        done = f"written: {out}" if yes else f"nothing is written; add --yes to write {out}"
        console.print(escape(done), soft_wrap=True)


@protocol_app.command("import")
def protocol_import(
    path: Annotated[Path, typer.Argument(help="The zip file of `tysirai protocol export`.")],
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Read the protocol of somebody else; no catalog is changed."""
    try:
        about = service.protocol_import(path)
    except ServiceError as exc:
        _fail(exc)
    _show_export(about, as_json)
    if not as_json:
        folder = about["folder"]
        done = "known already, nothing is written" if folder is None else f"imported: {folder}"
        console.print(escape(done), soft_wrap=True)


runs_app = typer.Typer(help="List, merge and show evaluation runs.", no_args_is_help=True)
app.add_typer(runs_app, name="runs")


@runs_app.command("list")
def runs_list(
    dataset: Annotated[
        str | None,
        typer.Option(help="Only the runs on this dataset, org/name or org/name@v1."),
    ] = None,
    model: Annotated[
        str | None, typer.Option(help="Only the runs of this model, org/name or org/name@v1.")
    ] = None,
    protocol: Annotated[
        str | None, typer.Option(help="Only the runs on this protocol, pack/name or pack/name@v1.")
    ] = None,
    outdated: Annotated[
        bool,
        typer.Option("--outdated", help="Only the runs with a dataset card that changed since."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List the runs of the run store, all or those that used a dataset, a model or a
    protocol."""
    try:
        rows = service.runs_list(dataset=dataset, model=model, protocol=protocol, outdated=outdated)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    shown = dataset is not None or outdated
    table = Table(
        "Run", "Model", "Protocol", "Limit", "Device", "Finished", *(["Datasets"] if shown else [])
    )
    for r in rows:  # a run keeps no local path, so a model read from a folder has no name
        if "error" in r:
            table.add_row(escape(r["id"]), f"[bold red]{escape(r['error'])}[/]", "", "", "", "")
            continue
        table.add_row(
            escape(r["id"]), escape(r["model"] or "local model"), escape(r["protocol"]),
            escape(str(r["limit"] or "")), escape(r["device"]), escape(r["finished"]),
            *([_datasets_cell(r)] if shown else []),
        )  # fmt: skip
    console.print(table)


def _datasets_cell(row: dict[str, Any]) -> str:
    """The datasets of a run, one per line, with the state of a card that is not the same."""
    states = row.get("cards", {})
    return escape(
        "\n".join(
            d if states.get(d, "same") == "same" else f"{d} (card {states[d]})"
            for d in row["datasets"]
        )
    )


@runs_app.command("score")
def runs_score(
    run_id: Annotated[str, typer.Argument(help="Run id (see `tysirai runs list`).")],
    metrics: Annotated[
        list[str], typer.Argument(help="Metrics of the family of the protocol, e.g. ece brier.")
    ],
) -> None:
    """Score a run again from its stored predictions with other metrics of its protocol family,
    such as the calibration metrics `ece` and `brier`; print JSON. The model does not run."""
    try:
        typer.echo(json.dumps(service.runs_score(run_id, metrics), indent=2))
    except ServiceError as exc:
        _fail(exc)


@runs_app.command("combine")
def runs_combine(
    run_ids: Annotated[list[str], typer.Argument(help="Two or more runs of one protocol.")],
    weights: Annotated[
        str | None, typer.Option(help="One number per run, e.g. 1,1,2; default: all the same.")
    ] = None,
    name: Annotated[str | None, typer.Option(help="Label of the result in its record.")] = None,
    missing: Annotated[
        str,
        typer.Option(
            help="A sample that a run did not answer: `none` (no answer) or `others` (the mean "
            "of the other runs)."
        ),
    ] = "none",
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Combine runs of one protocol into an ensemble: the mean of their probabilities (or
    numbers) per sample, scored as a run of its own, and compared with its best member."""
    try:
        given = None if weights is None else [float(w) for w in weights.split(",")]
    except ValueError:
        _fail(ServiceError(f"--weights: numbers with commas between them, not {weights!r}"))
    try:
        result = service.runs_combine(run_ids, weights=given, name=name, missing=missing)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return

    def shown(row: dict[str, Any]) -> str:
        value, interval = row["value"], row["interval"]
        text = "" if value is None else f"{value:.4f}"
        return text + (f" [{interval[0]:.4f}, {interval[1]:.4f}]" if interval else "")

    table = Table("Run", "Model", "Weight", str(result["metric"]))
    for m in result["members"]:
        mark = " (best member)" if m["id"] == result["best"] else ""
        table.add_row(
            escape(m["id"]), escape(m["model"] or "local model"), f"{m['weight']:g}",
            escape(shown(m)) + mark,
        )  # fmt: skip
    table.add_row(
        escape(result["id"]), escape(result["name"] or "combined"), "", escape(shown(result))
    )
    console.print(table)
    if (pair := result["to_best"]) is not None:
        low, high = pair["interval"]
        console.print(
            f"combined minus the best member: {pair['difference']:+.4f} "
            f"[{low:+.4f}, {high:+.4f}], p {pair['p_value']:.3f}",
            markup=False,
        )
    else:
        console.print(
            f"not compared with the best member: {result['to_best_missing']}", markup=False
        )
    for dataset, n in result["missing"].items():
        if n["incomplete"]:
            console.print(
                f"{dataset}: {n['incomplete']} of {n['samples']} samples without an answer of "
                f"every run, {n['missing']} left without an answer",
                markup=False,
            )
    console.print(f"run {result['id']}{' (reused)' if result['reused'] else ''}")


@runs_app.command("folds")
def runs_folds(
    run_ids: Annotated[
        list[str], typer.Argument(help="The run of the model of each fold, each on its fold.")
    ],
    name: Annotated[str | None, typer.Option(help="Label of the result in its record.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Join the runs of a cross-validation, where each fold has its own model (`tysirai evaluate
    MODEL --protocol P --datasets fold0`): the mean and the standard deviation over the folds."""
    try:
        result = service.runs_folds(run_ids, name=name)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        shown = {"id": result["id"], "reused": result["reused"], **result["metrics"]}
        typer.echo(json.dumps(shown, indent=2))
        return
    _show_scores(result)


@runs_app.command("merge")
def runs_merge(
    source: Annotated[Path, typer.Argument(help="Run store to copy from (another machine's).")],
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Copy the complete runs of another store into this one, and the finished shard files of
    the runs it makes in shards; report conflicts."""
    try:
        report = service.runs_merge(source)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        console.print(
            f"copied {len(report['copied'])}, already present {len(report['same'])}, "
            f"conflicts {len(report['conflicts'])}, invalid {len(report['invalid'])}"
            + (f", shard files {len(report['shards'])}" if report["shards"] else "")
        )
        for rid in report["conflicts"]:
            errors.print(f"[bold red]conflict[/]: {rid}: same id, other files; not overwritten")
        for rid in report["invalid"]:
            errors.print(f"[yellow]invalid[/]: {rid}: not a complete run; skipped")
    if report["conflicts"] or report["invalid"]:
        raise typer.Exit(1)


@runs_app.command("show")
def runs_show(
    run_id: Annotated[str, typer.Argument(help="Run id (see `tysirai runs list`).")],
    compare: Annotated[
        str | None, typer.Option(help="A second run of the same protocol, shown next to it.")
    ] = None,
    port: Annotated[int, typer.Option(help="Local port of the FiftyOne app.")] = 5151,
    remote: Annotated[
        bool,
        typer.Option(help="Serve the app without opening a browser, to open over an SSH tunnel."),
    ] = False,
    rebuild: Annotated[bool, typer.Option(help="Build the FiftyOne dataset again.")] = False,
    delete: Annotated[bool, typer.Option(help="Delete the FiftyOne dataset and exit.")] = False,
) -> None:
    """Open the samples of a run, with labels, predictions and per-sample metric values, in
    the FiftyOne app (images from the local copy of each dataset; nothing is uploaded)."""
    import os

    from tysirai.eval.protocol import load_protocol
    from tysirai.runs.explore import ExploreError, build, dataset_name, samples
    from tysirai.runs.store import RunError, RunStore, canonical_hash

    os.environ.setdefault("FIFTYONE_DO_NOT_TRACK", "true")  # FiftyOne sends usage data otherwise
    try:
        import fiftyone as fo
    except ImportError:
        errors.print("[bold red]error[/]: runs show needs FiftyOne: pip install 'tysirai\\[ui]'")
        raise typer.Exit(2) from None
    ids = [run_id] if compare is None else [run_id, compare]
    try:
        name = dataset_name(*ids)
    except ValueError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    if delete:
        if fo.dataset_exists(name):
            fo.delete_dataset(name)
        console.print(f"deleted {name}")
        return
    if fo.dataset_exists(name) and not rebuild:
        dataset = fo.load_dataset(name)
        try:  # values scored under another version of the protocol are built again
            current = canonical_hash(load_protocol(dataset.info["protocol"]).identity())
        except (KeyError, LookupError, ValueError):
            current = None
        if current != dataset.info.get("protocol_sha256"):
            console.print(f"{name}: the protocol changed since it was built; building it again")
            rebuild = True
    if rebuild or not fo.dataset_exists(name):
        store = RunStore()
        try:
            runs = [store.get(i) for i in ids]
            absent = [i for i, r in zip(ids, runs, strict=True) if r is None]
            if absent:
                raise ExploreError(f"no run {absent[0]} in the run store")
            made = [r for r in runs if r is not None]
            if (
                len({json.dumps(r.record["identity"]["protocol"], sort_keys=True) for r in made})
                > 1
            ):
                raise ExploreError("the two runs are not of the same protocol (ref and content)")
            found = [samples(r) for r in made]
            protocol, items = found[0]
            first = made[0]
            info = {
                "run": first.id,
                "model": first.models[0].get("name"),
                "protocol": first.record["protocol"],
                "protocol_sha256": canonical_hash(protocol.identity()),
                "catalog": first.record.get("catalog"),
                **(
                    {"compare": made[1].id, "model_b": made[1].models[0].get("name")}
                    if made[1:]
                    else {}
                ),
            }
            dataset = build(protocol, items, name, info, found[1][1] if len(found) > 1 else None)
        except (ExploreError, RunError, LookupError) as exc:
            errors.print(f"[bold red]error[/]: {escape(str(exc))}")
            raise typer.Exit(1) from None
    session = fo.launch_app(dataset, port=port, remote=remote)
    console.print(f"{name}: {len(dataset)} samples on http://localhost:{port}")
    if remote:
        console.print(f"from your machine: ssh -N -L {port}:localhost:{port} USER@HOST")
    session.wait(-1 if remote else 3)


catalog_app = typer.Typer(
    help="The core catalog: version in use and refresh.", no_args_is_help=True
)
app.add_typer(catalog_app, name="catalog")


@catalog_app.command("status")
def catalog_status(
    offline: Annotated[bool, typer.Option(help="Do not look up the latest version.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Show the catalog setting, the version in use and the latest version."""
    try:
        report = service.catalog_status(latest=not offline)
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    console.print(f"setting: {escape(report['setting'])}")
    console.print(f"in use:  {escape(str(report['in_use'] or 'not fetched yet'))}")
    if "latest" in report:
        console.print(f"latest:  {escape(str(report['latest']))}")
    if "latest_error" in report:
        errors.print(f"[yellow]latest unknown[/]: {escape(report['latest_error'])}")


@catalog_app.command("refresh")
def catalog_refresh() -> None:
    """Fetch the latest version of the catalog (or the pinned one) and use it from now on."""
    try:
        version = service.catalog_refresh()
    except ServiceError as exc:
        _fail(exc)
    console.print(f"catalog in use: {escape(version)}")


leaderboard_app = typer.Typer(help="Build leaderboards from runs.", no_args_is_help=True)
app.add_typer(leaderboard_app, name="leaderboard")


@leaderboard_app.command("build")
def leaderboard_build(
    spec: Annotated[
        str, typer.Argument(help="Board of the catalog (e.g. str) or a specification file.")
    ],
    out: Annotated[Path, typer.Option(help="Output folder (new, or an earlier build).")],
    runs: Annotated[
        list[Path] | None,
        typer.Option("--runs", help="Run store to read (repeatable); default: the run store."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Build a board: check one run per model, write results.jsonl and the predictions."""
    try:
        report = service.leaderboard_build(spec, out, runs or ())
    except ServiceError as exc:
        _fail(exc)
    for problem in report["skipped"]:
        errors.print(f"[yellow]skipped[/]: {escape(problem)}")
    if as_json:
        typer.echo(json.dumps({"out": report["out"], "rows": report["rows"]}, indent=2))
        return
    unit = report["unit"]  # the symbol of a physical unit, or None
    table = Table(
        "Rank", "Group", "Model",
        Column(f"Primary ({unit})" if unit else "Primary", justify="right"),
        Column("Interval", justify="right"), "Run",
    )  # fmt: skip
    scale = 1 if unit or report["lower_is_better"] else 100  # errors in their unit, else percent
    for row in report["rows"]:
        # null: every resample gives the same value, so there is no interval
        interval = " to ".join(f"{scale * bound:.2f}" for bound in row["ci"] or [])
        run = row["run"] if isinstance(row["run"], str) else ", ".join(row["run"].values())
        table.add_row(
            str(row["rank"] or "unranked"), str(row["rank_group"] or ""),
            escape(f"{row['model']}@{row['version']}"),
            f"{scale * row['primary']:.2f}",
            interval, run,
        )  # fmt: skip
    console.print(table)
    console.print(f"{len(report['rows'])} rows written to {escape(report['out'])}")


@app.command("report")
def report_command(
    spec: Annotated[Path, typer.Argument(help="Report specification file (report/1).")],
    out: Annotated[Path, typer.Option(help="Folder of the .tex files.")],
    runs: Annotated[
        list[Path] | None,
        typer.Option("--runs", help="Run store to read (repeatable); default: the run store."),
    ] = None,
) -> None:
    """Write the LaTeX tables of a paper from its runs."""
    try:
        paths = service.report(spec, out, runs or ())
    except ServiceError as exc:
        _fail(exc)
    for path in paths:
        console.print(f"wrote {escape(path)}")


@app.command("compare")
def compare_command(
    run_ids: Annotated[list[str], typer.Argument(help="Two or more runs of one protocol.")],
    metric: Annotated[
        str | None, typer.Option(help="A metric of the protocol; default: its primary.")
    ] = None,
    confidence: Annotated[float, typer.Option(help="Level of the intervals.")] = 0.95,
    resamples: Annotated[int, typer.Option(help="Paired bootstrap resamples.")] = 2000,
    seed: Annotated[int, typer.Option(help="Seed of the resamples.")] = 0,
    latex: Annotated[Path | None, typer.Option(help="Also write the LaTeX table here.")] = None,
    runs: Annotated[
        list[Path] | None,
        typer.Option("--runs", help="Run store to read (repeatable); default: the run store."),
    ] = None,
) -> None:
    """Compare runs of one protocol by pairs: the difference, its paired bootstrap interval,
    the p-value with Holm's correction and, for right or wrong metrics, McNemar's test; print
    JSON, with the versions and settings that differ between the runs."""
    try:
        result = service.compare(
            run_ids, metric=metric, confidence=confidence, resamples=resamples, seed=seed,
            latex=latex, runs=runs or (),
        )  # fmt: skip
    except ServiceError as exc:
        _fail(exc)
    if differ := [d["field"] for d in result["differences"]]:
        shown = ", ".join(differ[:8]) + (f" and {len(differ) - 8} more" if differ[8:] else "")
        errors.print(f"note: the runs differ in: {escape(shown)}; see `differences`")
    typer.echo(json.dumps(result, indent=2))


@app.command("score")
def score_command(
    file: Annotated[Path, typer.Argument(help="Prediction file: one JSON object per line.")],
    protocol: Annotated[
        str, typer.Option(help="Single-label or text protocol, e.g. brain/figshare@v1.")
    ],
    name: Annotated[
        str | None, typer.Option(help="Label of the predictions in the record (a method name).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Score a prediction file made outside TysirAI on a protocol, with the labels of the
    local copies; the run is written to the run store and never ranks on a board."""
    try:
        result = service.score_file(
            file, protocol, name=name, progress=None if as_json else console.print
        )
    except ServiceError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        console.print(f"run {result['id']}{' (reused)' if result['reused'] else ''}")


@app.command("mcp")
def mcp_command(
    root: Annotated[
        list[Path],
        typer.Option(
            "--root", exists=True, file_okay=False, help="Folder whose files the tools may read."
        ),
    ],
    http: Annotated[
        bool, typer.Option("--http", help="Streamable HTTP on 127.0.0.1 instead of stdio.")
    ] = False,
    port: Annotated[int, typer.Option(help="Port of the HTTP transport.")] = 8000,
    expose: Annotated[
        list[str] | None,
        typer.Option(help="A pinned model (org/name@v1) to offer as its own tool; repeatable."),
    ] = None,
    allow_evaluate: Annotated[
        bool,
        typer.Option(
            "--allow-evaluate", help="Also offer evaluate and run_status (writes run folders)."
        ),
    ] = False,
    allow_stream: Annotated[
        bool,
        typer.Option(
            "--allow-stream",
            help="Also offer the stream session tools (runs pipelines, opens local cameras, "
            "writes streams/ under the first root).",
        ),
    ] = False,
    allow_export: Annotated[
        bool,
        typer.Option(
            "--allow-export",
            help="Also offer export and run_status (writes exports/ under the first root).",
        ),
    ] = False,
) -> None:
    """Start the MCP server: catalogs, models and literature as tools (needs the mcp extra)."""
    from tysirai.mcp_server import ToolError, build_server

    try:
        server = build_server(
            root,
            expose or [],
            allow_evaluate=allow_evaluate,
            allow_stream=allow_stream,
            allow_export=allow_export,
        )
    except ImportError as exc:  # the mcp package is an extra, imported by build_server
        errors.print(f"[bold red]error[/]: {escape(str(exc))}; install 'tysirai\\[mcp]'")
        raise typer.Exit(2) from None
    except (ToolError, LookupError, OSError, RuntimeError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    if http:
        # no authentication in this version, so only the local machine may connect (7.7, 6.4)
        server.run("streamable-http", host="127.0.0.1", port=port)
    else:
        server.run("stdio")


@app.command("api")
def api_command(
    port: Annotated[int, typer.Option(help="Port of the HTTP API.")] = 8000,
    host: Annotated[
        str, typer.Option(help="Address to listen on; another than 127.0.0.1 opens it to others.")
    ] = "127.0.0.1",
    max_jobs: Annotated[
        int,
        typer.Option(min=1, help="Jobs that run at once (one GPU job at a time by default)."),
    ] = 1,
    while_locked: Annotated[
        Path | None, typer.Option(hidden=True, help="Stop when this lock file is free.")
    ] = None,
) -> None:
    """Serve the HTTP API: every call needs the token written to <home>/api-PORT.token (needs
    the api extra)."""
    try:
        from tysirai.http_api import serve
    except ImportError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}; install 'tysirai\\[api]'")
        raise typer.Exit(2) from None
    if host not in ("127.0.0.1", "localhost", "::1"):
        errors.print(
            f"[yellow]warning[/]: listening on {escape(host)}: other machines can reach the "
            "API over plain HTTP, where the token can be read on the way; prefer an SSH tunnel"
        )
    console.print(f"TysirAI API on http://{escape(host)}:{port}; Ctrl+C stops it")
    serve(port=port, host=host, max_jobs=max_jobs, while_locked=while_locked)


def _api_answers(port: int) -> bool | None:
    """True when the TysirAI API answers on the port, False when nothing does, None when
    another program does (an HTTP error or another answer: the token is never sent to it)."""
    import urllib.error
    import urllib.request

    from tysirai.http_api import SERVICE

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as answer:
            body = json.load(answer)
    except urllib.error.HTTPError:  # a server that is not ours
        return None
    except ValueError:  # an answer that is not JSON
        return None
    except OSError:  # no server
        return False
    ours = isinstance(body, dict) and body.get("service") == SERVICE
    return True if ours else None


@app.command("ui")
def ui_command(
    port: Annotated[int, typer.Option(help="Port of the HTTP API.")] = 8000,
    remote: Annotated[
        bool, typer.Option(help="Open no browser; print the address and the SSH tunnel.")
    ] = False,
) -> None:
    """Open the page of TysirAI in a browser; start the HTTP API in the background when it
    does not run on the port, and stop it on exit (needs the api extra)."""
    import subprocess
    import sys
    import time
    import webbrowser

    from filelock import FileLock, Timeout

    try:
        from tysirai.http_api import token_path
    except ImportError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}; install 'tysirai\\[api]'")
        raise typer.Exit(2) from None
    started = None
    state = _api_answers(port)
    if state is None:
        errors.print(f"[bold red]error[/]: another program uses port {port}; give --port")
        raise typer.Exit(2)
    # held while this command runs; the API it starts stops when it is free, also after a kill
    held = FileLock(str(token_path(port).with_name(f"ui-{port}.lock")))
    if not state:
        try:
            held.acquire(timeout=0)
        except Timeout:
            errors.print(f"[bold red]error[/]: another tysirai ui is starting on port {port}")
            raise typer.Exit(1) from None
        # a fixed argument list, no shell: the port is an int of the option
        command = [sys.executable, "-m", "tysirai", "api", "--port", str(port)]
        command += ["--while-locked", held.lock_file]
        started = subprocess.Popen(command)  # nosemgrep
    try:
        deadline = time.monotonic() + 60  # the first start imports torch
        while started is not None and not _api_answers(port):
            if started.poll() is not None or time.monotonic() > deadline:
                errors.print("[bold red]error[/]: the API did not start")
                raise typer.Exit(1)
            time.sleep(0.2)
        try:
            token = token_path(port).read_text(encoding="utf-8").strip()
        except OSError:
            errors.print(f"[bold red]error[/]: no token in {escape(str(token_path(port)))}")
            raise typer.Exit(1) from None
        url = f"http://127.0.0.1:{port}/ui?token={token}"  # the host that was checked
        # typer.echo: a console would wrap the long link, which then cannot be copied
        if remote:
            typer.echo(f"from your machine: ssh -N -L {port}:localhost:{port} USER@HOST")
            typer.echo(f"then open {url}")
        else:
            webbrowser.open(url)
            typer.echo(f"opened {url}")
        if started is not None:
            console.print("the API runs until Ctrl+C")
            started.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if started is not None and started.poll() is None:  # the API this command started
            started.terminate()
            started.wait()
        held.release()
