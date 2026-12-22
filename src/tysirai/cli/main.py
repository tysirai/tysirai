"""Root command of the `tysirai` command line interface.

Exit codes: 0 success, 1 invalid graph or model, 2 usage error.

Built on: typer, rich.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Column, Table

from tysirai import __version__

app = typer.Typer(
    name="tysirai",
    help="TysirAI: validate, describe and run model graphs.",
    no_args_is_help=True,
    add_completion=False,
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


def _problems(file: Path) -> tuple[list[str], dict[str, Any] | None]:
    """Validation problems of a graph file, and the migrated document when it is valid."""
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.schema import SchemaError, parse_document, read_raw
    from tysirai.core.schema.migrate import migrate

    try:
        migrated, _ = migrate(read_raw(file), source=str(file))
        doc = parse_document(migrated, source=str(file))
        Graph.build(doc)
    except (SchemaError, GraphError) as exc:
        return list(exc.errors), None
    return [], doc.to_dict()


@app.command()
def validate(
    file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Graph file (JSON or YAML).")
    ],
    migrate: Annotated[
        bool, typer.Option("--migrate", help="Print the document migrated to the current schema.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Validate a graph file without loading any weights."""
    problems, doc = _problems(file)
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


@app.command()
def describe(
    path: Annotated[Path, typer.Argument(exists=True, help="Saved model folder or graph file.")],
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List the public inputs, outputs and parameters of a model or graph."""
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.model import CONFIG_NAME, IntegrityError, graph_slots, verify_folder
    from tysirai.core.schema import SchemaError

    try:
        if path.is_dir():
            verify_folder(path)  # checksums only; no node is built and no weight is read
            graph = Graph.build(path / CONFIG_NAME)
        else:
            graph = Graph.build(path)
    except (SchemaError, GraphError, IntegrityError, OSError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    slots = graph_slots(graph)
    if as_json:
        typer.echo(json.dumps([asdict(s) for s in slots], indent=2))
        return
    table = Table(title=escape(str(path if not path.is_dir() else path / CONFIG_NAME)))
    for col in ("Slot", "Name", "Type", "Tag"):
        table.add_column(col)
    for s in slots:
        table.add_row(*(escape(v) for v in (s.kind, s.name, s.type, s.semantic or "")))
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
            "--output", "-o", help="Output file; text formats print to stdout if omitted."
        ),
    ] = None,
) -> None:
    """Render a graph as Graphviz DOT, Mermaid, or an image (needs graphviz)."""
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.schema import SchemaError

    try:
        graph = Graph.build(file)
    except (SchemaError, GraphError) as exc:
        errors.print(f"[bold red]invalid[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    if fmt in (RenderFormat.dot, RenderFormat.mermaid):
        text = graph.to_dot() if fmt is RenderFormat.dot else graph.to_mermaid()
        if output is None:
            typer.echo(text, nl=False)
            return
        try:
            output.write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            errors.print(
                f"[bold red]error[/]: cannot write {escape(str(output))}: {escape(str(exc))}"
            )
            raise typer.Exit(1) from None
        return
    target = output or file.with_suffix(f".{fmt.value}")
    try:
        written = graph.render(target, fmt=fmt.value)
    except (RuntimeError, OSError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    console.print(f"written: {escape(str(written))}")


models_app = typer.Typer(help="Find, download and check published models.", no_args_is_help=True)
app.add_typer(models_app, name="models")


@models_app.command("get")
def models_get(
    name: Annotated[
        str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1, or an hf:// address.")
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Download a model into the local cache; print its folder and resolved version."""
    import warnings

    from tysirai.api import _is_rebuild, check_model_files, fetch
    from tysirai.core.model import WEIGHTS_NAME, verify_folder
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            folder, resolved = fetch(name)
        rebuilt = (
            resolved is not None and WEIGHTS_NAME not in resolved.files and _is_rebuild(folder)
        )
        if resolved is not None:
            check_model_files(resolved, rebuild=rebuilt)
        if not rebuilt:  # a rebuild model has no weights here (tysirai models rebuild)
            verify_folder(folder)  # the model checksums, without building the model
    except RefError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (HostError, IntegrityError, OSError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    for warning in caught:  # printed after the download, so they are not lost in its output
        errors.print(f"[yellow]warning[/]: {escape(str(warning.message))}")
    if as_json:
        record = {"folder": str(folder), "name": None, "host": None, "revision": None}
        if resolved is not None:
            record.update(
                name=f"{resolved.repo}@{resolved.version}",
                host=resolved.host,
                revision=resolved.revision,
            )
        typer.echo(json.dumps(record, indent=2))
        return
    if resolved is not None:
        console.print(f"name: {escape(resolved.repo)}@{escape(resolved.version)}")
        console.print(f"host: {escape(resolved.host)}")
    console.print(f"folder: {escape(str(folder))}")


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
    from tysirai.api import rebuild_model
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.models.cards import CardError
    from tysirai.models.remap import RemapError
    from tysirai.models.safety import UnsafeCheckpointError

    try:
        out = rebuild_model(name, original, trust_code=trust_code)
    except RefError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (
        CardError, HostError, IntegrityError, RemapError, UnsafeCheckpointError, OSError,
        ValueError, KeyError,
    ) as exc:  # fmt: skip
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    console.print(f"rebuilt: {escape(str(out))}")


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
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Run a model on its fidelity set; exit with 1 and list the outputs that differ."""
    import warnings

    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.models.cards import CardError
    from tysirai.models.fidelity import FidelityError, check_model

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            card, report = check_model(name, trust_code=trust_code, weights=weights)
    except RefError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (CardError, FidelityError, HostError, IntegrityError, OSError, RuntimeError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    for warning in caught:
        errors.print(f"[yellow]warning[/]: {escape(str(warning.message))}")
    if as_json:
        typer.echo(
            json.dumps({"name": f"{card.name}@{card.version}", **report.to_dict()}, indent=2)
        )
        raise typer.Exit(0 if report.ok else 1)
    table = Table("Output", "Result", "Max |diff|", "Detail")
    for r in report.results:
        diff = "" if r.max_abs_diff is None else f"{r.max_abs_diff:.3g}"
        result = "[green]ok[/]" if r.ok else "[bold red]differs[/]"
        table.add_row(escape(r.name), result, diff, escape(r.detail))
    console.print(table)
    if report.ok:
        console.print(f"{escape(card.name)}@{escape(card.version)}: fidelity set passed")
        return
    failing = ", ".join(r.name for r in report.failures)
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
) -> None:
    """Recognize copies of the catalog datasets, check their files, record them locally."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import Registry, ScanError, damaged, scan
    from tysirai.catalog.tiers import all_cards
    from tysirai.hosts.config import ConfigError, load_config

    try:
        roots = list(paths) if paths else [Path(p) for p in load_config().data_roots]
        if not roots:
            errors.print(
                "[bold red]error[/]: give a folder, or set data_roots in the configuration"
            )
            raise typer.Exit(2)
        absent = [str(r) for r in roots if not r.is_dir()]
        if absent:
            errors.print(f"[bold red]error[/]: not a folder: {escape(', '.join(absent))}")
            raise typer.Exit(2)
        cards = all_cards()
        with Registry.locked() as registry:
            copies = scan(roots, cards, registry)
            lost = registry.update(copies, roots)
            registry.save()
    except (CardError, ConfigError, ScanError, OSError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    broken = damaged(copies)
    bad = bool(broken) or bool(lost)
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "copies": [c.summary() for c in copies],
                    "damaged": [c.summary() for c in broken],
                    "lost": [c.summary() for c in lost],
                },
                indent=2,
            )
        )
        raise typer.Exit(1 if bad else 0)
    table = Table(
        Column("Dataset", no_wrap=True), "Folder", "Complete splits", "Missing", "Changed", "Extra"
    )
    for c in sorted(copies, key=lambda c: c.key):
        changed = f"[bold red]{len(c.changed)}[/]" if c.changed else "0"
        table.add_row(
            escape(f"{c.name}@{c.version}"),
            escape(c.root),
            escape(", ".join(c.splits_ok) or "-"),
            str(len(c.missing)),
            changed,
            str(len(c.extra)),
        )
    console.print(table)
    console.print(f"{len(copies)} copies found; recorded in {escape(str(registry.path))}")
    for c in broken:
        for rel in c.changed:
            errors.print(
                f"[bold red]changed[/]: {escape(c.name)}@{escape(c.version)}: {escape(rel)}"
            )
    for c in lost:
        errors.print(
            f"[bold red]no longer found[/]: {escape(c.name)}@{escape(c.version)} in "
            f"{escape(c.root)}; its files were removed or changed"
        )
    if bad:
        raise typer.Exit(1)


@data_app.command("list")
def data_list(
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List the datasets of the catalogs, their terms, and the splits available locally."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import Registry, ScanError
    from tysirai.catalog.tiers import list_cards

    try:
        found = list_cards()
        registry = Registry()
    except (CardError, ScanError, OSError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    rows: list[dict[str, Any]] = []
    for name, item in sorted(found.items()):
        card = item.card
        copies = [
            c for c in registry.copies.values() if (c.name, c.version) == (name, card.version)
        ]
        local = sorted({s for c in copies for s in c.splits_ok})
        rows.append(
            {
                "name": f"{name}@{card.version}",
                "splits": {k: v.size for k, v in card.splits.items()},
                "license": card.license.name,
                "allowed_uses": card.governance.allowed_uses,
                "local": local,
            }
        )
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
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Evaluate a model on a protocol; the run is written to the run store (or reused)."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.eval.evaluator import EvaluationError, evaluate
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.runs.store import RunError

    say = None if as_json else (lambda message: console.print(escape(message)))
    overrides = _overrides(set_args)
    part = None
    if shard is not None:
        given = re.fullmatch(r"([0-9]+)/([0-9]+)", shard)  # ASCII digits: int() takes them all
        if given is None:
            errors.print(f"[bold red]error[/]: --shard {escape(shard)}: expected I/N, e.g. 2/4")
            raise typer.Exit(2)
        part = (int(given[1]), int(given[2]))
    try:
        run = evaluate(
            name,
            protocol,
            device=device,
            batch_size=batch_size,
            limit=limit,
            trust_code=trust_code,
            progress=say,
            datasets=[d.strip() for d in datasets.split(",") if d.strip()] if datasets else None,
            overrides=overrides or None,
            shard=part,
        )
    except (RefError, ProtocolError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (
        CardError, CatalogError, DataNotFoundError, EvaluationError, HostError,
        IntegrityError, RunError, ScanError, OSError, RuntimeError, ValueError,
    ) as exc:  # fmt: skip
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    if run is None:  # a shard, the run not complete yet
        if as_json:
            typer.echo(json.dumps({"shard": shard, "complete": False}, indent=2))
        return
    if as_json:
        typer.echo(json.dumps({"id": run.id, "reused": run.reused, **run.metrics}, indent=2))
        return
    titles = {"word_accuracy": "Word accuracy", "one_minus_ned": "1 - NED", "mae": "MAE"}
    titles |= {"epsilon_error": "Epsilon-error", "class_accuracy": "Accuracy", "one_off": "One-off"}
    averages = run.metrics["averages"]
    shown = sorted(
        {m for v in averages.values() for m in v if not m.endswith("_weighted")},
        key=lambda m: (list(titles).index(m) if m in titles else len(titles), m),
    )

    def cell(metric: str, value: float | None) -> str:
        if value is None:
            return "-"
        if metric in ("mae", "epsilon_error"):  # years, and a fraction kept as it is
            return f"{value:.3f}"
        return f"{100 * value:.2f}"  # fractions shown as percentages

    table = Table("Group", *(titles.get(m, m.upper()) for m in shown))
    for group, values in averages.items():
        table.add_row(escape(group), *(cell(m, values[m]) if m in values else "" for m in shown))
    console.print(table)
    console.print(f"run {run.id}{' (reused)' if run.reused else ''}: {escape(str(run.path))}")


@app.command("benchmark-latency")
def benchmark_latency_command(
    name: Annotated[str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1.")],
    protocol: Annotated[str, typer.Option(help="Protocol of the dataset.")] = "str/benchmark@v1",
    dataset: Annotated[str, typer.Option(help="Dataset of the protocol.")] = "IIIT5K",
    n: Annotated[int, typer.Option("-n", help="Images timed.")] = 200,
    warmup: Annotated[int, typer.Option(help="Images run before timing.")] = 10,
    repeats: Annotated[int, typer.Option(help="Timed passes over the images.")] = 2,
    device: Annotated[str | None, typer.Option(help="cpu, cuda, cuda:1, ...")] = None,
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
) -> None:
    """Time a model one image at a time and print its latency and peak memory as JSON."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.eval.evaluator import EvaluationError
    from tysirai.eval.latency import benchmark_latency
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError

    try:
        result = benchmark_latency(
            name, protocol, dataset, n=n, warmup=warmup, repeats=repeats, device=device,
            trust_code=trust_code,
        )  # fmt: skip
    except (RefError, ProtocolError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (
        CardError, CatalogError, DataNotFoundError, EvaluationError, HostError,
        IntegrityError, ScanError, OSError, RuntimeError,
    ) as exc:  # fmt: skip
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, indent=2))


@app.command("export")
def export_command(
    name: Annotated[str, typer.Argument(help="Model name, e.g. tysirai/CRNN-STR@v1.")],
    to: Annotated[str, typer.Option("--to", help="Format: onnx or tflite.")] = "onnx",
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
    trust_code: Annotated[
        bool, typer.Option("--trust-code", help="Allow code named by the graph.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the manifest as JSON.")] = False,
) -> None:
    """Export the network of a model (ONNX, TensorFlow Lite) and check it on its fidelity set."""
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.models.cards import CardError
    from tysirai.models.export import ExportError, export
    from tysirai.models.fidelity import FidelityError

    say = None if as_json else (lambda message: console.print(escape(message)))
    try:
        result = export(
            name, out, to=to, start=start, ends=end or (), atol=atol, rtol=rtol,
            trust_code=trust_code, say=say,
        )  # fmt: skip
    except RefError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (
        CardError, ExportError, FidelityError, HostError, ImportError, IntegrityError, OSError,
        RuntimeError,
    ) as exc:  # fmt: skip
        errors.print(f"[bold red]error[/]: {escape(str(exc) or type(exc).__name__)}")
        raise typer.Exit(1) from None
    if as_json:
        typer.echo(json.dumps(result.manifest, indent=2))
        return
    check, python = result.manifest["check"], result.manifest["python"]
    diffs = ", ".join(f"{k} {v:.3g}" for k, v in check["max_abs_diff"].items())
    console.print(f"same outputs on the {check['samples']} samples of the fidelity set")
    console.print(f"network outputs, max |diff|: {escape(diffs)}")
    console.print(f"left in Python: before {python['before']}, after {python['after']}")
    console.print(f"written: {escape(str(result.file))}")


@app.command("train")
def train_command(
    recipe: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Recipe file.")],
    out: Annotated[Path, typer.Option("--out", help="Folder of the run.")],
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue from the last checkpoint in --out.")
    ] = False,
    stop_after: Annotated[
        int | None, typer.Option(help="Stop after this many steps, with a checkpoint.")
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
) -> None:
    """Train the model of a recipe (needs the train extra); the model is written to OUT/model."""
    from pydantic import ValidationError

    from tysirai.core.model import UntrustedCodeError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.train.losses import LossError
    from tysirai.train.trainer import TrainingError, train

    try:
        folder = train(
            recipe, out, resume=resume, device=device, stop_after=stop_after,
            trust_code=trust_code, progress=lambda m: errors.print(escape(m)), seed=seed,
            track=track,
        )  # fmt: skip
    except ImportError as exc:
        extra = "mlflow" if "mlflow" in str(exc) else "train"
        errors.print(f"[bold red]error[/]: {escape(str(exc))}; install 'tysirai\\[{extra}]'")
        raise typer.Exit(2) from None
    except (ValidationError, LossError, TrainingError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (DataNotFoundError, UntrustedCodeError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    except (OSError, RuntimeError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    typer.echo(str(folder))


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

    from pydantic import ValidationError

    from tysirai.core.model import UntrustedCodeError
    from tysirai.core.schema import SchemaError
    from tysirai.runtime.pipeline import run

    slots = _pairs(slot, "--slot", "NAME=MODEL")
    placement = _pairs(place, "--place", "NAME=DEVICE")
    try:
        counts = run(
            pipeline, stream=stream, device=device, overrides=_overrides(set_args),
            slots=slots, trust_code=trust_code, commands=sys.stdin if stream else None,
            do=do or [], place=placement,
        )  # fmt: skip
    except (SchemaError, ValidationError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    except (UntrustedCodeError, OSError, RuntimeError, ImportError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    errors.print(
        f"read {counts['read']}, processed {counts['processed']}, skipped {counts['skipped']}, "
        f"paused {counts['paused']}"
    )


@app.command("doctor")
def doctor_command(
    stack: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Graph file of the stack.")
    ],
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
    from tysirai.doctor import diagnose

    checks = diagnose(
        stack, device=device, slots=_pairs(slot, "--slot", "NAME=MODEL"),
        trust_code=trust_code, source=source, fps=fps,
        place=_pairs(place, "--place", "NAME=DEVICE"),
    )  # fmt: skip
    failed = any(c.status == "fail" for c in checks)
    if as_json:
        typer.echo(json.dumps([asdict(c) for c in checks], indent=2))
        raise typer.Exit(1 if failed else 0)
    color = {"ok": "green", "warn": "yellow", "fail": "red"}
    for c in checks:
        console.print(
            f"[bold {color[c.status]}]{c.status:4}[/] {escape(c.area)}: {escape(c.detail)}"
        )
        if c.fix:
            console.print(f"     fix: {escape(c.fix)}")
    raise typer.Exit(1 if failed else 0)


runs_app = typer.Typer(help="List, merge and show evaluation runs.", no_args_is_help=True)
app.add_typer(runs_app, name="runs")


@runs_app.command("list")
def runs_list(
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List the runs of the run store."""
    from tysirai.runs.store import RunError, RunStore

    store = RunStore()
    rows = []
    for rid in store.ids():
        try:
            run = store.get(rid)
        except RunError as exc:
            rows.append({"id": rid, "error": str(exc)})
            continue
        assert run is not None
        rows.append(
            {
                "id": rid,
                "model": run.record["model"]["name"],
                "protocol": run.record["protocol"],
                "limit": run.record["identity"]["limit"],
                "device": run.record["settings"]["device"],
                "finished": run.record["finished"],
            }
        )
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    table = Table("Run", "Model", "Protocol", "Limit", "Device", "Finished")
    for r in rows:
        if "error" in r:
            table.add_row(escape(r["id"]), f"[bold red]{escape(r['error'])}[/]", "", "", "", "")
            continue
        table.add_row(
            escape(r["id"]), escape(str(r["model"])), escape(r["protocol"]),
            escape(str(r["limit"] or "")), escape(r["device"]), escape(r["finished"]),
        )  # fmt: skip
    console.print(table)


@runs_app.command("merge")
def runs_merge(
    source: Annotated[Path, typer.Argument(help="Run store to copy from (another machine's).")],
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Copy the complete runs of another store into this one, and the finished shard files of
    the runs it makes in shards; report conflicts."""
    from dataclasses import asdict

    from tysirai.runs.store import RunStore, merge_runs

    if not source.is_dir():
        errors.print(f"[bold red]error[/]: not a folder: {escape(str(source))}")
        raise typer.Exit(2)
    report = merge_runs(RunStore(source), RunStore())
    if as_json:
        typer.echo(json.dumps(asdict(report), indent=2))
    else:
        console.print(
            f"copied {len(report.copied)}, already present {len(report.same)}, "
            f"conflicts {len(report.conflicts)}, invalid {len(report.invalid)}"
            + (f", shard files {len(report.shards)}" if report.shards else "")
        )
        for rid in report.conflicts:
            errors.print(f"[bold red]conflict[/]: {rid}: same id, other files; not overwritten")
        for rid in report.invalid:
            errors.print(f"[yellow]invalid[/]: {rid}: not a complete run; skipped")
    if report.conflicts or report.invalid:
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
    from tysirai.catalog.source import status

    report = status(latest=not offline)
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
    from tysirai.catalog.source import CatalogUnavailableError, core_root, in_use

    try:
        core_root(refresh=True)
    except CatalogUnavailableError as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    console.print(f"catalog in use: {escape(in_use())}")


def _board_file(spec: str) -> Path:
    """A board name of the catalog (`str` gives `<catalog>/boards/str.yaml`), or a file."""
    path = Path(spec)
    if path.suffix in (".yaml", ".yml") or path.is_file():
        return path
    from tysirai.catalog.source import core_root

    return core_root() / "boards" / f"{spec}.yaml"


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
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.eval.protocol import ProtocolError
    from tysirai.runs.leaderboard import BoardError, build_board, load_board
    from tysirai.runs.store import RunStore

    try:
        board = load_board(_board_file(spec))
    except (BoardError, CatalogUnavailableError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    stores = [RunStore(p) for p in runs] if runs else [RunStore()]
    try:
        report = build_board(board, stores, out)
    except BoardError as exc:
        for problem in exc.errors:
            errors.print(f"[bold red]error[/]: {escape(problem)}")
        raise typer.Exit(1) from None
    except (CatalogUnavailableError, ProtocolError, OSError, RuntimeError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(1) from None
    for problem in report.skipped:
        errors.print(f"[yellow]skipped[/]: {escape(problem)}")
    if as_json:
        typer.echo(json.dumps({"out": str(report.out), "rows": report.rows}, indent=2))
        return
    table = Table(
        "Rank", "Group", "Model", Column("Primary", justify="right"),
        Column("Interval", justify="right"), "Run",
    )  # fmt: skip
    scale = 1 if board.primary.lower_is_better else 100  # errors in their unit, else percent
    for row in report.rows:
        low, high = row["ci"]
        run = row["run"] if isinstance(row["run"], str) else ", ".join(row["run"].values())
        table.add_row(
            str(row["rank"]), str(row["rank_group"]), escape(f"{row['model']}@{row['version']}"),
            f"{scale * row['primary']:.2f}", f"{scale * low:.2f} to {scale * high:.2f}", run,
        )  # fmt: skip
    console.print(table)
    console.print(f"{len(report.rows)} rows written to {escape(str(report.out))}")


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
    """Start the MCP server: catalogs, models and literature tables as tools (needs the mcp extra)."""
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
        errors.print(f"[bold red]error[/]: {escape(str(exc))}; install 'tysirai[mcp]'")
        raise typer.Exit(2) from None
    except (ToolError, LookupError, OSError, RuntimeError, ValueError) as exc:
        errors.print(f"[bold red]error[/]: {escape(str(exc))}")
        raise typer.Exit(2) from None
    if http:
        # no authentication in this version, so only the local machine may connect (7.7, 6.4)
        server.run("streamable-http", host="127.0.0.1", port=port)
    else:
        server.run("stdio")
