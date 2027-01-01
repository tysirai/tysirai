"""LaTeX tables of a paper from runs, by a specification kept with the paper (`report/1`).

    report: report/1
    protocol: str/benchmark@v1
    published:                              # only for models with `published: true`
      dataset: tysirai/STR-Leaderboard-results
      revision: <full commit SHA>
    tables:
      - name: str-main                      # written to <out>/str-main.tex
        metric: word_accuracy
        digits: 2                           # optional, the default
        columns: [IIIT5K, {name: classic, label: Classic}, mean]
        models:
          - {name: tysirai/CRNN-STR@v1, label: 'CRNN~\\cite{crnn}'}
          - {name: tysirai/Qwen3-VL-8B-STR@v2, label: Qwen3-VL-8B, published: true}

A column is a dataset of the protocol, a group of it (the mean over its datasets), or `mean`
(the mean over the datasets of the averaged groups, the primary value of a board). Of a protocol
with `folds: pooled`, both are the score of all folds together, as in the run. A `label` is
LaTeX and is written as it is; without one, the name is escaped. In each column the best value is
bold and the second best is underlined, by the direction of the metric card and on the values as
printed, so equal numbers look equal.

The run of a model is chosen and checked as for a board (`tysirai.runs.leaderboard`): changed
settings, a limit or other model files are refused. A model marked `published` has no run: its
predictions are read from the results of a board on the Hub, at a pinned revision, and scored
again with the labels of the runs of this report. The scores must equal the ones of the board, so
predictions paired with the wrong labels cannot enter a table. Labels are never written.

Every problem is reported and then nothing is written. The files hold no time or path: the same
runs and specification give the same files.

Built on: the run store, the board build, the protocol, pydantic, huggingface_hub. pandas can
write LaTeX (`Styler.to_latex`), but it is no dependency of tysirai and needs jinja2 too; the
tables here are rows of text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from tysirai.core.schema import load_yaml
from tysirai.eval.metrics.card import cards_named, unit_symbol
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.eval.scorers import score_records
from tysirai.hosts.names import RefError, parse_ref
from tysirai.runs.compare import _pooled
from tysirai.runs.leaderboard.build import (
    PublishedModel,
    _choose,
    _collect,
    _different_cards,
    _different_data,
    _old_cards,
    _Part,
    published_model,
)
from tysirai.runs.leaderboard.spec import BoardProtocol
from tysirai.runs.renamed import protocol_hashes
from tysirai.runs.store import Run, RunStore, canonical_hash

__all__ = ["REPORT_SCHEMA", "ReportError", "ReportSpec", "build_report", "load_report"]

REPORT_SCHEMA: Literal["report/1"] = "report/1"
MEAN = "mean"
"""The column of the mean over the averaged datasets."""
HEADER = "% Written by `tysirai report`; do not edit."
"""First line of every file, and how a new build knows that it may replace one."""
_ESCAPES = {c: f"\\{c}" for c in "&%$#_{}"} | {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


class ReportError(ValueError):
    """A report specification is invalid, or its tables cannot be made from the runs."""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = errors
        super().__init__((f"{source}: " if source else "") + "; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Named(_Strict):
    """A row or a column: a name, or a mapping with the name and its label."""

    name: Annotated[str, Field(min_length=1)]
    label: Annotated[str, Field(min_length=1, pattern=r"^[^\r\n]*$")] | None = None

    @model_validator(mode="before")
    @classmethod
    def _from_name(cls, value: Any) -> Any:
        return {"name": value} if isinstance(value, str) else value

    def latex(self, default: str) -> str:
        if self.label is not None:
            return self.label
        return "".join(_ESCAPES.get(c, c) for c in default)


class Row(_Named):
    """A published model pinned to a version (`org/name@v1`)."""

    published: bool = False
    """Read its predictions from `published` of the specification, in place of a run."""

    @field_validator("name")
    @classmethod
    def _pinned(cls, name: str) -> str:
        try:
            ref = parse_ref(name)
        except RefError as exc:
            raise ValueError(str(exc)) from None
        if ref.kind != "logical" or ref.version is None:
            raise ValueError(f"{name!r} is not a published model pinned to a version")
        return name


class Table(_Strict):
    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    """File name of the table, without `.tex`."""
    metric: Annotated[str, Field(min_length=1)]
    digits: Annotated[int, Field(ge=0, le=6)] = 2
    columns: list[_Named] = Field(min_length=1)
    models: list[Row] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct(self) -> Table:
        for what in (self.columns, self.models):
            names = [x.name for x in what]
            if repeated := sorted({n for n in names if names.count(n) > 1}):
                raise ValueError(f"repeated: {repeated}")
        return self


class Published(_Strict):
    """The results of a board on the Hub (`tysirai leaderboard build`), at one commit."""

    dataset: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")]
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]


class ReportSpec(_Strict):
    """A versioned report specification."""

    report: Literal["report/1"]
    protocol: Annotated[str, Field(min_length=1)]
    published: Published | None = None
    tables: list[Table] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> ReportSpec:
        if "@" not in self.protocol:
            raise ValueError(f"the protocol must be pinned to a version, got {self.protocol!r}")
        names = [t.name for t in self.tables]
        if len(set(names)) != len(names):
            raise ValueError(f"repeated tables: {sorted({n for n in names if names.count(n) > 1})}")
        source: dict[str, bool] = {}
        for row in (r for t in self.tables for r in t.models):
            if source.setdefault(row.name, row.published) != row.published:
                raise ValueError(f"{row.name} is `published` in one table and not in another")
        if any(source.values()) and self.published is None:
            raise ValueError("a model is `published`, but no `published` dataset is given")
        return self


def load_report(path: str | Path) -> ReportSpec:
    """Read and validate a report specification; every problem is listed with its field."""
    path = Path(path)
    try:
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ReportError([f"cannot be read: {exc}"], path.name) from None
    try:
        return ReportSpec.model_validate(data)
    except ValidationError as exc:
        raise ReportError(
            [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()],
            path.name,
        ) from None


def _hub_file(published: Published) -> Callable[[str], Path]:
    from huggingface_hub import hf_hub_download

    def fetch(name: str) -> Path:
        return Path(
            hf_hub_download(
                published.dataset, name, repo_type="dataset", revision=published.revision
            )
        )

    return fetch


def _jsonl(path: Path) -> list[dict[str, Any]]:
    # at \n only: splitlines() also cuts at U+2028 inside a text (#808)
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def _score_published(
    names: list[str], part: _Part, labels: Run, fetch: Callable[[str], Path]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The scores per dataset of each model of a published board, computed again with the
    labels of the run `labels`, and the problems found."""
    protocol, problems = part.protocol, []
    if protocol.family != "text":
        # shortcut: text predictions only; add a family when a paper needs it
        return {}, [f"{part.ref}: only text predictions can be read from a published board"]
    board = json.loads(fetch("board.json").read_text(encoding="utf-8"))
    if board.get("protocol") != {"ref": part.ref, "sha256": part.sha}:
        return {}, [f"the published board does not follow {part.ref} with the same content"]
    rows = {f"{r['model']}@{r['version']}": r for r in _jsonl(fetch("results.jsonl"))}
    truth = {
        d.name: {r["sample_id"]: r["label"] for r in labels.predictions(d.name)}
        for d in protocol.datasets
    }
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        if name not in rows:
            problems.append(f"{name}: not on the published board")
            continue
        out[name] = {}
        for entry in protocol.datasets:
            where = f"{name} on {entry.name}"
            records = _jsonl(fetch(f"predictions/{name.replace('@', '/')}/{entry.name}.jsonl"))
            ids = [r["sample_id"] for r in records]
            want = truth[entry.name]
            if len(set(ids)) != len(ids) or set(ids) != set(want):
                problems.append(f"{where}: sample ids are missing, repeated or unknown")
                continue
            if any(not isinstance(r["prediction"], str) for r in records):
                problems.append(f"{where}: a prediction is not a text")
                continue
            scores, _ = score_records(
                protocol, entry, [{**r, "label": want[r["sample_id"]]} for r in records]
            )
            values = {m: scores.get(m) for m in protocol.metrics}
            stated = rows[name]["datasets"].get(entry.name, {})
            if any(
                v is None or not math.isclose(v, stated.get(m, math.nan), abs_tol=1e-9)
                for m, v in values.items()
            ):
                problems.append(f"{where}: the scores are not the ones of the published board")
                continue
            out[name][entry.name] = values
    return out, problems


def _columns(protocol: Protocol) -> dict[str, list[str]]:
    """The datasets behind each column that a table of `protocol` can have; `MEAN` stands for the
    pooled score of the folds."""
    groups = {g: [d.name for d in protocol.datasets if d.group == g] for g in protocol.groups}
    averaged = [d.name for d in protocol.datasets if protocol.groups[d.group].average]
    if _pooled(protocol, averaged):
        groups |= {g: [MEAN] for g, about in protocol.groups.items() if about.average}
        averaged = [MEAN]
    return {
        **({MEAN: averaged} if averaged else {}),
        **{g: names for g, names in groups.items() if names},
        **{d.name: [d.name] for d in protocol.datasets},
    }


def _cells(values: list[float], digits: int, lower: bool) -> list[str]:
    """One column as LaTeX: the best value bold, the second best underlined, both chosen on
    the values as printed."""
    printed = [f"{v:.{digits}f}" for v in values]
    order = sorted({float(p) for p in printed}, reverse=not lower)
    marks = dict(zip(order, (r"\textbf{%s}", r"\underline{%s}"), strict=False))
    return [marks.get(float(p), "%s") % p for p in printed]


def _latex(
    table: Table, scores: dict[str, dict[str, Any]], columns: dict[str, list[str]], notes: list[str]
) -> str:
    cards = cards_named(table.metric)
    scale = 100 if {c.unit for c in cards} == {"share"} else 1  # shares are shown in percent
    lower = any(c.direction == "lower" for c in cards)
    body = []
    for column in table.columns:
        over = columns[column.name]
        means = [
            scale * sum(scores[m.name][d][table.metric] for d in over) / len(over)
            for m in table.models
        ]
        body.append(_cells(means, table.digits, lower))
    symbol = unit_symbol(table.metric)
    unit = f" ({symbol})".replace("°", r"$^\circ$") if symbol else ""
    # a label of the specification is the head as its author wants it
    heads = (c.latex(c.name) + ("" if c.label else unit) for c in table.columns)
    head = ["Model", *heads]
    rows = [
        [m.latex(m.name.split("/")[-1].split("@")[0]), *cells]
        for m, cells in zip(table.models, zip(*body, strict=True), strict=True)
    ]
    lines = [
        HEADER,
        *(f"% {n}" for n in notes),
        rf"\begin{{tabular}}{{l{'r' * len(table.columns)}}}",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule",
        *(" & ".join(r) + r" \\" for r in rows),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def build_report(
    spec: ReportSpec,
    stores: Sequence[RunStore],
    out: str | Path,
    *,
    models: Callable[[str], PublishedModel] | None = None,
    protocol: Protocol | None = None,
    fetch: Callable[[str], Path] | None = None,
) -> list[Path]:
    """Write the tables of `spec` from the runs of `stores` into the folder `out`, one `.tex`
    file each, and give their paths.

    `models` gives the card and files of a published model version (the hosts by default),
    `protocol` replaces the loading of `spec.protocol`, and `fetch` gives a file of the
    published board by its path (the Hub by default).
    """
    out = Path(out)
    protocol = protocol or load_protocol(spec.protocol)
    if protocol.ref != spec.protocol:
        raise ReportError([f"the protocol {protocol.ref} is not {spec.protocol}"])
    sha, accepted = canonical_hash(protocol.identity()), protocol_hashes(protocol)
    part = _Part(BoardProtocol(ref=protocol.ref), protocol, sha, [], accepted=accepted)
    columns = _columns(protocol)
    problems = []
    for table in spec.tables:
        if table.metric not in protocol.metrics:
            problems.append(f"{table.name}: {table.metric!r} is not a metric of {protocol.ref}")
        if unknown := [c.name for c in table.columns if c.name not in columns]:
            problems.append(f"{table.name}: unknown columns {unknown}; known: {list(columns)}")
        path = out / f"{table.name}.tex"
        if path.exists() and not path.read_text(encoding="utf-8", errors="replace").startswith(
            HEADER
        ):
            problems.append(f"{path.name} exists and was not written by this command")
    if problems:
        raise ReportError(problems)

    names = {row.name: row.published for t in spec.tables for row in t.models}
    runs, skipped = _collect(stores)
    chosen: list[tuple[str, PublishedModel, dict[str, Run]]] = []
    for name in (n for n, is_published in names.items() if not is_published):
        try:
            model = (models or published_model)(name)
        except Exception as exc:  # a host error names the model; the report lists all
            problems.append(f"{name}: {exc}")
            continue
        run, why = _choose(name, model, runs, part.ref, part.accepted)
        if run is None:
            problems.append(str(why))
        else:
            chosen.append((name, model, {part.ref: run}))
    problems += _different_data(chosen, [part])
    problems += _different_cards(chosen, [part])
    problems += _old_cards(chosen, [part])
    scores = {name: dict(by[part.ref].metrics["datasets"]) for name, _, by in chosen}
    if columns.get(MEAN) == [MEAN]:  # the folds are of one dataset, so of one group
        for name, _, by in chosen:
            scores[name][MEAN] = next(iter(by[part.ref].metrics["averages"].values()))
    from_board = [n for n, is_published in names.items() if is_published]
    if from_board and spec.published is not None:
        if chosen:
            found, more = _score_published(
                from_board, part, chosen[0][2][part.ref], fetch or _hub_file(spec.published)
            )
            scores |= found
            problems += more
        else:
            problems.append(
                "published predictions have no labels: the report needs a model with a run, "
                "whose predictions hold them"
            )
    if problems:  # a skipped run may be why a model has none
        raise ReportError(problems + [f"skipped {why}" for why in skipped])
    for table in spec.tables:
        needed = {d for c in table.columns for d in columns[c.name]}
        for row in table.models:
            if none := sorted(
                d for d in needed if scores[row.name].get(d, {}).get(table.metric) is None
            ):
                problems.append(f"{table.name}: {row.name} has no {table.metric} on {none}")
    if problems:
        raise ReportError(problems)

    origin = {name: f"run {by[part.ref].id}" for name, _, by in chosen}
    if spec.published is not None:
        source = f"{spec.published.dataset} at {spec.published.revision}"
        origin |= dict.fromkeys(from_board, f"predictions of {source}, scored again")
    texts = {
        t.name: _latex(
            t,
            scores,
            columns,
            [f"{t.metric} on {part.ref}", *(f"{m.name}: {origin[m.name]}" for m in t.models)],
        )
        for t in spec.tables
    }
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in texts.items():
        paths.append(out / f"{name}.tex")
        paths[-1].write_text(text, encoding="utf-8", newline="\n")
    return paths
