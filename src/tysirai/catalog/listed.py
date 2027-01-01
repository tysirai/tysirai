"""The `files` section of a dataset card (`dataset-card/3`): the tree and the list of the files.

A card of the format 3 describes one copy of the official release:

- `files.yaml`, the tree: where the files are, as patterns such as `part{n}/{age}_{gender}_*`;
- the list, for example `manifests/release.tsv.gz`: one line per file, with its size.

The list is readable (`path`, `size`, `sha256`) or hidden (`size`, `code`), for names that hold
personal data or that the license does not allow to publish. The code of a file is the first 16
characters of the SHA-256 of its path, a line break and the SHA-256 of its content, so a scan
recognizes the file on the disk of the user and the public list says nothing about it. A readable
file has a code too, so the scanner knows only codes. A column `split` names the split of a file; a
card with one split needs none.

Built on: pydantic, gzip, re.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import io
import math
import os
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
from itertools import chain, zip_longest
from pathlib import Path
from string import Formatter
from typing import Annotated, Any, Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.core.schema import load_yaml
from tysirai.hosts.integrity import check_relative

__all__ = [
    "Alternative",
    "Archive",
    "DatasetFiles",
    "EarlierVersion",
    "Listed",
    "card_name",
    "disk_name",
    "file_code",
    "name_pattern",
    "read_listed",
    "read_tree",
    "row_code",
]

TREE_FILE = "files.yaml"
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, Field(min_length=1)]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CODE = re.compile(r"[0-9a-f]{16}")
_ODD = re.compile(r'[:*?"<>|]')
_ODD_CODE = re.compile("%(" + "|".join(f"{ord(c):02X}" for c in ':*?"<>|') + ")")
_PIECE = re.compile(r"(\{\w+(?::[1-9][0-9]*)?\}|\*)")
_COLUMNS = {frozenset({"path", "size", "sha256"}), frozenset({"size", "code"})}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


WebAddress = Annotated[str, Field(pattern=r"^https?://")]


class Archive(_Strict):
    """One archive of the official release."""

    url: WebAddress | Annotated[tuple[WebAddress, ...], Field(min_length=2)] | None = None
    """Empty when there is no address any more, or only behind a form. Several addresses are the
    pieces of one archive that its authors cut, in their order; the size and the hash are of the
    whole archive."""
    size: int = Field(gt=0)
    sha256: Sha256


class AlternativeFiles(_Strict):
    """How the files of an alternative are recognized and which sample each belongs to."""

    list: NonEmpty
    """Like the list of the card, relative to it, with one more column: `sample`, the code of the
    file of the card that shows the same sample, empty when there is none."""
    sha256: Sha256
    """Of the list, which is not in the `sha256` section of the card."""
    tree: tuple[NonEmpty, ...] = Field(min_length=1)
    """Path patterns, as in `files.yaml`."""
    samples: tuple[NonEmpty, ...] | None = None
    """For each pattern of `tree`, the path of the file of the card with the same sample: `imdb/*/*`
    for `imdb_crop/*/*`. Then the images can be used without the official ones on the disk."""

    @model_validator(mode="after")
    def _check(self) -> AlternativeFiles:
        def parts(path: str) -> list[str]:
            return sorted(p.partition(":")[0].strip("{}") for p in _PIECE.findall(path))

        if self.samples is not None and [*map(parts, self.samples)] != [*map(parts, self.tree)]:
            raise ValueError("samples: one path for each of tree, with the same parts and stars")
        return self


class Alternative(_Strict):
    """Data of the dataset from somebody other than its authors (`alternatives` of a card), such
    as a copy of files that the official page no longer has. It is never used in place of the
    official files: a user asks for it by name."""

    what: Line
    url: str = Field(pattern=r"^https?://")
    """The page."""
    revision: NonEmpty | None = None
    """The commit of the page that was read, when it has one."""
    by: Line
    """Who gives it, for example `py97, not the authors`."""
    replaces: Line | None = None
    """What the official source no longer has."""
    same_as_official: bool | Literal["unknown"]
    """Whether the files are those of the authors, compared by content."""
    differs: Line | None = None
    license_note: Line | None = None
    archives: dict[NonEmpty, Archive] = Field(default_factory=dict)
    """By file name, for `tysirai data download --alternative`; none when only the page is known."""
    checked: dt.date
    field: NonEmpty | None = None
    """The name of its images as a medium of the samples, for example `image_cropped`."""
    files: AlternativeFiles | None = None

    @model_validator(mode="after")
    def _check(self) -> Alternative:
        if (self.field is None) != (self.files is None):
            raise ValueError("field and files are given together")
        if self.files is not None:
            for path in (self.files.list, *self.files.tree, *(self.files.samples or ())):
                check_relative(path)
        return self


class EarlierVersion(_Strict):
    """An earlier version of the card whose sample ids name the same samples in this one, which
    can have more (`same_samples` of a card)."""

    splits: NonEmpty | None = None
    """The benchmark whose parts have the names of the splits of that version, when they are not
    splits of this card, for example `age/utkface-5splits@v1`."""


class DatasetFiles(_Strict):
    """The `files` section of a card: one copy of the release."""

    format: NonEmpty
    """File format, for example `image-folder` for one image per file."""
    tree: Literal["files.yaml"] = "files.yaml"
    """The folder tree, beside the card; it can also read labels from the names."""
    list: NonEmpty
    """The list of the files, relative to the card."""
    names: Literal["readable", "hidden"]
    hidden_because: Line | None = None
    code: Line | None = None
    """For the reader of a card: how the codes of a hidden list are made."""
    listed: Line | None = None
    """What the list has, when it is not complete."""
    archives: dict[NonEmpty, Archive] = Field(default_factory=dict)
    """The archives of the release, by file name (`tysirai data download`)."""

    @model_validator(mode="after")
    def _check(self) -> DatasetFiles:
        check_relative(self.list)
        if (self.names == "hidden") != (self.hidden_because is not None):
            raise ValueError("hidden_because: given for hidden names, and only for them")
        return self


Column = NonEmpty | list[NonEmpty | list[NonEmpty]]


EXCEL = (".xls", ".xlsx")


class LabelTable(_Strict):
    """How a text file (CSV, TSV), an Excel file, or a table in a MATLAB file, gives labels to the
    images. The columns of an Excel file, and of a text file without a header, are named by their
    letters, `A`, `B`. All sheets of an Excel file are read; a row that names no image, such as a
    title, is passed over."""

    of: NonEmpty
    """The path of the image of a row, for example `images/{split}/{file_name}`: each `{name}` is a
    part of the path of the table, or a column."""
    columns: dict[NonEmpty, Column] = Field(min_length=1)
    """Layer to column, or to a `{part}` of the path of the table. A list of columns gives a list,
    such as a box from `[x1, y1, x2, y2]`, and points are a list of pairs. `C:BT` is all columns
    from one letter to another."""
    rows: Literal["one", "many"] = "one"
    """`many`: an image has several rows, and its labels are lists, such as the votes of people."""
    missing: tuple[str, ...] = ()
    """The texts that mean no value, such as `-1`; an empty cell always does."""
    variable: NonEmpty | None = None
    """Of a `.mat` file: the structure with one field per column."""
    header: bool = True
    """False for a text file whose first line is a row."""
    separator: Literal["comma", "tab", "blanks"] | None = None
    """What is between the columns of a text file, when it is not a comma in a `.csv` file, blanks
    in a `.txt` file without a header, and a tab in others."""
    beside: list[NonEmpty] = Field(default_factory=list)
    """Files without a header whose lines belong to the lines of this one: their columns follow,
    in this order. `{part}` is a part of the path of the table."""
    read: NonEmpty | None = None
    """The function that gives the rows of a file in a format of its own, for example
    `boxes.wider@1`: the bytes to `{name: rows}`, each row the texts of its columns. `of` has the
    `{name}`. An image without a row has empty lists with `rows: many`."""


class TreeEntry(_Strict):
    """One place of the folder tree (`tree` of `files.yaml`)."""

    path: NonEmpty
    """A `{part}` is made of digits, `_` and `-`, unless it is a layer whose values are words;
    `*` is anything inside one name. `{part:2}` has two characters, for names without a separator
    such as `001A02`."""
    field: NonEmpty | list[NonEmpty] | None = None
    """The media or layers that the files hold."""
    labels: Literal["in the name"] | dict[NonEmpty, Column] | None = None
    """`in the name`: the parts with the name of a layer are its labels. Or layer to part, where a
    list of parts gives a list, such as a box from `[x1, y1, x2, y2]`."""
    read: NonEmpty | None = None
    """The function that reads the layer `field` from the file, for example `points.pts@1`. The
    file belongs to the image whose name has the same parts and the same text at each `*`. `file`
    is for a second image of the sample, the medium `field`."""
    table: LabelTable | None = None
    """The file is a table with labels of many images."""
    required: bool = False
    about: Line | None = None

    @model_validator(mode="after")
    def _check(self) -> TreeEntry:
        if self.read is not None and (not isinstance(self.field, str) or self.labels is not None):
            raise ValueError("read: for a file with one layer, named by `field`, and no `labels`")
        if self.table is not None and (self.field or self.labels or self.read):
            raise ValueError("table: its columns name the layers, so no field, labels or read")
        if (table := self.table) is not None and table.read is not None:
            if table.variable or table.separator or table.beside or not table.header:
                raise ValueError("table: `read` gives the rows, so no other option of the file")
            return self
        if self.table is not None and (self.table.variable is None) == self.path.endswith(".mat"):
            raise ValueError("table: `variable` names the structure of a .mat file, of no other")
        if table is not None:
            excel = self.path.endswith(EXCEL)
            if not table.header and (excel or table.variable):
                raise ValueError("table: `header: false` is for a text file")
            if table.separator == "blanks" and table.header:
                raise ValueError("table: `separator: blanks` is for a file with `header: false`")
            if table.beside and table.header:
                raise ValueError("table: `beside` is for text files with `header: false`")
            if excel or not table.header:
                table.columns = {name: _letters(c) for name, c in table.columns.items()}
        return self


def _letters(column: Any) -> Any:
    """A column, with `C:E` as the list `C`, `D`, `E`."""
    if not isinstance(column, str):
        return [_letters(part) for part in column]
    if (ends := re.fullmatch("([A-Z]+):([A-Z]+)", column)) is None:
        return column
    first, last = (
        sum((ord(c) - 64) * 26**i for i, c in enumerate(reversed(e))) for e in ends.groups()
    )
    if first >= last:
        raise ValueError(f"table: {column} is not a range of columns")
    return [_letter(number) for number in range(first, last + 1)]


def _letter(number: int) -> str:
    """The name of a column in Excel: 1 is `A`, 27 is `AA`."""
    letter = ""
    while number:
        number, last = divmod(number - 1, 26)
        letter = chr(65 + last) + letter
    return letter


def name_pattern(text: str, words: Collection[str] = ()) -> re.Pattern[str]:
    """The regular expression of a file name or path with `{part}` and `*`; a part that comes
    again must have the same text. The parts `words` can have letters."""
    out, seen = "", set()
    for piece in _PIECE.split(text):
        if piece == "*":
            out += "([^/]*)"
        elif _PIECE.fullmatch(piece):
            name, _, width = piece[1:-1].partition(":")
            many = f"{{{width}}}" if width else "+?"
            kind = "[^/]" if name in words else "[0-9_-]"
            out += f"(?P={name})" if name in seen else f"(?P<{name}>{kind}{many})"
            seen.add(name)
        else:
            out += re.escape(piece)
    return re.compile(out)


def file_code(path: str, sha256: str) -> str:
    """The code of a file in a hidden list."""
    return hashlib.sha256(f"{path}\n{sha256}".encode()).hexdigest()[:16]


def row_code(sample_id: str) -> str:
    """The code of a row of a dataset in parquet files, in a benchmark."""
    return hashlib.sha256(sample_id.encode()).hexdigest()[:16]


def disk_name(path: str) -> str:
    """The path of a file of a release on this system: Windows cannot write some characters, so a
    colon is `%3A` there."""
    return _ODD.sub(lambda c: f"%{ord(c[0]):02X}", path) if os.name == "nt" else path


def card_name(path: str) -> str:
    """The path in the release of a file on this system, the opposite of `disk_name`."""
    # shortcut: a release with `%3A` in a name is not recognized on Windows, until one has it
    return _ODD_CODE.sub(lambda c: chr(int(c[1], 16)), path) if os.name == "nt" else path


class Files(NamedTuple):
    """The content of a list."""

    names: dict[str, str]
    sizes: dict[str, int]
    splits: dict[str, frozenset[str]]
    samples: dict[str, str]


@dataclass(frozen=True)
class Listed:
    """The files of a card of the format 3, read from its tree and its list. The list can have
    500,000 lines, so it is read when something asks for it: a search over all cards does not."""

    tree: list[TreeEntry]
    read: Callable[[], Files]
    where: tuple[str, str]
    """For an error of the list: the section and the file of the card."""
    patterns: list[tuple[int, re.Pattern[str]]]
    """Of each place of the tree: the number of parts of the path, and its pattern."""
    hidden: bool
    key: str = "files"
    """The variant name of a copy: `files`, or the name of the alternative."""
    sample_paths: tuple[str, ...] = ()
    """Of an alternative: for each place of the tree, the path of the file of the card."""

    @cached_property
    def files(self) -> Files:
        """The content of the list. Raises `CardError`."""
        from tysirai.catalog.cards import CardError

        try:
            return self.read()
        except (OSError, EOFError, ValueError) as exc:  # EOFError: a cut gzip file
            raise CardError([f"{self.where[0]}: {exc}"], self.where[1]) from None

    @property
    def names(self) -> dict[str, str]:
        """Code of each file to its name in a report: the path, or the code when it is hidden."""
        return self.files.names

    @property
    def sizes(self) -> dict[str, int]:
        """Code of each file to its size."""
        return self.files.sizes

    @property
    def splits(self) -> dict[str, frozenset[str]]:
        """Split to the codes of its files."""
        return self.files.splits

    @property
    def samples(self) -> dict[str, str]:
        """Of an alternative: code of each file to the code of the file of the card with its
        sample."""
        return self.files.samples

    def fits(self, path: str) -> bool:
        """Whether a path, relative to the folder of the copy, is a place of the tree."""
        return any(p.fullmatch(path) for _, p in self.patterns)

    def sample_path(self, path: str) -> str | None:
        """The path of the file of the card with the same sample as a file of an alternative."""
        for (_, pattern), rule in zip(self.patterns, self.sample_paths, strict=False):
            if (found := pattern.fullmatch(path)) is not None:
                named = found.groupdict()
                places = set(pattern.groupindex.values())
                stars = iter(t for i, t in enumerate(found.groups(), start=1) if i not in places)
                return "".join(
                    next(stars) if piece == "*"
                    else named[piece[1:-1].partition(":")[0]] if _PIECE.fullmatch(piece)
                    else piece
                    for piece in _PIECE.split(rule)
                )  # fmt: skip
        return None

    def labels(self, path: str, layers: dict[str, Any]) -> dict[str, Any]:
        """The labels in the name of a file, by the first place of the tree that it fits: the
        meaning of a stored value, or a number in the range of the layer. A layer that the place
        does not name is missing. `layers` are those of the card."""
        fits = (
            (entry, found)
            for entry, (_, pattern) in zip(self.tree, self.patterns, strict=True)
            if (found := pattern.fullmatch(path)) is not None
        )
        entry, found = next(fits, (None, None))
        if entry is None or found is None or entry.labels is None:
            return {}
        parts = found.groupdict()
        named = entry.labels if isinstance(entry.labels, dict) else {n: n for n in parts}
        return {
            name: _cell(parts, column, (), name, layers[name], path)
            for name, column in named.items()
            if name in layers
        }

    def tables(self, paths: Iterable[str]) -> dict[str, TreeEntry]:
        """Those of `paths` that are tables with labels."""
        fits = [p for e, (_, p) in zip(self.tree, self.patterns, strict=True) if e.table]
        places = {path: self.place(path) for path in paths if any(p.fullmatch(path) for p in fits)}
        return {p: at[0] for p, at in places.items() if at is not None and at[0].table is not None}

    def table_labels(
        self, root: Path, paths: Iterable[str], images: Iterable[str], layers: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """The labels that the tables `paths` under `root` give to `images`. Raises `ValueError`."""
        out: dict[str, dict[str, Any]] = {image: {} for image in images}
        paths, elsewhere = [*paths], False
        for path, entry in self.tables(paths).items():
            table, found = entry.table, self.place(path)
            assert table is not None and found is not None
            parts: dict[str, str] = dict(t for t in found[1] if isinstance(t, tuple))
            used = {n for _, n, _, _ in Formatter().parse(table.of) if n} - parts.keys()
            used |= {n for c in table.columns.values() for n in _names(c)} - parts.keys()
            rows: Iterable[dict[str, Any]]
            excel = path.endswith(EXCEL)
            if table.read is not None:
                from tysirai.catalog.derived import function

                named = function(table.read)((root / path).read_bytes())
                rows = [{"name": name, **row} for name, found_ in named.items() for row in found_]
                fields = [*{"name": None, **{key: None for row in rows for key in row}}]
                for name in named if table.rows == "many" else ():
                    if (labels := out.get(table.of.format_map({"name": name} | parts))) is not None:
                        labels.update({layer: [] for layer in table.columns})
            elif table.variable is not None:
                fields, rows = _read_mat(root / path, table.variable, used)
            elif excel:
                fields, rows = _read_excel(root / path)
            elif not table.header:
                files = [path, *(p.format_map(parts) for p in table.beside)]
                fields, rows = _read_lines(root, files, table.separator)
            else:
                text = (root / path).read_text(encoding="utf-8-sig")
                rows = csv.DictReader(io.StringIO(text), delimiter=_between(path, table.separator))
                fields = [*(rows.fieldnames or [])]
            if lost := sorted(used - set(fields)):
                raise ValueError(f"{path} has no column {lost}; it has {fields}")
            for number, cells in enumerate(rows, start=1 + table.header):
                row = cells | parts
                image = table.of.format_map(row)
                if (labels := out.get(image)) is None:
                    # an image of another split; one is enough to know that `of` is right
                    elsewhere = elsewhere or (root / disk_name(image)).is_file()
                    continue
                for name, column in table.columns.items():
                    where = f"{path}, " + (f"the row of {image}" if excel else f"line {number}")
                    value = _cell(row, column, table.missing, name, layers[name], where)
                    if table.rows == "many":
                        labels.setdefault(name, []).append(value)
                    elif name in labels:
                        raise ValueError(f"{where}: a second row of an image; write rows: many")
                    else:
                        labels[name] = value
        if out and not elsewhere and not any(out.values()):
            raise ValueError(f"no row of {sorted(self.tables(paths))} names an image: check `of`")
        return out

    def place(self, path: str) -> tuple[TreeEntry, tuple[Any, ...]] | None:
        """The place of the tree that a file has, and its parts and the texts at each `*`, which a
        file with a layer has in common with its image."""
        for entry, (_, pattern) in zip(self.tree, self.patterns, strict=True):
            if (found := pattern.fullmatch(path)) is not None:
                named = set(pattern.groupindex.values())
                stars = [t for i, t in enumerate(found.groups(), start=1) if i not in named]
                return entry, (*sorted(found.groupdict().items()), *stars)
        return None

    def beside(self, images: Iterable[str], others: Iterable[str]) -> dict[str, dict[str, str]]:
        """Of each layer in a file of its own: the image to the file. Raises `ValueError`."""
        out: dict[str, dict[Any, str]] = {
            str(entry.field): {} for entry in self.tree if entry.read is not None
        }
        for path in others if out else ():
            if (found := self.place(path)) is not None and found[0].read is not None:
                files = out[str(found[0].field)]
                if found[1] in files:
                    raise ValueError(f"{files[found[1]]} and {path} have the same parts")
                files[found[1]] = path
        keys = {image: found[1] for image in images if (found := self.place(image)) is not None}
        return {
            field: {image: files[key] for image, key in keys.items() if key in files}
            for field, files in out.items()
        }

    def folder_of(self, path: Path) -> Path | None:
        """The folder of the copy that a file would belong to, by its last names."""
        for count, pattern in self.patterns:
            parts = path.parts
            if len(parts) > count and pattern.fullmatch("/".join(parts[-count:])):
                return Path(*parts[:-count])
        return None

    def found(self, folder: Path) -> Iterator[str]:
        """The files under `folder` that are a place of the tree, sorted."""
        paths = {
            p.relative_to(folder).as_posix()
            for entry in self.tree
            for p in folder.glob(re.sub(r"\*+", "*", _PIECE.sub("*", entry.path)))
            if p.is_file()
        }
        return iter(sorted(p for p in paths if self.fits(p)))


def read_tree(folder: Path, card: str) -> dict[str, Any]:
    """`files.yaml` of a card folder, which must name its card; empty when there is none."""
    path = folder / TREE_FILE
    if not path.is_file():
        return {}
    data = load_yaml(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("files") != "files/1":
        raise ValueError(f"{TREE_FILE}: expected files: files/1")
    if unknown := sorted(set(data) - {"files", "card", "archives", "tree"}):
        raise ValueError(f"{TREE_FILE}: unknown fields {unknown}")
    if data.get("card") != card:
        raise ValueError(f"{TREE_FILE} is of {data.get('card')}, not of {card}")
    return data


def _read_mat(path: Path, variable: str, used: set[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """The fields of a structure in a MATLAB file, and its rows with the fields `used` as text; a
    cell with several numbers, such as a box, is a list of texts."""
    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(f"{path.name} needs scipy: pip install 'tysirai[data]'") from exc
    try:
        found = loadmat(path, squeeze_me=True, variable_names=[variable])
    except NotImplementedError as exc:  # version 7.3 is an HDF5 file
        raise ValueError(f"{path.name}: a MATLAB file before the version 7.3 is expected") from exc
    fields = [
        *((getattr(found.get(variable), "dtype", None) and found[variable].dtype.names) or ())
    ]
    if not fields or found[variable].shape != ():
        raise ValueError(f"{path.name} has no structure {variable!r} with one row per image")
    cells = {f: found[variable][f].item().reshape(-1).tolist() for f in fields if f in used}
    if len({len(c) for c in cells.values()}) > 1:
        raise ValueError(f"{path.name}: the columns {sorted(cells)} have other lengths")
    rows = zip(*cells.values(), strict=True)
    return fields, [dict(zip(cells, map(_mat_text, row), strict=True)) for row in rows]


def _mat_text(cell: Any) -> str | list[str]:
    if (values := getattr(cell, "reshape", None)) is None:
        return str(cell)
    return [str(v) for v in values(-1).tolist()] or ""


def _between(path: str, separator: str | None) -> str:
    comma = separator == "comma" or (separator is None and path.endswith(".csv"))
    return "," if comma else "\t"


def _read_lines(
    root: Path, paths: list[str], separator: str | None
) -> tuple[list[str], list[dict[str, str]]]:
    """The letters of the columns of text files without a header, side by side, and their rows."""
    files: list[list[list[str]]] = []
    for path in paths:
        if not (root / path).is_file():
            raise ValueError(f"{path} is missing")
        lines = (root / path).read_text(encoding="utf-8-sig").splitlines()
        blanks = separator == "blanks" or (separator is None and path.endswith(".txt"))
        reader = csv.reader(lines, delimiter=_between(path, separator))
        files.append([line.split() for line in lines] if blanks else [*reader])
    if len({len(f) for f in files}) > 1:
        raise ValueError(f"{paths} have other numbers of lines: {[len(f) for f in files]}")
    widths = [max(map(len, f), default=0) for f in files]
    for path, file, width in zip(paths, files, widths, strict=True):
        if short := [i for i, row in enumerate(file, start=1) if len(row) != width]:
            raise ValueError(f"{path}, line {short[0]}: a column is missing")
    letters = [_letter(n) for n in range(1, sum(widths) + 1)]
    rows = zip(*files, strict=True)
    return letters, [dict(zip(letters, chain(*row), strict=True)) for row in rows]


def _read_excel(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """The letters of the columns of an Excel file, and the rows of all its sheets as text."""
    try:
        from python_calamine import CalamineError, CalamineWorkbook
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{path.name} needs python-calamine: pip install 'tysirai[data]'"
        ) from exc
    try:
        with CalamineWorkbook.from_path(str(path)) as book:
            sheets = [
                book.get_sheet_by_name(name, load_merged_cells=False).to_python(
                    skip_empty_area=False
                )
                for name in book.sheet_names
            ]
    except CalamineError as exc:
        raise ValueError(f"{path.name} is not a readable Excel file: {exc}") from exc
    rows = [[_excel_text(cell) for cell in row] for sheet in sheets for row in sheet]
    letters = [_letter(n) for n in range(1, max(map(len, rows), default=0) + 1)]
    # a sheet can have fewer columns than the widest one: its missing cells are empty
    return letters, [dict(zip_longest(letters, row, fillvalue="")) for row in rows]


def _excel_text(cell: Any) -> str:
    """Excel has every number as a float: 3.0 is the text `3`."""
    return str(int(cell) if isinstance(cell, float) and cell.is_integer() else cell).strip()


def _names(column: Any) -> list[str]:
    return [column] if isinstance(column, str) else [n for part in column for n in _names(part)]


def _cell(
    row: dict[str, Any], column: Any, missing: tuple[str, ...], name: str, layer: Any, where: str
) -> Any:
    """The label of one row; of several columns, None when one of them has no value."""
    if not isinstance(column, str):
        parts = [_cell(row, part, missing, name, layer, where) for part in column]
        return None if any(part is None for part in parts) else parts
    if (cell := row[column]) is None:
        raise ValueError(f"{where}: a column is missing")
    if isinstance(cell, list):
        return None if {*missing} & {*cell} else [_label(text, name, layer, where) for text in cell]
    return None if cell == "" or cell in missing else _label(cell, name, layer, where)


def _label(text: str, name: str, layer: Any, where: str) -> str | int | float:
    """A label as the card describes it: the meaning of a stored value, a number, or the text."""
    if layer.values is not None:
        if text not in layer.values:
            raise ValueError(f"{where}: {name} is {text!r}, the card has {[*layer.values]}")
        return str(layer.values[text])
    if layer.range is None:
        return text
    low, high = layer.range
    try:
        value = int(text) if text.isdigit() else float(text)
    except ValueError:
        value = math.nan
    if not low <= value <= high:
        raise ValueError(f"{where}: {name} is {text!r}, the card has {low} to {high}")
    return value


def read_listed(
    files: DatasetFiles, path: Path, card: str, splits: dict[str, int], words: Collection[str]
) -> Listed:
    """The tree and the list of the card in the file `path`; `splits` are the splits of the card
    with their sizes, and `words` the layers whose values in a file name can have letters.
    Raises `ValueError` or `OSError`."""
    try:
        data = read_tree(path.parent, card)
    except yaml.YAMLError as exc:
        raise ValueError(f"{TREE_FILE}: {exc}") from None
    tree = [TreeEntry.model_validate(entry) for entry in data.get("tree") or []]
    if not tree:
        raise ValueError(f"{TREE_FILE}: no tree")
    for entry in tree:
        check_relative(entry.path)
    hidden = files.names == "hidden"
    read = partial(_card_files, files, path.parent, splits)
    return Listed(tree, read, ("files", str(path)), _patterns(tree, words), hidden)


def _card_files(files: DatasetFiles, folder: Path, splits: dict[str, int]) -> Files:
    names, sizes, by_split, _ = _read_list(
        folder / files.list, files.names == "hidden", list(splits)
    )
    if files.format == "image-folder":  # one sample per file
        for split, size in splits.items():
            if len(by_split[split]) != size:
                raise ValueError(
                    f"{files.list}: {len(by_split[split])} files of split {split!r}, "
                    f"the card says {size}"
                )
    return Files(names, sizes, {k: frozenset(v) for k, v in by_split.items()}, {})


def read_alternative(key: str, item: Alternative, hidden: bool, card: Path) -> Listed:
    """The tree and the list of an alternative with images; `hidden` is for the names of the card,
    and `card` is its file.
    Raises `ValueError` or `OSError`."""
    assert item.files is not None
    path = card.parent / item.files.list
    if hashlib.sha256(path.read_bytes()).hexdigest() != item.files.sha256:
        raise ValueError(f"{item.files.list} does not match its SHA-256")
    whole = f"alternative {key}"
    tree = [TreeEntry(path=p, field=item.field) for p in item.files.tree]
    where = f"alternatives.{key}", str(card)
    read = partial(_alternative_files, path, hidden, whole)
    return Listed(tree, read, where, _patterns(tree), hidden, key, tuple(item.files.samples or ()))


def _alternative_files(path: Path, hidden: bool, whole: str) -> Files:
    names, sizes, by_split, samples = _read_list(path, hidden, [whole], linked=True)
    return Files(names, sizes, {whole: frozenset(by_split[whole])}, samples)


def _patterns(
    tree: list[TreeEntry], words: Collection[str] = ()
) -> list[tuple[int, re.Pattern[str]]]:
    return [(entry.path.count("/") + 1, name_pattern(entry.path, words)) for entry in tree]


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    """The header and the lines of a TSV, compressed or not."""
    return _table(path.name, path.read_bytes())


def _table(name: str, raw: bytes) -> tuple[list[str], list[list[str]]]:
    header, column = _columns(name, raw)
    return header, [[*line] for line in zip(*column.values(), strict=True)]


def _columns(name: str, raw: bytes) -> tuple[list[str], dict[str, list[str]]]:
    """The header and the columns. The text is split once: line by line takes twice as long."""
    text = (gzip.decompress(raw) if name.endswith(".gz") else raw).decode("utf-8")
    first, *lines = text.splitlines() or [""]
    header = first.split("\t")
    for number, line in enumerate(lines, start=2):
        if line.count("\t") != len(header) - 1:
            raise ValueError(f"{name}: line {number}: expected {len(header)} columns")
    cells = "\t".join(lines).split("\t") if lines else []
    return header, {key: cells[i :: len(header)] for i, key in enumerate(header)}


def _read_list(
    path: Path, hidden: bool, splits: list[str], linked: bool = False
) -> tuple[dict[str, str], dict[str, int], dict[str, set[str]], dict[str, str]]:
    """Of a list: code to name, code to size, split to codes, and code to `sample` if `linked`."""
    return _parse_list(path.name, path.read_bytes(), hidden, tuple(splits), linked)


def _repeated(values: Sequence[str]) -> int:
    """The line of the first value that an earlier line has too; an empty one does not count."""
    seen: set[str] = set()
    for line, value in enumerate(values, start=2):
        if value and value in seen:
            return line
        seen.add(value)
    raise AssertionError("no value is repeated")


@lru_cache(maxsize=4)  # one load reads the card more than once, and a list can have 300,000 lines
def _parse_list(
    file: str, raw: bytes, hidden: bool, splits: tuple[str, ...], linked: bool
) -> tuple[dict[str, str], dict[str, int], dict[str, set[str]], dict[str, str]]:
    header, column = _columns(file, raw)
    if linked != ("sample" in header):
        raise ValueError(f"{file}: the column sample is for the list of an alternative")
    columns = frozenset(header) - {"split", "sample"}
    if columns not in _COLUMNS or len(set(header)) != len(header) or ("code" in columns) != hidden:
        want = "size, code" if hidden else "path, size, sha256"
        raise ValueError(f"{file}: expected the columns {want}, and split if needed")
    if "split" not in header and len(splits) != 1:
        raise ValueError(f"{file}: a card with several splits needs the column split")
    form, keys = (_CODE, column["code"]) if hidden else (_SHA256, column["sha256"])
    if not (all(map(form.fullmatch, keys)) and all(map(str.isdigit, column["size"]))):
        good = [
            form.fullmatch(k) and n.isdigit() for k, n in zip(keys, column["size"], strict=True)
        ]
        line = next(i for i, fine in enumerate(good, start=2) if not fine)
        what = "a code of 16 characters" if hidden else "a SHA-256"
        raise ValueError(f"{file}: line {line}: not a size and {what}")
    paths = keys if hidden else column["path"]
    if not hidden:
        for path in paths:
            check_relative(path)
    codes = keys if hidden else [*map(file_code, paths, keys)]
    names = dict(zip(codes, paths, strict=True))
    if len(names) < len(codes):
        raise ValueError(f"{file}: line {_repeated(codes)}: the file is listed twice")
    linked_to = column.get("sample", ())
    samples = {code: sample for code, sample in zip(codes, linked_to, strict=False) if sample}
    if len({*samples.values()}) < len(samples):
        raise ValueError(f"{file}: line {_repeated(linked_to)}: another file has the same sample")
    by_split: dict[str, set[str]] = {s: set() for s in splits}
    if "split" not in column:
        by_split[splits[0]].update(codes)
    elif unknown := {*column["split"]} - by_split.keys() - {""}:
        line = min(column["split"].index(s) for s in unknown)
        raise ValueError(
            f"{file}: line {line + 2}: the card has no split {column['split'][line]!r}"
        )
    else:
        for code, split in zip(codes, column["split"], strict=True):
            if split:  # a file of no split, such as a file of labels, has an empty one
                by_split[split].add(code)
    sizes = dict(zip(codes, map(int, column["size"]), strict=True))
    return names, sizes, by_split, samples
