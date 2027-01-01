"""Labels in CSV files, and a second image of a sample."""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
import yaml
from test_listed_cards import catalog, sha, write  # noqa: F401  (fixture)

from tysirai import service
from tysirai.catalog.cards import CardError, DatasetCard
from tysirai.catalog.listed import TreeEntry, file_code
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.functions import (
    age_of_matlab_date,
    crop_box,
    read_nih14,
    read_wider,
    read_wider_subset,
)
from tysirai.data.loaders import DataNotFoundError, load_dataset
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import load_protocol

NAME = "lab/Tables@v1"
MEAN = "file,real,mean,sex\n1.png,20,21.5,m\n2.png,30,29,\n"
VOTES = "file,vote,who\n1.png,20,33\n2.png,29,-1\n1.png,23,\n"
TREE: list[dict[str, Any]] = [
    {"path": "{split}/{n}.png", "field": "image"},
    {"path": "{split}/{n}.png_face.png", "field": "image_face", "read": "file"},
    {
        "path": "mean_{split}.csv",
        "table": {
            "of": "{split}/{file}",
            "columns": {"age": "real", "apparent": "mean", "gender": "sex"},
        },
    },
    {
        "path": "votes_{split}.csv",
        "table": {
            "of": "{split}/{file}",
            "rows": "many",
            "missing": ["-1"],
            "columns": {"votes": "vote", "voter_age": "who"},
        },
    },
]


def build(folder: Path, root: Path, base: dict[str, Any], **change: Any) -> None:
    """The card and the data: splits `train` and `test` with two images each."""
    image = pytest.importorskip("PIL.Image")
    files: dict[str, tuple[str, bytes]] = {}
    for split in ("train", "test"):
        for n in (1, 2):
            for name, size in ((f"{n}.png", 8), (f"{n}.png_face.png", 4)):
                buffer = io.BytesIO()
                image.new("RGB", (size, size), (n, n, len(split))).save(buffer, "PNG")
                files[f"{split}/{name}"] = ("" if "face" in name else split, buffer.getvalue())
        files[f"mean_{split}.csv"] = ("", change.get("mean", MEAN).encode())
        files[f"votes_{split}.csv"] = ("", VOTES.encode())
    files |= {path: ("", data) for path, data in change.get("more", {}).items()}
    rows = ["split\tpath\tsize\tsha256"]
    for path, (split, data) in files.items():
        write(root / path, data)
        rows.append(f"{split}\t{path}\t{len(data)}\t{sha(data)}")
    listed = write(folder / "manifests/release.tsv.gz", gzip.compress("\n".join(rows).encode()))
    tree = write(
        folder / "files.yaml", {"files": "files/1", "card": NAME, "tree": change.get("tree", TREE)}
    )
    number = {"scheme": "years", "range": [0, 100]}
    layers = {
        "age": {"type": "age.real"} | number,
        "apparent": {"type": "age.apparent"} | number,
        "gender": {"type": "face.gender", "scheme": "s", "values": {"m": "male", "f": "female"}},
        "votes": {"type": "age.votes"} | number,
        "voter_age": {"type": "age.voter_age"} | number,
        "box": {"type": "det.boxes", "scheme": "pixels", "range": [-10, 10]},
        "points": {"type": "face.points", "scheme": "pixels", "range": [-10, 10]},
    }
    card = base | {
        "name": "lab/Tables",
        "version": "v1",
        "samples": {"id": "{path}", "media": {"image": "image", "image_face": "image"}},
        "layers": layers,
        "splits": {"train": {"size": 2}, "test": {"size": 2}},
        "files": {
            "format": "image-folder", "list": "manifests/release.tsv.gz", "names": "readable",
        },
        "sha256": {"files.yaml": tree, "manifests/release.tsv.gz": listed},
    }  # fmt: skip
    write(folder / "card.yaml", card)


@pytest.fixture
def where(catalog: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    pytest.importorskip("datasets")
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    base = yaml.safe_load((catalog / "Toy/card.yaml").read_text(encoding="utf-8"))
    return catalog / "Tables", tmp_path / "tables", base


def test_labels_and_lists_from_tables(where: Any) -> None:
    build(*where)
    (copy,) = service.data_scan([where[1]])["copies"]
    assert sorted(copy["splits_ok"]) == ["test", "train"] and copy["extra"] == []
    one, two = load_dataset(NAME, "test")
    assert (one["age"], one["apparent"], one["gender"]) == (20, 21.5, "male")
    assert (two["age"], two["apparent"], two["gender"]) == (30, 29.0, None)
    assert (one["votes"], one["voter_age"]) == ([20, 23], [33, None])
    assert (two["votes"], two["voter_age"]) == ([29], [None])
    assert (one["image"].size, one["image_face"].size) == ((8, 8), (4, 4))
    both = load_dataset([NAME, NAME], ["train", "test"], needs=["age"])
    assert both["age"][:] == [20, 30, 20, 30]
    with pytest.raises(ValueError, match="one split for each"):
        load_dataset([NAME, NAME], ["train"])
    with pytest.raises(ValueError, match="list of datasets"):
        load_dataset(NAME, ["train", "test"])


def test_a_table_in_a_matlab_file(where: Any) -> None:
    savemat = pytest.importorskip("scipy.io").savemat
    images = {
        "file": np.array(["1.png", "2.png"], dtype=object),
        "years": np.array([20, 30], np.uint8),
        "mean": np.array([21.5, np.nan]),
        "place": np.array([[1.5, 2, 3, 4], [1, 2, 3, np.inf]], dtype=object),
    }
    images["place"] = np.array([np.array(p, float) for p in images["place"]] + [0], object)[:2]
    buffer = io.BytesIO()
    savemat(buffer, {"images": images, "other": [1, 2]})
    table = {"of": "{split}/{file}", "variable": "images", "missing": ["nan", "inf"]}
    columns = {"age": "years", "apparent": "mean", "box": "place"}
    entry = {"path": "labels_{split}.mat", "table": table | {"columns": columns}}
    more = {"labels_test.mat": buffer.getvalue()}
    build(*where, tree=[*TREE[:2], entry], more=more)
    service.data_scan([where[1]])
    one, two = load_dataset(NAME, "test")
    assert (one["age"], one["apparent"], two["age"], two["apparent"]) == (20, 21.5, 30, None)
    assert (one["box"], two["box"]) == ([1.5, 2, 3, 4], None)
    for change, error in (
        ({"variable": "pictures"}, "no structure 'pictures'"),
        ({"variable": "other"}, "no structure 'other'"),
        ({"columns": {"age": "months"}}, r"no column \['months'\]; it has \['file', 'years'"),
    ):
        wrong = entry | {"table": entry["table"] | change}
        build(*where, tree=[*TREE[:2], wrong], more=more)
        service.data_scan([where[1]])
        with pytest.raises(DataNotFoundError, match=error):
            load_dataset(NAME, "test")
    with pytest.raises(ValueError, match="structure of a"):
        TreeEntry.model_validate(entry | {"path": "labels.csv"})


def test_the_age_on_a_matlab_date() -> None:
    birth = 723672  # 6 May 1981
    assert [age_of_matlab_date(birth, y) for y in (1980, 1981, 2010, 2099)] == [None, 0, 29, None]
    assert age_of_matlab_date(birth + 90, 2010) == 28 and age_of_matlab_date(0, 2010) is None


def excel(*sheets: list[list[Any]]) -> bytes:
    """A small `.xlsx`: a zip of XML files."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    buffer, names, links = io.BytesIO(), "", ""
    with zipfile.ZipFile(buffer, "w") as book:
        for i, sheet in enumerate(sheets, start=1):
            rows = ""
            for y, row in enumerate(sheet, start=1):
                rows += f'<row r="{y}">'
                for x, value in enumerate(row):
                    if isinstance(value, str):
                        text = f'r="{chr(65 + x)}{y}" t="inlineStr"><is><t>{value}</t></is>'
                    elif value is not None:
                        text = f'r="{chr(65 + x)}{y}"><v>{value}</v>'
                    rows += "" if value is None else f"<c {text}</c>"
                rows += "</row>"
            data = f'<worksheet xmlns="{main}"><sheetData>{rows}</sheetData></worksheet>'
            book.writestr(f"xl/worksheets/sheet{i}.xml", data)
            names += f'<sheet name="s{i}" sheetId="{i}" r:id="r{i}"/>'
            links += (
                f'<Relationship Id="r{i}" Type="{office}/worksheet"'
                f' Target="worksheets/sheet{i}.xml"/>'
            )
        book.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{office}"><sheets>{names}</sheets></workbook>',
        )
        package = "http://schemas.openxmlformats.org/package/2006/relationships"
        root = f'<Relationship Id="r1" Type="{office}/officeDocument" Target="xl/workbook.xml"/>'
        for path, inside in (("_rels/.rels", root), ("xl/_rels/workbook.xml.rels", links)):
            book.writestr(path, f'<Relationships xmlns="{package}">{inside}</Relationships>')
    return buffer.getvalue()


def test_a_table_in_an_excel_file(where: Any) -> None:
    pytest.importorskip("python_calamine")
    first = [["A title"], [None, None, "Age", "Mean"], ["1.png ", None, 20, 21.5]]
    second = [["2.png", None, 30]]  # another sheet, with fewer columns
    table = {"of": "{split}/{A}", "columns": {"age": "C", "apparent": "D"}}
    entry = {"path": "labels_{split}.xlsx", "table": table}
    tree = [*TREE[:2], entry]
    build(*where, tree=tree, more={"labels_test.xlsx": excel(first, second)})
    service.data_scan([where[1]])
    one, two = load_dataset(NAME, "test")
    assert (one["age"], one["apparent"], two["age"], two["apparent"]) == (20, 21.5, 30, None)
    for data, error in (
        (excel([["1.png"]]), r"no column \['C', 'D'\]; it has \['A'\]"),
        (excel([["1.png", None, 999, 1]]), "the row of test/1.png: age is '999'"),
        (excel(first, first), "a second row"),
        (b"no workbook", "not a readable Excel file"),
    ):
        build(*where, tree=tree, more={"labels_test.xlsx": data})
        service.data_scan([where[1]])
        with pytest.raises(DataNotFoundError, match=error):
            load_dataset(NAME, "test")


def test_text_files_without_a_header(where: Any) -> None:
    table = {"of": "{split}/{A}", "header": False, "beside": ["l/{split}_age.txt", "l/{split}.txt"]}
    entry = {
        "path": "l/{split}_name.txt",
        "table": table | {"columns": {"age": "B", "votes": "C:E"}},
    }
    tree = [*TREE[:2], entry, *({"path": path} for path in table["beside"])]
    more = {
        "l/test_name.txt": b"1.png\n2.png\n", "l/test_age.txt": b"20\n30\n",
        "l/test.txt": b"1 2 3\n4 5.5 6\n",
    }  # fmt: skip
    build(*where, tree=tree, more=more)
    (copy,) = service.data_scan([where[1]])["copies"]
    assert copy["extra"] == []
    one, two = load_dataset(NAME, "test", needs=["age", "votes"])
    assert (one["age"], one["votes"], two["age"], two["votes"]) == (20, [1, 2, 3], 30, [4, 5.5, 6])
    for change, error in (
        ({"l/test_age.txt": b"20\n"}, r"other numbers of lines: \[2, 1, 2\]"),
        ({"l/test.txt": b"1 2 3\n4 5\n"}, r"l/test\.txt, line 2: a column is missing"),
        ({"l/test_age.txt": b"20\n999\n"}, "line 2: age is '999'"),
    ):
        build(*where, tree=tree, more=more | change)
        service.data_scan([where[1]])
        with pytest.raises(DataNotFoundError, match=error):
            load_dataset(NAME, "test")
    for wrong, error in (
        ({"path": "l.xlsx"}, "is for a text file"),
        ({"table": entry["table"] | {"header": True}}, "beside"),
        ({"table": entry["table"] | {"header": True, "separator": "blanks"}}, "blanks"),
        ({"table": entry["table"] | {"columns": {"votes": "E:C"}}}, "not a range"),
    ):
        with pytest.raises(ValueError, match=error):
            TreeEntry.model_validate(entry | wrong)
    wide = {"path": "a.xls", "table": {"of": "{A}", "columns": {"votes": "Y:AB"}}}
    found = TreeEntry.model_validate(wide).table
    assert found is not None and found.columns == {"votes": ["Y", "Z", "AA", "AB"]}


@pytest.mark.parametrize(
    ("separator", "path", "text"),
    [("blanks", "a.csv", "1.png 20"), ("comma", "a.txt", "1.png,20"), (None, "a.csv", "1.png,20"),
     (None, "a.txt", "1.png 20"), (None, "a.tsv", "1.png\t20"), ("tab", "a.csv", "1.png\t20")],
)  # fmt: skip
def test_what_is_between_the_columns(where: Any, separator: str, path: str, text: str) -> None:
    table = {"of": "test/{A}", "header": False, "separator": separator, "columns": {"age": "B"}}
    build(*where, tree=[*TREE[:2], {"path": path, "table": table}], more={path: text.encode()})
    service.data_scan([where[1]])
    assert load_dataset(NAME, "test", needs=["age"])["age"][:] == [20, None]


def test_a_file_in_a_format_of_its_own(where: Any) -> None:
    faces = "1.png\n2\n1 2 3 4 0 0 0 0 0 0 \n5 6 7 0 2 0 0 1 0 0 \n2.png\n0\n0 0 0 0 0 0 0 0 0 0 \n"
    table = {
        "read": "boxes.wider@1",
        "of": "{split}/{name}",
        "rows": "many",
        "columns": {"box": ["x", "y", "w", "h"], "votes": "blur"},
    }
    tree = [TREE[0], TREE[1], {"path": "faces_{split}.txt", "table": table}]
    build(*where, tree=tree, more={"faces_train.txt": faces.encode()})
    service.data_scan([where[1]])
    data = load_dataset(NAME, "train", needs=["box", "votes"])
    assert data["box"] == [[[1, 2, 3, 4], [5, 6, 7, 0]], []]  # no face: empty, not missing
    assert data["votes"] == [[0, 2], []]
    each = load_dataset(NAME, "train", needs=["box"], each=["box"])
    assert each["box"] == [[1, 2, 3, 4], [5, 6, 7, 0]]
    assert load_dataset(NAME, "test")["sample_id"] == ["test/1.png", "test/2.png"]  # no labels

    with pytest.raises(ValueError, match="no other option"):
        TreeEntry.model_validate({"path": "a.txt", "table": table | {"header": False}})
    for wrong in ("1.png\n2\n1 2 3 4 0 0 0 0 0 0\n", "1.png\n1\n1 2 3\n", "1.png\n"):
        with pytest.raises(ValueError, match=r"1\.png: not"):
            read_wider(wrong.encode())


def test_several_names_in_one_cell(where: Any, tmp_path: Path) -> None:
    from tysirai.packs.cxr import NIH14_FINDINGS
    from tysirai.packs.cxr import read_nih14 as by_the_pack

    head = "Image Index,Finding Labels,Follow-up #\n"
    text = f"{head}1.png,Hernia|Atelectasis,0\n2.png,No Finding,1\n"
    columns = {"votes": [*NIH14_FINDINGS]}
    table = {"read": "findings.nih14@1", "of": "test/{name}", "columns": columns}
    tree = [*TREE[:2], {"path": "Data_Entry_2017_v2020.csv", "table": table}]
    build(*where, tree=tree, more={"Data_Entry_2017_v2020.csv": text.encode()})
    service.data_scan([where[1]])
    found = load_dataset(NAME, "test", needs=["votes"])["votes"][:]
    assert found == [[1, *[0] * 12, 1], [0] * 14]

    write(tmp_path / "copy/Data_Entry_2017_v2020.csv", text.encode())
    old = by_the_pack(tmp_path / "copy", ["1.png", "2.png"])  # the reader of the card today
    assert found == [old["1.png"]["findings"], old["2.png"]["findings"]]

    assert len(read_nih14(f"{text}2.png,No Finding,2\n".encode())["2.png"]) == 1
    for wrong, error in (
        ("3.png,Mass|Flu,0\n", r"3\.png: unexpected"),
        ("3.png,Mass|No Finding,0\n", r"3\.png: unexpected"),
        ("3.png,,0\n", r"3\.png: unexpected"),
        ("2.png,Mass,0\n", r"2\.png: two rows"),
    ):
        with pytest.raises(ValueError, match=error):
            read_nih14((text + wrong).encode())


@register_node("labeltabletest.Findings@1")
class Findings(Node):
    """Two scores of an image, both higher for the darker one."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 2, semantic="multilabel.probs")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        grey = torch.stack([image[0].float().mean() for image in inputs["images"]])
        return {"probs": torch.stack([1 - grey / 10] * 2, dim=1)}


def test_a_protocol_with_several_labels_for_an_image(where: Any) -> None:
    text = "Image Index,Finding Labels\n1.png,Hernia\n2.png,Mass\n"
    columns = {"votes": ["Hernia", "Mass"]}
    table = {"read": "findings.nih14@1", "of": "test/{name}", "columns": columns}
    tree = [*TREE[:2], {"path": "findings.csv", "table": table}]
    build(*where, tree=tree, more={"findings.csv": text.encode()})
    entry = {
        "data": {"split": "test"}, "inputs": {"images": "image"}, "target": "votes", "task": "t",
        "prediction": "multilabel:probs", "classes": ["Hernia", "Mass"],
        "metrics": ["auroc_mean", "auroc_hernia", "auroc_mass"],
    }  # fmt: skip
    beside = {"protocols": "protocols/1", "dataset": NAME, "findings@v1": entry}
    write(where[0] / "protocols.yaml", beside)
    service.data_scan([where[1]])
    graph = {
        "schema": "graph/1", "inputs": {"images": "image"},
        "nodes": {"m": {"type": "labeltabletest.Findings@1", "inputs": {"images": "images"}}},
        "outputs": {"multilabel:probs": "m:probs"},
    }  # fmt: skip
    protocol = load_protocol("lab/Tables/findings@v1")
    assert protocol.is_multilabel and not protocol.is_multiclass
    scores = evaluate(GraphModel(graph), protocol, device="cpu").metrics["datasets"]["test"]
    want = {"auroc_hernia": 1.0, "auroc_mass": 0.0, "auroc_mean": 0.5}  # image 1 is the darker
    assert {k: scores[k] for k in want} == pytest.approx(want)


def test_the_faces_of_a_subset_of_wider_face() -> None:
    savemat = pytest.importorskip("scipy.io").savemat

    def cells(*items: Any) -> Any:
        out = np.empty((len(items), 1), dtype=object)
        out[:, 0] = items
        return out

    buffer = io.BytesIO()
    lists = cells(np.array([[1], [4]]), np.zeros((0, 1)))
    names = {"event_list": cells("0--Parade"), "file_list": cells(cells("a", "b"))}
    savemat(buffer, {**names, "gt_list": cells(lists)})
    found = read_wider_subset(buffer.getvalue())
    assert found == {"0--Parade/a": [{"index": "0"}, {"index": "3"}], "0--Parade/b": []}


def test_a_label_from_several_parts_of_a_name(where: Any) -> None:
    labels = {"age": "n", "box": ["n", "n", "n", "n"], "points": [["n", "n"]]}
    build(*where, tree=[TREE[0] | {"labels": labels}, TREE[1]])
    service.data_scan([where[1]])
    two = load_dataset(NAME, "test")[1]
    assert (two["age"], two["box"], two["points"]) == (2, [2, 2, 2, 2], [[2, 2]])


def test_labels_of_a_table_with_the_images_of_an_alternative(where: Any, tmp_path: Path) -> None:
    build(*where)
    folder, root, _ = where
    rows = ["path\tsize\tsha256\tsample"]
    for n in (1, 2):
        data = (root / f"test/{n}.png_face.png").read_bytes()
        write(tmp_path / f"crops/crops/{n}.png", data)
        sample = file_code(f"test/{n}.png", sha((root / f"test/{n}.png").read_bytes()))
        rows.append(f"crops/{n}.png\t{len(data)}\t{sha(data)}\t{sample}")
    listed = write(folder / "manifests/crops.tsv.gz", gzip.compress("\n".join(rows).encode()))
    files = {"list": "manifests/crops.tsv.gz", "sha256": listed, "tree": ["crops/{n}.png"]}
    about = {"what": "crops", "url": "https://example.net", "by": "somebody", "files": files}
    about |= {"same_as_official": False, "checked": "2026-12-30", "field": "image_cropped"}
    card = yaml.safe_load((folder / "card.yaml").read_text(encoding="utf-8"))
    write(folder / "card.yaml", card | {"alternatives": {"crops": about}})
    service.data_scan([root, tmp_path / "crops"])
    one, two = load_dataset(NAME, "test", needs=["image_cropped", "votes"])
    assert (one["image_cropped"].size, one["votes"], two["votes"]) == ((4, 4), [20, 23], [29])
    assert "image_face" not in one and "age" not in one  # nobody asked for its table
    for image in root.glob("*/*.png"):  # the list has the names, so the tables are enough
        image.unlink()
    service.data_scan([root])
    alone = load_dataset(NAME, "test", needs=["image_cropped", "votes"])
    assert (alone["sample_id"][:], alone["votes"][:]) == (
        ["test/1.png", "test/2.png"],
        [[20, 23], [29]],
    )
    with pytest.raises(DataNotFoundError, match="has all the files of 'test' \\(0 of 2\\)"):
        load_dataset(NAME, "test", needs=["image", "votes"])


def test_a_label_of_several_columns(where: Any) -> None:
    text = "file,x1,y1,x2,y2\n1.png,-1,2,5.5,6\n2.png,1,,3,4\n"
    columns = {"box": ["x1", "y1", "x2", "y2"], "points": [["x1", "y1"], ["x2", "y2"]]}
    entry = {"path": "box_{split}.csv", "table": {"of": "{split}/{file}", "columns": columns}}
    build(*where, tree=[*TREE[:2], entry], more={"box_test.csv": text.encode()})
    service.data_scan([where[1]])
    one, two = load_dataset(NAME, "test")
    assert (one["box"], one["points"]) == ([-1, 2, 5.5, 6], [[-1, 2], [5.5, 6]])
    assert two["box"] is None and two["points"] is None
    crop = crop_box(one["image"], one["box"], margin=0)
    assert crop.size == (7, 4) and crop.getpixel((0, 0)) == (0, 0, 0) != crop.getpixel((2, 0))
    small = crop_box(one["image"], one["box"], margin=0, largest=4)
    assert small.size == (4, 4) and small.getpixel((3, 0)) == (0, 0, 0) != small.getpixel((3, 1))
    with pytest.raises(ValueError, match="not a box"):
        crop_box(one["image"], [3, 1, 2, 4])


def test_an_overlap_compares_the_first_image(where: Any) -> None:
    pytest.importorskip("imagehash")
    from tysirai.data.overlap import _read

    build(*where)
    service.data_scan([where[1]])
    head, hashes = _read(NAME, "test")
    assert head["n"] == 2 and hashes.ids == ["test/1.png", "test/2.png"]


def test_a_missing_table_or_second_image(where: Any) -> None:
    build(*where)
    (where[1] / "votes_test.csv").unlink()
    (where[1] / "test/2.png_face.png").unlink()
    service.data_scan([where[1]])
    assert [r["image_face"] is None for r in load_dataset(NAME, "test")] == [False, True]
    assert len(load_dataset(NAME, "test", needs=["image_face"], missing="drop")) == 1
    assert load_dataset(NAME, "test", needs=["age"])["age"][:] == [20, 30]
    with pytest.raises(DataNotFoundError, match=r"votes_test\.csv.*missing"):
        load_dataset(NAME, "test", needs=["votes"])


@pytest.mark.parametrize(
    ("mean", "error"),
    [
        (MEAN + "1.png,20,21,m\n", "line 4: a second row"),
        (MEAN.replace("30,", "130,"), "line 3: age is '130'"),
        (MEAN.replace("30,", "nan,"), "line 3: age is 'nan'"),
        (MEAN.replace("21.5,m", "21.5,x"), "line 2: gender is 'x'"),
        (MEAN.replace("real", "years"), "no column.*real"),
        (MEAN.replace(",29,", ""), "line 3: a column is missing"),
    ],
)
def test_wrong_tables(where: Any, mean: str, error: str) -> None:
    build(*where, mean=mean)
    service.data_scan([where[1]])
    with pytest.raises(DataNotFoundError, match=error):
        load_dataset(NAME, "train")


def test_wrong_places(where: Any) -> None:
    table = TREE[2] | {"table": TREE[2]["table"] | {"of": "images/{file}"}}
    build(*where, tree=[*TREE[:2], table])
    service.data_scan([where[1]])
    with pytest.raises(DataNotFoundError, match="check `of`"):
        load_dataset(NAME, "train")
    table = {"path": "mean_{split}.csv", "table": {"of": "{file}", "columns": {"height": "real"}}}
    build(*where, tree=[TREE[0], table])
    with pytest.raises(CardError, match=r"no layers.*height"):
        DatasetCard.load(where[0] / "card.yaml")
    with pytest.raises(ValueError, match="columns name the layers"):
        TreeEntry.model_validate(table | {"field": "age"})


def test_a_sample_for_each_item_of_a_list(where: Any, tmp_path: Path) -> None:
    build(*where)
    service.data_scan([where[1]])
    whole = load_dataset(NAME, "test")
    assert whole["votes"][:] == [[20, 23], [29]]
    each = ["votes", "voter_age"]
    data = load_dataset(NAME, "test", each=each)
    assert data["sample_id"][:] == ["test/1.png#0", "test/1.png#1", "test/2.png#0"]
    assert (data["votes"][:], data["voter_age"][:]) == ([20, 23, 29], [33, None, None])
    assert data["age"][:] == [20, 20, 30] and data[1]["image"].getpixel((0, 0)) == (1, 1, 4)
    for seed in range(5):  # the items of one image are in one part
        try:
            parts = load_dataset(NAME, "test", each=each, parts={"a": 0.5, "b": 0.5}, seed=seed)
        except ValueError:  # both images in one part
            continue
        assert sorted(map(len, parts.values())) == [1, 2]
    with pytest.raises(ValueError, match="one value per sample"):
        load_dataset(NAME, "test", each=["age"])

    file = tmp_path / "my.yaml"
    entry = {
        "data": {"split": "test", "each": each, "where": {"votes": [21, 40]}},
        "inputs": {"images": "image"},
        "target": "votes",
    }
    write(file, {"protocols": "protocols/1", "dataset": NAME, "voters@v1": entry})
    mine = load_dataset(str(file), "test")
    assert mine.column_names == ["sample_id", "image", "votes"]
    assert (mine["sample_id"][:], mine["votes"][:]) == (["test/1.png#1", "test/2.png#0"], [23, 29])
    sets = service.protocol_check(str(file))["sets"]
    assert (sets["test"]["samples"], sets["test"]["split"]) == (
        2,
        ["test?each=votes,voter_age&where.votes=21..40"],
    )


def test_a_label_in_the_name_of_a_table(where: Any) -> None:
    tree = [
        TREE[0],
        {
            "path": "from_{gender}_{split}.csv",
            "table": {"of": "{split}/{file}", "columns": {"age": "real", "gender": "gender"}},
        },
    ]
    more = {
        f"from_{g}_{split}.csv": f"file,real\n{n}.png,{30 + n}\n".encode()
        for n, g in ((1, "m"), (2, "f"))
        for split in ("train", "test")
    }
    build(*where, tree=tree, more=more)
    service.data_scan([where[1]])
    data = load_dataset(NAME, "test")
    assert (data["age"][:], data["gender"][:]) == ([31, 32], ["male", "female"])
