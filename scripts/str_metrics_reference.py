"""Reference values of the DTR STR metrics, for the tests of `tysirai.eval.metrics.text`.

The DTR (DeepTextRecognition) source is not distributed with TysirAI. Set `DTR_SRC` to the
`DeepTextRecognition` package folder (or to a folder inside the DTR repository) and run this
script in an environment that has `nltk`:

    DTR_SRC=... python scripts/str_metrics_reference.py     # writes tests/fixtures/str/metrics.json

The script imports `alnum` and `ned` from DTR's `scripts/paper_data.py`, the functions that
computed every number of the DTR study (word accuracy on lowercase `[a-z0-9]` strings, and
1 - NED with `nltk.edit_distance` on the same strings), and records their values on fixed
prediction and label pairs: case, punctuation, empty strings, accents, other scripts, digits,
long and very different strings.

Built on: json.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "str" / "metrics.json"

CASES = [
    ("PRIVATE", "PRIVATE"),
    ("private", "PRIVATE"),
    ("Private", "PRIVATE"),
    ("PRIVAT", "PRIVATE"),
    ("PRIVATTE", "PRIVATE"),
    ("PRlVATE", "PRIVATE"),
    ("", "PRIVATE"),
    ("PRIVATE", ""),
    ("", ""),
    ("", "!!"),
    ("!", "?"),
    ("a", "!!"),
    ("molly's", "MOLLYS"),
    ("mollys", "molly's"),
    ("Statale J.C.", 'Statale"J.C.'),
    ("royal tea", "royaltea"),
    ("café", "CAFE"),
    ("cafe", "café"),
    ("CAFÉ", "café"),
    ("Straße", "STRASSE"),
    ("İstanbul", "istanbul"),
    ("东京", "东京"),
    ("东京1", "1"),
    ("0", "10"),
    ("10", "10"),
    ("5", "5"),
    ("20029", "20029"),
    ("2O029", "20029"),
    ("QU04029757", "QU04029757"),
    ("QU0402975", "QU04029757"),
    ("discombobulated", "discombobulated"),
    ("discombobulatd", "discombobulated"),
    ("dlscomboulated", "discombobulated"),
    ("kitten", "sitting"),
    ("sitting", "kitten"),
    ("flaw", "lawn"),
    ("abc", "xyz"),
    ("abcdefghijklmnopqrstuvwxyz0123456789", "abcdefghijklmnopqrstuvwxyz0123456789"),
    ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"),
    ("a b c", "abc"),
    ("a\tb", "ab"),
    ("PIZZA!!!", "Pizza"),
    ("GEORGR", "GEORGE"),
    ("CHRUCH", "CHURCH"),
    ("ﬁne", "fine"),
    ("Ⅻ", "xii"),
    ("½", "12"),
    ("²", "2"),
]


def dtr_functions():
    """`alnum` and `ned` of DTR's scripts/paper_data.py."""
    src = os.environ.get("DTR_SRC")
    if not src:
        raise SystemExit("set DTR_SRC to the DTR package folder")
    here = Path(src).resolve()
    for folder in (here, *here.parents):
        paper_data = folder / "scripts" / "paper_data.py"
        if paper_data.is_file():
            break
    else:
        raise SystemExit("scripts/paper_data.py not found above DTR_SRC")
    package = next(
        (p / "DeepTextRecognition" for p in (here.parent, here, folder / "src")
         if (p / "DeepTextRecognition" / "benchmarks.py").is_file()),
        None,
    )  # fmt: skip
    if package is None:
        raise SystemExit("DeepTextRecognition/benchmarks.py not found")
    # paper_data imports only DeepTextRecognition.benchmarks: load that file alone, without the
    # package __init__ (which needs torch and the other DTR dependencies).
    parent = types.ModuleType("DeepTextRecognition")
    parent.__path__ = [str(package)]
    sys.modules["DeepTextRecognition"] = parent
    bench = importlib.util.spec_from_file_location(
        "DeepTextRecognition.benchmarks", package / "benchmarks.py"
    )
    assert bench is not None and bench.loader is not None
    sys.modules["DeepTextRecognition.benchmarks"] = importlib.util.module_from_spec(bench)
    bench.loader.exec_module(sys.modules["DeepTextRecognition.benchmarks"])
    spec = importlib.util.spec_from_file_location("dtr_paper_data", paper_data)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.alnum, module.ned


def main() -> None:
    alnum, ned = dtr_functions()
    cases = []
    for prediction, label in CASES:
        a, b = alnum(prediction), alnum(label)
        cases.append(
            {
                "prediction": prediction,
                "label": label,
                "normalized": [a, b],
                "correct": a == b,
                "one_minus_ned": ned(a, b),
            }
        )
    n = len(cases)
    record = {
        "source": "DTR scripts/paper_data.py: alnum and ned (nltk.edit_distance)",
        "cases": cases,
        "mean": {
            "word_accuracy": sum(c["correct"] for c in cases) / n,
            "one_minus_ned": sum(c["one_minus_ned"] for c in cases) / n,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {OUT.relative_to(ROOT)}: {n} cases, mean {record['mean']}")


if __name__ == "__main__":
    main()
