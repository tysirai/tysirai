"""Fidelity of the STR board to the DTR study, sample by sample (TYSIR.md 10.2; step 0.6).

For each model of `str_dtr.yaml`, the latest complete run of `str/benchmark@v1` is compared
with DTR's predictions: the share of identical predictions and of samples right or wrong in
both must reach the floors of the file, which say why the model is not identical.

The test needs the runs and DTR's prediction files, which are not public, so it runs on the
lab server and is skipped elsewhere:

    TYSIRAI_RUNS=RUNS TYSIRAI_DTR_PREDICTIONS=DIR pytest tests/fidelity

Built on: the run store, the protocol, and `compare` of scripts/str_vlm_dtr.py.
"""

from __future__ import annotations

import importlib.util
import json
import os
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = yaml.safe_load((Path(__file__).with_name("str_dtr.yaml")).read_text(encoding="utf-8"))
DTR = os.environ.get("TYSIRAI_DTR_PREDICTIONS")
RUNS = os.environ.get("TYSIRAI_RUNS")

pytestmark = pytest.mark.skipif(
    not (DTR and RUNS), reason="set TYSIRAI_RUNS and TYSIRAI_DTR_PREDICTIONS (lab server)"
)


def _script() -> Any:
    spec = importlib.util.spec_from_file_location("str_vlm_dtr", ROOT / "scripts/str_vlm_dtr.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def _predictions(file: str) -> dict[str | None, dict[str, list[str]]]:
    """DTR's predictions of a file, by the model field of its rows and by dataset."""
    rows: dict[str | None, dict[str, dict[int, str]]] = {}
    with open(Path(DTR or "") / file, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                by_dataset = rows.setdefault(row.get("model"), {})
                by_dataset.setdefault(row["dataset"], {})[int(row["index"])] = row["prediction"]
    return {
        model: {name: [items[i] for i in sorted(items)] for name, items in datasets.items()}
        for model, datasets in rows.items()
    }


@cache
def _runs() -> dict[str, Any]:
    """The latest complete run of each model on the protocol, without a sample limit."""
    from tysirai.runs.store import RunError, RunStore

    latest: dict[str, Any] = {}
    store = RunStore(Path(RUNS or ""))
    for rid in store.ids():
        try:
            run = store.get(rid)
        except (RunError, OSError, ValueError) as exc:  # another folder must not stop the suite
            print(f"skipped {rid}: {type(exc).__name__}")
            continue
        if run is None:
            continue
        name = (run.record.get("model") or {}).get("name")
        if run.record.get("protocol") != SPEC["protocol"] or run.record["identity"].get("limit"):
            continue
        if not name:
            continue
        if name not in latest or run.record["finished"] > latest[name].record["finished"]:
            latest[name] = run
    return latest


def _samples(protocol: Any) -> int:
    """The number of samples of the protocol, from the split sizes of its dataset cards."""
    from tysirai.catalog.tiers import find_card

    total = 0
    for entry in protocol.datasets:
        card = find_card(entry.dataset).card
        total += sum(card.splits[split].size for split in entry.splits)
    return total


def test_every_model_has_a_reason() -> None:
    assert all(entry["reason"].strip() for entry in SPEC["models"].values())


@pytest.mark.parametrize("name", sorted(SPEC["models"]))
def test_agreement_with_dtr(name: str) -> None:
    from tysirai.eval.protocol import load_protocol
    from tysirai.runs.leaderboard import load_board

    entry = SPEC["models"][name]
    pinned = next(
        m
        for m in load_board(ROOT / "catalog/boards/str.yaml").models
        if m.split("@")[0].endswith(f"/{name}")
    )
    run = _runs().get(pinned)
    if run is None:
        pytest.fail(f"{pinned}: no complete run of {SPEC['protocol']} in TYSIRAI_RUNS")
    by_model = _predictions(entry["file"])
    if name not in by_model and len(by_model) != 1:
        pytest.fail(f"{entry['file']}: no predictions of {name}")
    dtr = by_model.get(name) or next(iter(by_model.values()))  # a VLM file holds one model
    protocol = load_protocol(SPEC["protocol"])
    result = _script().compare(run, dtr, protocol)
    assert result["samples"] == _samples(protocol), f"{pinned}: not the samples of the protocol"
    for key in ("identical", "same_result"):
        assert result[key] >= entry[key], (
            f"{pinned}: {key} {result[key]:.4f} below {entry[key]} ({entry['reason']})"
        )
