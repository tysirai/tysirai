"""scripts/age_results.py: only complete, full runs of a known age graph count, and the latest
run of each model and protocol wins."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts" / "age_results.py"
_spec = importlib.util.spec_from_file_location("age_results", SCRIPT)
assert _spec is not None and _spec.loader is not None
age_results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(age_results)


def _run(folder: Path, name: str, finished: str, **record: object) -> None:
    run = folder / name
    run.mkdir()
    base = {
        "protocol": "age/fg-net@v1",
        "status": "complete",
        "finished": finished,
        "identity": {"model": {"graph": "g1"}},
    }
    (run / "run.json").write_text(json.dumps({**base, **record}), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({"run": name}), encoding="utf-8")


def test_latest_complete_full_run_of_a_known_graph(tmp_path: Path) -> None:
    _run(tmp_path, "old", "2026-12-01")
    _run(tmp_path, "new", "2026-12-02")
    _run(tmp_path, "failed", "2026-12-03", status="failed")
    _run(tmp_path, "limited", "2026-12-03", identity={"model": {"graph": "g1"}, "limit": 8})
    _run(tmp_path, "other", "2026-12-03", identity={"model": {"graph": "g2"}})
    _run(tmp_path, "str", "2026-12-03", protocol="str/benchmark@v1")
    found = age_results.latest_runs([tmp_path], {"g1": "Model"})
    assert list(found) == [("age/fg-net@v1", "Model")]
    assert found["age/fg-net@v1", "Model"]["metrics"] == {"run": "new"}


def test_only_the_newest_version_of_a_protocol_counts(tmp_path: Path) -> None:
    _run(tmp_path, "v1", "2026-12-03", protocol="age/utkface@v1")
    _run(tmp_path, "v2", "2026-12-02", protocol="age/utkface@v2")
    _run(tmp_path, "other", "2026-12-01")
    found = age_results.latest_runs([tmp_path], {"g1": "Model"})
    assert sorted(found) == [("age/fg-net@v1", "Model"), ("age/utkface@v2", "Model")]


def test_only_runs_on_the_variant_count(tmp_path: Path) -> None:
    crops = {"model": {"graph": "g1"}, "data": [{"variant": "crops-2021"}]}
    _run(tmp_path, "crops", "2026-12-02", identity=crops)
    _run(tmp_path, "release", "2026-12-01", identity={"model": {"graph": "g1"}, "data": [{}]})
    found = age_results.latest_runs([tmp_path], {"g1": "Model"}, "release")
    assert found["age/fg-net@v1", "Model"]["metrics"] == {"run": "release"}
    found = age_results.latest_runs([tmp_path], {"g1": "Model"}, "crops-2021")
    assert found["age/fg-net@v1", "Model"]["metrics"] == {"run": "crops"}
