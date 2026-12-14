"""scripts/cxr_vlms.py: the graphs of the chest X-ray VLMs and their configs in the catalog."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path
from typing import Any

import pytest

from tysirai.core.model import GraphModel

SCRIPT = Path(__file__).parents[2] / "scripts" / "cxr_vlms.py"
_spec = importlib.util.spec_from_file_location("cxr_vlms", SCRIPT)
assert _spec is not None and _spec.loader is not None
cxr_vlms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cxr_vlms)


def test_every_config_is_the_graph_of_its_entry() -> None:
    if not cxr_vlms.VLMS_FILE.exists():
        pytest.skip("the catalog has no configs/cxr/vlms.yaml")
    defaults, models = cxr_vlms.load_vlms()
    assert models
    for name, spec in models.items():
        config = json.loads((cxr_vlms.CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        assert config == cxr_vlms.graph(defaults, spec), name
        args = config["nodes"]["score"]["args"]
        assert len(args["questions"]) == 14 and args["image_size"] == 448
        GraphModel(config)  # a valid graph: the node is built lazily, nothing is downloaded


def test_stage_writes_a_checked_folder_and_keeps_the_old_one_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download

    tiny, revision = (
        "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
        "a2ae4f40e2b25c3b89a204dc3ed798b4ebc20318",
    )
    try:
        snapshot_download(tiny, revision=revision)
    except Exception as exc:  # no network: the rest of the suite still runs
        pytest.skip(f"cannot download {tiny}: {type(exc).__name__}")
    configs = tmp_path / "configs"
    configs.mkdir()
    entry = {"repository": tiny, "revision": revision, "license": "Apache-2.0", "paper": "test"}
    vlms = {
        "schema": "cxr-vlms/1",
        "defaults": {"prompt_name": "cxr_yesno_v1", "image_size": 28, "dtype": "float32",
                     "max_batch": 112},
        "models": {"Tiny-CXR": entry},
    }  # fmt: skip
    (configs / "vlms.yaml").write_text(json.dumps(vlms), encoding="utf-8")  # JSON is YAML
    monkeypatch.setattr(cxr_vlms, "CONFIGS", configs)
    monkeypatch.setattr(cxr_vlms, "VLMS_FILE", configs / "vlms.yaml")
    options = types.SimpleNamespace(model=None, staging=str(tmp_path / "staging"),
                                    device="cpu", device_name=None)  # fmt: skip
    cxr_vlms.cmd_configs(options)
    cxr_vlms.cmd_stage(options)
    folder = tmp_path / "staging" / "Tiny-CXR"
    assert (folder / "fidelity").is_dir() and (folder / "tysirai_card.yaml").is_file()
    before = _contents(folder)
    vlms["defaults"]["max_batch"] = 7  # a new graph: written in place, config.json would change
    (configs / "vlms.yaml").write_text(json.dumps(vlms), encoding="utf-8")
    cxr_vlms.cmd_configs(options)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("stopped")

    monkeypatch.setattr("tysirai.models.fidelity.make_fidelity_set", broken)
    with pytest.raises(RuntimeError, match="stopped"):
        cxr_vlms.cmd_stage(options)
    assert _contents(folder) == before  # the old folder is kept, byte for byte


def _contents(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
