"""scripts/cxr_chexnet.py on a synthetic checkpoint with the key names of arnoweng/CheXNet: the
keys are renamed to those of torchvision, a file with another digest is refused, and `stage`
writes a rebuild repository whose weights `rebuild` makes from the checkpoint (which has no
`num_batches_tracked`, as torch before 0.4) and which reproduces its fidelity set, replacing an
earlier folder only once the new one is complete."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torchvision
from packaging.version import Version

from tysirai.core.model import WEIGHTS_NAME
from tysirai.models.safety import SAFE_TORCH
from tysirai.packs.cxr import NIH14_FINDINGS

SCRIPTS = Path(__file__).parents[2] / "scripts"
_spec = importlib.util.spec_from_file_location("cxr_chexnet", SCRIPTS / "cxr_chexnet.py")
assert _spec is not None and _spec.loader is not None
cxr_chexnet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cxr_chexnet)

pytestmark = pytest.mark.skipif(
    Version(torch.__version__).release < SAFE_TORCH.release,
    reason="pickle checkpoints are refused with torch below 2.6",
)


def old_name(key: str) -> str:
    """The name of a torchvision DenseNet-121 key in the CheXNet checkpoint."""
    key = cxr_chexnet.re.sub(r"(denselayer\d+\.(?:norm|relu|conv))([12])\.", r"\1.\2.", key)
    return "module.densenet121." + key.replace("classifier.", "classifier.0.")


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    net = torchvision.models.densenet121(weights=None, num_classes=14)
    # torch before 0.4 has no `num_batches_tracked`, so the checkpoint has none
    state = {k: v for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
    path = tmp_path_factory.mktemp("chexnet") / "model.pth.tar"
    torch.save({"state_dict": {old_name(k): v for k, v in state.items()}, "epoch": 1}, path)
    return path, state


@pytest.fixture
def checkpoint(synthetic, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, torch.Tensor]]:
    """The synthetic checkpoint, with its digest as the expected one."""
    monkeypatch.setattr(
        cxr_chexnet, "SHA256", hashlib.sha256(synthetic[0].read_bytes()).hexdigest()
    )
    return synthetic


def test_a_checkpoint_with_another_digest_is_refused(synthetic) -> None:
    with pytest.raises(SystemExit, match="SHA-256"):
        cxr_chexnet.checkpoint_state(str(synthetic[0]))


def test_keys_get_the_names_of_torchvision(checkpoint) -> None:
    path, state = checkpoint
    assert old_name("features.denseblock1.denselayer1.norm1.weight") == (
        "module.densenet121.features.denseblock1.denselayer1.norm.1.weight"
    )
    assert old_name("classifier.bias") == "module.densenet121.classifier.0.bias"
    got = cxr_chexnet.checkpoint_state(str(path))
    assert got.keys() == state.keys()
    assert all(torch.equal(got[k], state[k]) for k in state)


def test_stage_writes_a_rebuild_model_that_passes_its_fidelity_check(
    checkpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors.torch import load_file

    from tysirai.models.fidelity import check_model

    monkeypatch.syspath_prepend(str(SCRIPTS))  # `stage` imports scripts/cxr_models.py
    cxr_chexnet.stage(str(checkpoint[0]), str(tmp_path))
    folder = tmp_path / cxr_chexnet.NAME
    classes = json.loads((folder / "fidelity" / "classes.json").read_text(encoding="utf-8"))
    assert classes == list(NIH14_FINDINGS)
    rebuilt = tmp_path / f"{cxr_chexnet.NAME}.rebuilt"
    assert not (folder / WEIGHTS_NAME).exists()
    weights = load_file(rebuilt / WEIGHTS_NAME)
    assert torch.equal(
        weights["nodes.net.net.classifier.weight"], checkpoint[1]["classifier.weight"]
    )
    card, report = check_model(str(folder), weights=rebuilt)
    assert card.name == f"tysirai/{cxr_chexnet.NAME}" and card.kind == "rebuild"
    assert card.rebuild is not None and card.rebuild.sources is not None
    assert card.rebuild.sources[0].sha256 == cxr_chexnet.SHA256
    assert report.ok, report

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr("tysirai.models.cards.make_card", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        cxr_chexnet.stage(str(checkpoint[0]), str(tmp_path))
    assert check_model(str(folder), weights=rebuilt)[1].ok  # the earlier folder is kept
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        cxr_chexnet.NAME,
        f"{cxr_chexnet.NAME}.partial",
        f"{cxr_chexnet.NAME}.rebuilt",
    ]


def test_staged_recovers_a_swap_stopped_between_its_renames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from cxr_models import staged

    folder = tmp_path / "M"
    (tmp_path / "M.old").mkdir()
    (tmp_path / "M.old" / "card").write_text("previous", encoding="utf-8")
    (tmp_path / "M.partial").mkdir()  # the new folder of the stopped run, never swapped in
    with pytest.raises(RuntimeError), staged(folder):
        raise RuntimeError("the retry fails too")
    assert (folder / "card").read_text(encoding="utf-8") == "previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["M"]  # leftovers removed

    def refuse(self: Path, target: Path) -> None:
        if self.name == "M.partial":
            raise OSError("rename refused")
        Path.replace(self, target)

    with pytest.raises(OSError), staged(folder) as partial:
        partial.mkdir()
        monkeypatch.setattr(Path, "rename", refuse)
    assert (folder / "card").read_text(encoding="utf-8") == "previous"
