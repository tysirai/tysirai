"""Worked example of docs/guides/adding-a-model.md: port a small PyTorch classifier to TysirAI.

Run it from a clean install (`pip install tysirai`, torch 2.6 or later) in an empty folder,
by its path in a clone of the repository: `python /path/to/tysirai/examples/porting/
port_tiny_classifier.py` (or copy the file there first). It writes `original.pt` (standing in
for the authors' checkpoint) and the ported model `tiny-classifier/`, then checks the model
against its fidelity set as `tysirai models check` does.

The node is registered in this process only, so `tysirai models check ./tiny-classifier` in a
new process cannot load the saved graph. A real port puts the node in a pack or installs it as
a plugin (docs/guides/adding-a-model.md, section 1), and then the command works in any process.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.models.cards import check_card, make_card
from tysirai.models.fidelity import check_model, make_fidelity_set
from tysirai.models.safety import load_checkpoint


# 1. The original code and checkpoint, as the authors publish them.
class OriginalNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
        self.fc = nn.Linear(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.body(x))


torch.manual_seed(0)
original = OriginalNet().eval()
torch.save({"state_dict": original.state_dict(), "epoch": 90}, "original.pt")


# 2. A node: the same layers, with typed ports. The version (@1) is frozen once published.
@register_node("example.TinyClassifier@1")
class TinyClassifier(Node):
    """Scores of 3 classes from 16 features."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", 16)}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 3, semantic="cls.logits")}

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(16, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, 3)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.head(self.encoder(inputs["features"]))}


# 3. The graph: one node here; a real model often has a preprocessing node and a decoder.
graph = {
    "schema": "graph/1",
    "task": "cls/toy",
    "inputs": {"features": "features"},
    "nodes": {
        "net": {"type": "example.TinyClassifier@1", "args": {"hidden": 32},
                "inputs": {"features": "features"}},
    },
    "outputs": {"class:logits": "net:logits"},
}  # fmt: skip
model = GraphModel(graph).eval()

# 4. The weights: read the checkpoint without running pickled code, rename, load strictly.
tensors = load_checkpoint("original.pt", key="state_dict")
renames = {"body.0.": "executor.nodes.net.encoder.0.", "fc.": "executor.nodes.net.head."}


def rename(key: str) -> str:
    for old, new in renames.items():
        if key.startswith(old):
            return new + key[len(old) :]
    raise KeyError(f"no rename for {key}")


model.load_state_dict({rename(k): v for k, v in tensors.items()}, strict=True)

# 5. The same outputs as the original code, on the same inputs.
x = torch.randn(8, 16)
with torch.no_grad():
    assert torch.equal(model(features=x)["class:logits"], original(x)), "the port differs"

# 6. Save, record the fidelity set, write and check the card.
folder = Path("tiny-classifier")
model.save_pretrained(folder)
make_fidelity_set(model, {"features": x}, folder / "fidelity")
card = make_card(
    folder,
    name="example/TinyClassifier",
    version="v1",
    licenses={"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"},
    fidelity={"set": "fidelity", "tolerances": {"class:logits": {"atol": 1e-6, "rtol": 1e-5}}},
)
card.save(folder)
check_card(folder)

# 7. The check that the zoo test runs for published models: same outputs from the saved folder.
card, report = check_model(str(folder.resolve()))
assert report.ok, [f"{r.name}: {r.detail}" for r in report.failures]
print("fidelity check passed")
