# Adding a model

This guide ports a model from its original code to TysirAI: the nodes, the graph, the weights, the card, the fidelity set and the zoo test. The worked example, `examples/porting/port_tiny_classifier.py`, runs every step on a small classifier; run it in an empty folder by its path in a clone of the repository (`python /path/to/tysirai/examples/porting/port_tiny_classifier.py`). Its node is registered only in its own process, so it checks the saved model in that process; a node imported by a pack's entry point, or by a plugin's, is also found by `tysirai models check` in a new process. A real port follows the same steps with larger nodes.

## 1. Nodes

A node wraps one part of the model (a backbone, a sequence model, a decoder) as a `torch.nn.Module` with typed ports.

```python
@register_node("example.TinyClassifier@1")
class TinyClassifier(Node):
    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", 16)}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 3, semantic="cls.logits")}

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(16, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, 3)

    def forward(self, **inputs):
        return {"logits": self.head(self.encoder(inputs["features"]))}
```

1. The type name ends with a version (`@1`). Once a model that uses it is published, the node is frozen: a change of its outputs is a new version (see [Stability](../reference/stability.md)).
2. Reuse the existing nodes first: `docs/packs/str/index.md`, `docs/packs/face/index.md` and `cls.LinearHead@1` cover most STR, face and classification models.
3. Keep the layer names of the original code where you can: the weight map is then a few prefixes.
4. Nodes of a pack live in `src/tysirai/packs/<pack>/`, and the module that the pack declares in the `tysirai.nodes` entry points of `pyproject.toml` (for STR, `tysirai.packs.str.nodes`) must import the new module: a file that nothing imports registers nothing. A new pack adds its own entry point. A node outside the package is installed as a plugin, a package with a `tysirai.nodes` entry point of its own. A graph that names a type that is not registered (an import path) can only be loaded with `trust_code=True`.
5. A node whose network is no PyTorch module keeps it in a file of its own, with `save_files` and `load_files` (see [Graph format](../reference/graph-format.md), Section 8).

## 2. Graph

The graph binds the nodes; its public outputs carry a semantic tag (`class:logits`). See [Graph format](../reference/graph-format.md).

```python
graph = {
    "schema": "graph/1",
    "task": "cls/toy",
    "inputs": {"features": "features"},
    "nodes": {
        "net": {
            "type": "example.TinyClassifier@1",
            "args": {"hidden": 32},
            "inputs": {"features": "features"},
        }
    },
    "outputs": {"class:logits": "net:logits"},
}
model = GraphModel(graph).eval()
```

## 3. Weights

1. Read the original checkpoint with `load_checkpoint`: a pickle is scanned before it is loaded, and no pickled code runs (see [Converting checkpoints](converting-checkpoints.md)). Pickle checkpoints need torch 2.6 or later, and so does the worked example.
2. Rename the tensors to the names of the graph (`executor.nodes.<node>.<layer>`), then load them with `strict=True`, so a missing or extra tensor is an error.
3. When the license of the weights does not allow us to host them, publish a rebuild repository instead: the graph and the weight map, and users produce the weights from the authors' file (see [Rebuild repositories](rebuild.md)).

```python
tensors = load_checkpoint("original.pt", key="state_dict")
model.load_state_dict({rename(k): v for k, v in tensors.items()}, strict=True)
```

## 4. Same outputs as the original code

Run the original code and the port on the same inputs and compare the outputs: equal, or within a stated tolerance with the reason (for example a different interpolation). For a recognition model, also compare the predictions on a test set; DTR models are compared with `docs/guides/dtr.md`.

## 5. Save, fidelity set and card

```python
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
```

1. The fidelity inputs must be publishable: synthetic samples or open-license images, never a licensed test set (see [Fidelity sets](../reference/fidelity.md)).
2. `make_card` reads the task, the interface and the taxonomy record from the graph; fill the licenses, the lineage and the notes by hand (see [Model cards](../reference/model-cards.md)).
3. `tysirai models check ./folder` runs the saved model on the fidelity set, as a user would after a download.

## 6. Publication and the zoo test

1. Publish the folder to the model host at a version tag, then add the model to a board specification of the catalog (`catalog/boards/*.yaml`) when it is evaluated there.
2. The zoo test (`tests/zoo/test_zoo.py`) then checks the published model against its fidelity set on every pull request, so a later change of a node that changes its outputs fails CI. VLMs and `rebuild` models are left out of CI; they are checked as [Stability](../reference/stability.md), Section 2, describes. The zoo job installs TysirAI with its extras only, so a model of a board must use nodes of the package: a node of an outside plugin is moved into a pack first.
