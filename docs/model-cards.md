# Model cards

Every published model has a card, `tysirai_card.yaml`, next to its `config.json`. The card is
the source of truth of the model: host cards, such as the Hugging Face `README.md`, are
generated from it.

## 1. Fields

| Field | Content |
|---|---|
| `card` | Card schema version, `model-card/1`. |
| `name`, `version` | Logical name `org/name` and frozen version `v1`, `v2`, ... |
| `kind` | `hosted` (the weights are in the repository) or `rebuild` (they are produced locally). |
| `task` | Task of the graph, for example `str/recognition`. |
| `interface` | Public inputs, outputs and parameters, generated from the graph. |
| `lineage` | Paper, original code, original weights, training data (`undisclosed` if unknown). |
| `licenses` | `code`, `weights` and `training_data`, all required (`unknown` is allowed). |
| `files` | SHA-256 of every file of the model folder, except the card and the `manifest.json` that hosts add. |
| `fidelity` | Folder of the fidelity set and the tolerance of each output (optional). |

A reference that has not been checked is written `[CITATION NEEDED]`; it is the default of
`lineage.paper`.

## 2. Example

```yaml
card: model-card/1
name: tysirai/toy
version: v1
kind: hosted
task: cls/toy
interface:
  inputs:
    x: features
  outputs:
    cls:logits: Tensor(B, C) [cls.logits]
    cls:probs: Tensor(B, C) [cls.probs] optional
  params:
    classes: head.num_classes
lineage:
  paper: '[CITATION NEEDED]'
  training_data: undisclosed
licenses:
  code: Apache-2.0
  weights: Apache-2.0
  training_data: unknown
files:
  config.json: <sha256>
  model.safetensors: <sha256>
  tysirai.json: <sha256>
```

## 3. Make and check a card

```python
from tysirai.models.cards import check_card, make_card

card = make_card(
    "my-classifier",
    name="tysirai/toy",
    version="v1",
    licenses={"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"},
)
card.save("my-classifier")  # writes my-classifier/tysirai_card.yaml
check_card("my-classifier")  # raises CardError listing every problem
```

`make_card` reads the task and the interface from the graph and hashes the files. The
interface is never written by hand. `check_card` checks:

1. the card itself: required fields, name, version, checksums;
2. the task and the interface against the graph;
3. the SHA-256 of every file, and files present but not listed;
4. the weights against the kind;
5. the fidelity set: an existing folder of the model, tolerances only for outputs of the graph.
