# Model cards

Every published model has a card, `tysirai_card.yaml`, next to its `config.json`. The card is
the source of truth of the model: host cards, such as the Hugging Face `README.md`, are
generated from it.

## 1. Fields

| Field | Content |
|---|---|
| `card` | Card schema version: `model-card/3`, or `model-card/4` for a model with several builds (Section 2.1). A `model-card/2` card (without `taxonomy`) is read as `/3`, and `check_card` derives its record from the graph, so published models are not published again. A `model-card/1` card (without `model_type` and `external` either) is read the same way, with their defaults. |
| `name`, `version` | Logical name `org/name` and frozen version `v1`, `v2`, ... |
| `kind` | `hosted` (the weights are in the repository) or `rebuild` (they are produced locally). |
| `task` | Task of the graph, for example `str/recognition`. |
| `interface` | Public inputs, outputs and parameters, generated from the graph. |
| `lineage` | Paper, original code, original weights, training data (`undisclosed` if unknown). Each training dataset can name the [benchmark](benchmarks.md), `part` and `fold` it was trained on; the evaluator then refuses tests on those samples. `comparison` is the check of the port against the original code (below). |
| `licenses` | `code`, `weights` and `training_data`, all required (`unknown` is allowed). |
| `files` | SHA-256 of every file of the model folder, except the card and the files of the hosts: `manifest.json` and `README.md` (generated from the card). |
| `taxonomy` | The taxonomy record, generated from the graph: the task, the version of its taxonomy, and the nodes in each role with their family and method (see [Taxonomy](taxonomy.md)). |
| `blueprint_note` | Why the model does not fit the blueprint of its task, when it does not (optional). `check_card` reports a misfit without a note. |
| `fidelity` | Folder of the fidelity set and the tolerance of each output (optional). |
| `model_type` | The model type facet of the taxonomy: `classical`, `specialized` (default), `foundation`, `vlm`, `llm`, `generalist` or `hybrid` (classical and deep parts). Boards show and filter it. |
| `external` | Models that `external` nodes of the graph load from their own repositories (VLMs): `repository`, `revision` (a full commit SHA) and `license` of each. Every such node of the graph must load one of them, at that commit, and every listed model must be loaded (optional; empty for most models). |
| `rebuild` | How a `rebuild` model produces its weights: `remap` with the original checkpoint files (`sources`, one or more, each with `url` or a `file` of the model folder, `sha256`, an optional name `prefix` and `module: true` for a file that pickles a whole network) and a weight map (`map`), or `remake` with a training recipe (`recipe`). Required for `rebuild`, absent for `hosted`. See [Rebuild repositories](../guides/rebuild.md). |
| `notes` | Facts a user should know, such as a conversion, a fix of the original configuration, or terms stated by the authors: a list of lines of plain text (optional). |

The page and the date at which a license was read can be recorded in the catalog, in
`models/<name>/evidence.yaml` ([Evidence of the terms](dataset-cards.md)). It is not in the folder
of the model, whose published files do not change.

`lineage.comparison` says how close the port was to the original code when the version was
published. A passed fidelity set does not say that ([Fidelity sets](fidelity.md)):

```yaml
lineage:
  original_code: https://github.com/mlmed/torchxrayvision
  comparison:
    script: scripts/cxr_xrv_original.py
    commit: <full commit SHA of the repository of the script>
    original: torchxrayvision 1.5.7
    inputs: the 8 images of the fidelity set
    max_difference:
      multilabel:probs: 6.0e-08
```

1. `max_difference` has the largest absolute difference of each compared output. For an output
   that is text, it is the share of the inputs whose text differs.
2. The five fields are given together. A port that was not compared has `not_compared` with the
   reason instead.
3. The field is optional. A card without it does not say whether a comparison was made: the
   versions published before v0.1.8 have none, and a published version does not change.
4. TysirAI 0.1.7 and older refuse a card with this field.
5. `tysirai models check` prints what the card records. It does not run the original code again.

A reference that has not been checked is written `[CITATION NEEDED]`; it is the default of
`lineage.paper`.

## 2. Example

```yaml
card: model-card/3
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
taxonomy:
  task: cls/toy
  roles: {}
```

### 2.1 A model with several builds

A model can have one folder per framework or format, with the same weights:

```text
CRNN-STR/
├── tysirai_card.yaml
├── fidelity/          # shared by all builds
└── backends/
    ├── torch/         # config.json, model.safetensors, tysirai.json
    └── onnx/
```

Its card has the format `model-card/4`:

```yaml
card: model-card/4
name: tysirai/toy
version: v2
default_backend: torch
backends:
  torch:
    kind: hosted
    files:
      config.json: <sha256>
      model.safetensors: <sha256>
      tysirai.json: <sha256>
  onnx:
    kind: hosted
    made_from: torch
    files:
      config.json: <sha256>
      model.safetensors: <sha256>
      model.onnx: <sha256>
      tysirai.json: <sha256>
    max_abs_diff:
      head:logits: 3.1e-07
files:                 # shared by all builds
  fidelity/inputs.safetensors: <sha256>
```

1. The names are `torch`, `jax`, `tensorflow`, `keras`, `onnx` and `tflite`. `kind`, `files` and `rebuild` are given per build, and the paths in them start at the folder of the build.
2. `made_from` is the build that a converted one comes from, and `max_abs_diff` the largest difference of each output of its network on the fidelity set.
3. Every build has the task, the inputs and the outputs of the card, and passes the same fidelity set.
4. `layers: {made: false, reason: ...}` says why a build has no list of its layers.
5. `tysirai.load(name)` takes the build of `default_backend`, and `tysirai.load(name, backend="onnx")` another one. On the command line, `tysirai models get`, `models check`, `evaluate` and `run` have `--backend`. Only the build that is used is downloaded; a run of another build than `torch` is a run of its own.
6. A card of the format 3 is read as one PyTorch build with its files at the root. Published models do not change, and a model with one build at the root is still written in this format.
7. TysirAI 0.1.9 and older cannot read the format 4.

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

`make_card` reads the task, the interface and the taxonomy record from the graph and hashes
the files. The interface and the record are never written by hand. `check_card` checks:

1. the card itself: required fields, name, version, checksums;
2. the task, the interface and the taxonomy record against the graph;
3. the SHA-256 of every file, and files present but not listed;
4. the weights against the kind, and the `rebuild` section: required for `rebuild`, with a weight map that is a valid file of the model;
5. the fidelity set: an existing folder of the model with its inputs and expected outputs, tolerances only for outputs of the graph (see [Fidelity sets](fidelity.md)).

## 4. Hugging Face README

On Hugging Face, the `README.md` of a model is generated from its card at every publish, with
`huggingface_hub.ModelCard`. A `README.md` in the published folder is ignored: edit the card
instead. The README metadata carries:

1. `license`: the license of the weights, as a Hub license id, or `other` with `license_name`;
2. `tags`: `tysirai`, the kind and the task;
3. `datasets`: the training datasets, when the lineage discloses them;
4. `library_name: tysirai`, and a `tysirai` block with name, version, kind, task and licenses;
5. `model-index`, once the model is on a board snapshot: its scores on every dataset and the
   board average, written by `scripts/board_cards.py` (see
   [leaderboards.md](leaderboards.md), Section 7). A new publish regenerates the README
   without them, until the script runs again.

The body starts with an example that runs as it is copied, built from the interface of the card:
the inputs, the call with every input, each output read by name, and one line giving the type of
each input. For an STR model:

```python
from urllib.request import urlopen

import tysirai
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

url = "https://raw.githubusercontent.com/tysirai/examples/samples-v1/samples/str/word.png"
images = pil_to_tensor(Image.open(urlopen(url)).convert("RGB"))[None]  # (1, 3, H, W)

model = tysirai.load("hf://tysirai/CRNN-STR@v1")
outputs = model(images=images)
outputs["text:labels"]
```

`images` is an input of type `image`.

Input file: [str/word.png](https://github.com/tysirai/examples/blob/samples-v1/samples/str/word.png). [Source and license](https://github.com/tysirai/examples/blob/samples-v1/samples/README.md).

The inputs are files of `samples/` in [tysirai/examples](https://github.com/tysirai/examples), read
at a fixed tag, or texts. `EXAMPLES` in `tysirai.hosts.exporters.huggingface` names them by the task
and name of the model, and `EXAMPLE_LOADERS` gives the code that reads a file by the type of the
input. A model without an entry gets the call alone. `scripts/example_pages.py` puts the example on
pages that are already published.

A page can show what a run of its example gave, in a section `### Output` after the example, with
the version of `tysirai`. `scripts/example_pages.py --outputs FOLDER` puts it there. A page that is
generated again keeps the section while its example stays the same, and loses it with a new model
version, which has to be run again.

An input whose name is not a Python identifier is passed as `**{"name": x0}`. Then the body
lists the interface, the lineage, the licenses, the notes (a `## Notes` section, when the card
has notes) and the fidelity tolerances. Card text is written literally: HTML and Markdown are
escaped. A value of the original code or weights that is exactly one http(s) address, without
whitespace, angle brackets, backticks, quotes or backslashes, is written as a link `<...>`.
`check_readme(text, card)` in `tysirai.hosts.exporters.huggingface` lists every disagreement
between a README and its card. The README is host metadata, not a file of the version: it is not
in the host manifest, and cards never list it.

A model trained by TysirAI can also carry a `training.json` record next to the README, written
by `scripts/training_cards.py` (see [training.md](../guides/training.md), Section 5). The README then ends
with a `## Training` section: the training data, the settings of the recipe, the hardware, the
final loss, a link to the recipe at the code commit that ran it, and the recipe as it was run.
`check_readme(text, card, training)` checks that section against the record. Like the README,
the record is host metadata outside the manifest: a new publish removes it.
