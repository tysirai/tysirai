# Fidelity sets

Every published model has a fidelity set: 4 to 16 inputs and the outputs the model gave on them when it was published. Running the model on the set again shows that a new release of the framework, a rebuild of the weights, or a port gives the same results.

## 1. Files

The set is a folder of the model repository, named by `fidelity.set` in the card:

| File | Content |
|---|---|
| `inputs.safetensors` | One tensor per graph input, with the samples along the first axis. Floating-point inputs are `float32`. |
| `inputs.json` | The text inputs, if the graph has any (the questions of a VQA model): one list of strings per input, one string per sample. |
| `expected.safetensors` | The tensor outputs. |
| `expected.json` | The other outputs (text, lists of labels), as JSON. |

The files are listed with their SHA-256 in the card, like every file of the model. `check_card` requires `inputs.safetensors` and at least one of the two expected files.

## 2. Making a set

```python
import torch
from tysirai.models.fidelity import make_fidelity_set

torch.manual_seed(0)
make_fidelity_set(model, {"x": torch.randn(8, 16)}, "my-model/fidelity")
```

The model runs on CPU, in evaluation mode, with deterministic algorithms. Inputs come from data that can be published (open-license images, synthetic samples), never from licensed test sets. Then make the card with `fidelity={"set": "fidelity", "tolerances": {...}}`.

## 3. Checking

```bash
tysirai models check tysirai/toy@v1        # a published model
tysirai models check ./my-model --json     # a local folder
```

1. The card is checked first, with the checksums of every file of the set.
2. The model runs on the inputs, and every expected output is compared:
    - integer, boolean and text outputs must be equal, except a `uint8` image to which the card gives a tolerance: the same crop differs by a few values of 255 between two versions of OpenCV;
    - floating-point outputs must agree within the `atol` and `rtol` of the card for that output, and exactly when the card gives none;
    - shapes and dtypes must be equal.
3. The command exits with 0 when every output agrees, and with 1 otherwise, listing the outputs that differ and the largest difference. An invalid name exits with 2.

The command runs the model on CPU. On a GPU the outputs can differ by more than the tolerances of the card. On recent NVIDIA GPUs, PyTorch runs convolutions in TF32, a lower precision, by default. On an NVIDIA L4, the largest difference of the logits of `tysirai/TIAToolbox-ResNet18-PCam@v3` was 9.4e-4 by default and 4.8e-7 without TF32; the labels were equal in both cases. For an exact comparison on such a GPU, turn it off first:

```python
torch.backends.cudnn.allow_tf32 = False
```

A `rebuild` model has no weights in its repository (see [Rebuild repositories](../guides/rebuild.md)). Checked by name, it uses the same weights as `tysirai.load`:

1. When all the original files are on Hugging Face, the first use downloads them and makes the weights.
2. Otherwise, make the weights once with `tysirai models rebuild NAME --original FILE`; the check then finds them in the cache.

`--weights FOLDER` checks the weights of another folder made by `rebuild`. A local model folder without weights needs it.

From Python:

```python
from tysirai.models.fidelity import check_model

card, report = check_model("tysirai/toy@v1")
print(report.ok, [r.name for r in report.failures])
```

## 4. Zoo test

The zoo test (`tests/zoo/test_zoo.py`) checks every model of every board specification
(`boards/*.yaml`) against its fidelity set, from its host at its pinned version. A change of
the core or of a node that changes an output of a published model fails it.

1. It runs in the `zoo` job of CI on every pull request, on CPU, with the downloads kept in the
   CI cache (the first 18 STR models and their tokenizers were about 4.6 GB). It skips the VLMs,
   the models whose weights are rebuilt from the original, and, without `HF_TOKEN` (the CI job sets
   none), the models that load a gated repository.
2. Locally it runs with `TYSIRAI_ZOO=1 pytest tests/zoo`; without the variable it is skipped,
   so the other test jobs do not download the models.

## 5. Against the original code

A passed check says that the model has not changed since its fidelity set was made. The sets of
the STR models converted from an original release hold the outputs of the original code
(`scripts/str_models.py`, stage `reference`), so the check also compares them with it. The other
sets hold the outputs of our port. For these the comparison is a separate step: the original
code runs on the inputs of the set, and its outputs are compared with the expected ones.

| Models | Script | Run | Largest difference |
|---|---|---|---|
| `XRV-DenseNet121-NIH-CXR@v3`, `XRV-DenseNet121-All-CXR@v3`, `XRV-ResNet50-512-All-CXR@v3` | `scripts/cxr_xrv_original.py` | each week | 6e-8 of a probability, torchxrayvision 1.5.7, 8 images |
| `BiomedCLIP-ZeroShot-CXR@v3` | `scripts/cxr_biomedclip_original.py` | each week | 1.8e-6 of a probability, open_clip 2.23.0 and 4.3.0, 8 images |
| CheXzero | `scripts/cxr_chexzero_original.py` | by hand | [Chest X-ray](../packs/cxr/index.md) |
| MiVOLO v2 | `scripts/age_mivolo_original.py` | by hand | [Age models](../packs/age/index.md) |

`.github/workflows/original.yml` runs the weekly ones, with the latest versions of the original
packages, and fails above 1e-5, the tolerance of the cards. The zoo test checks the port on the
same fidelity sets. The others need code that is not on PyPI. A model that is not named here has its comparison, if
one was made, on the page of its pack.
