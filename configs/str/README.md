# STR model configurations

This folder holds the graphs of the scene text recognition (STR) models that TysirAI publishes as `tysirai/<name>`.

1. `<name>/config.json`: the `graph/1` document of the model, converted from the DTR configuration of `Bekhouche/<name>` with `from_dtr` (see [DTR configurations](../../docs/dtr.md)). The names are those of the DTR repositories on the Hub, so each model maps one to one to the repository its weights are converted from.
2. `models.yaml`: for each model, the kind (`hosted` or `rebuild`), the original code and weights (files, official download locations), the licenses, the paper, the training data, the conversion notes and the fixes, such as the input range of DAN.

No weights are stored here. `scripts/str_models.py` builds the model folders from these files: the weights converted from the Hub, the license file of the original repository, the fidelity set (expected outputs from DTR) and the card.

LMIM is not published: its weights come from MAE-style pretraining, and its recognition decoder was never fine-tuned.
