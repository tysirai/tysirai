# TysirAI

**One framework from research to deployment.** TysirAI loads the major datasets of a field in a uniform way, runs old and new models (including vision-language models) under one protocol, trains new methods with little code, and reports results that are traceable to their predictions.

> **Status:** design stage. There is no release yet; the API below is the planned one and will change.

## What it does

- **One graph for every model.** A model is a typed graph of modules, declared in JSON. The same graph is trained, evaluated, attached inside larger stacks, and later served.
- **End-to-end stacks.** Published components (a detector, an aligner, an age model, a VLM) are attached into one system, with per-component error attribution.
- **Protocols as configuration.** Splits, preprocessing, metrics and post-processing are versioned files saved with every result.
- **Catalogs, not hosted data.** Dataset and model cards describe where data and weights come from; a local scanner checks your own copy.
- **Leaderboards built from predictions.** Every row is a model of our organization, run by us, with its predictions and uncertainty; snapshots are citable.
- **Old and new methods together.** Classical methods (LBP, SVM), deep models in PyTorch, JAX or ONNX, and VLMs under the same protocol.

## Planned usage

```python
import tysirai

model = tysirai.load("tysirai/TRBA-STR@v1")
results = tysirai.evaluate(model, protocol="str/benchmark18")
```

```bash
pip install tysirai          # not released yet
tysirai eval --model tysirai/TRBA-STR@v1 --protocol str/benchmark18
```

## First domains

1. Scene text recognition (11 specialized models, 5 VLMs, 18 datasets).
2. Age estimation.

## Links

- Hugging Face: [huggingface.co/tysirai](https://huggingface.co/tysirai)
- Website: [tysirai.com](https://tysirai.com)

## License

TysirAI is released under the [Apache License 2.0](LICENSE). Models and datasets referenced by the framework keep their own licenses, which are recorded in their cards.
