# Converting original checkpoints

TysirAI models ship their weights as `model.safetensors`. Original checkpoints of other projects are often pickle files (`.pt`, `.pth`, `.pth.tar`, `.bin`, `.ckpt`), and loading a pickle can run code. `tysirai.models.safety` reads them without that risk and converts them to `safetensors`.

## 1. How a pickle checkpoint is read

1. `scan_checkpoint` lists the imports of the pickle with [picklescan](https://github.com/mmaitre314/picklescan), without running it. Any import that picklescan does not rate as innocuous (tensor rebuilders, storages, `OrderedDict`) is refused with `UnsafeCheckpointError`, which names the imports.
2. `torch.load(weights_only=True)` then loads the file with the restricted unpickler of torch. A file it refuses also raises `UnsafeCheckpointError`.

The file is read once into memory and both steps read those bytes, so it cannot change between the scan and the load. A file larger than `max_bytes` (4 GiB by default) is refused before it is scanned. Pickle checkpoints need torch 2.6 or later: older releases have a bypass of `weights_only` (CVE-2025-32434).

A `.safetensors` checkpoint holds no code and is read directly, for example the `transformers` checkpoints of DTR.

## 2. Converting

```python
from tysirai.models.safety import convert, load_checkpoint

tensors = load_checkpoint("parseq.ckpt", key="state_dict")  # dict of CPU tensors
convert("parseq.ckpt", "model.safetensors", key="state_dict")
```

1. `key` selects a nested state dict, with dots for several levels (`state_dict`, `model.ema`). The selected mapping must hold only tensors, under string names; otherwise the error lists the other entries (for example `epoch`).
2. Names, dtypes, shapes and values are kept unchanged. Tensors that share memory are written as separate copies.
3. The output file is replaced atomically, from a staging file private to the call. Its metadata records the file name of the source, not its path.

Renaming the tensors to the names of a TysirAI graph is the job of the weight maps of rebuild repositories, not of the conversion.
