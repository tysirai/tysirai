# Converting original checkpoints

TysirAI models ship their weights as `model.safetensors`. Original checkpoints of other projects are often pickle files (`.pt`, `.pth`, `.pth.tar`, `.bin`, `.ckpt`), and loading a pickle can run code. `tysirai.models.safety` reads them without that risk and converts them to `safetensors`.

## 1. How a pickle checkpoint is read

1. `scan_checkpoint` lists the imports of the pickle with [picklescan](https://github.com/mmaitre314/picklescan), without running it. Any import that picklescan does not rate as innocuous (tensor rebuilders, storages, `OrderedDict`) is refused with `UnsafeCheckpointError`, which names the imports.
2. `torch.load(weights_only=True)` then loads the file with the restricted unpickler of torch. A file in the format before torch 1.6 (not a zip file), which torch 2.16 refuses with `weights_only=True`, is loaded with the same restricted unpickler, given to `torch.load` as its `pickle_module`. A file it refuses also raises `UnsafeCheckpointError`.

The file is read once into memory and both steps read those bytes, so it cannot change between the scan and the load. A file larger than `max_bytes` (4 GiB by default) is refused before it is scanned. Pickle checkpoints need torch 2.6 or later: older releases have a bypass of `weights_only` (CVE-2025-32434). Below torch 2.10 they load with a warning, because of a second flaw (CVE-2026-24747): use torch 2.10 or later where your GPU build allows it.

### 1.1 Pickled networks (`module=True`)

Some releases save the whole network (`torch.save(model)`), not its state dict, for example the DenseNets of TorchXRayVision. The pickle imports the classes of the network, and the old file format of torch stores their source code, so `weights_only=True` refuses it. `load_checkpoint(path, module=True)` reads such a file in two steps as well:

1. The scan accepts the imports that picklescan rates as suspicious (classes of the network), and still refuses the dangerous ones (`eval`, `os.system`, ...).
2. `torch.load` runs with an unpickler of ours. Its `find_class` returns what the restricted unpickler of torch allows (tensor rebuilders, storages, `OrderedDict`), maps the suspicious imports of the scan to an empty class, and refuses any other import. Unpickling only creates instances of the empty class and fills their attributes: no code of the network's classes runs, and their package need not be installed. A TorchScript archive is refused in this mode, since `torch.load` would give it to `torch.jit.load`, not to this unpickler.

The parameters and persistent buffers are then collected from the tree of submodules, with the names `state_dict` gives them. In a rebuild card, such a source has `module: true` ([Rebuild repositories](rebuild.md)).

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
