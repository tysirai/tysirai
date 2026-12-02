# DTR configurations

The STR models of DTR (DeepTextRecognition) are described by a `PipelineConfig`: `inputs`, `modules`, `order`, `routing` and `outputs`. `tysirai.core.compat.dtr` converts it into a `graph/1` document, so these models run on TysirAI without a new upload.

```python
import json
from tysirai.core.compat.dtr import from_dtr

conversion = from_dtr(json.load(open("config.json", encoding="utf-8")))
document = conversion.document  # a graph/1 GraphDocument
conversion.notes  # what DTR did differently from its file
```

## 1. Conversion rules

1. Each module becomes a node. The type `DeepTextRecognition.X` becomes `str.X@1`; `torch.nn` classes keep their path. `config.args` becomes `args`.
2. `routing` lists ports by position and names outputs freely. Positions are mapped to the ports that the node class declares, in their order; plain `torch.nn` modules use the default signature (`x`, `out`). Every reference is rewritten.
3. `order` is checked to be a valid order of the bindings (every module after the modules it reads), then dropped: the graph derives its own order.
4. `inputs` become graph inputs of type `image`. The outputs of the `tokenizer` node are exported as `text:<port>`, for example `text:labels`; other outputs keep `node:port`.
5. DTR ignored the `padding` argument of its `ImageProcessor`. The converted graph computes what DTR computed, without padding, and every other value than `none` is listed in `notes`. Any other argument that the node does not accept is an error.

## 2. Weights

DTR weights are named `pipeline_modules.<module>.*`. `weight_map(document)` gives the weight map (see [Rebuild repositories](rebuild.md)) that renames them to `nodes.<module>.*`, and to `nodes.<module>.module.*` for plain `torch.nn` modules, which TysirAI wraps.

```python
from tysirai.core.compat.dtr import weight_map
from tysirai.models.remap import WeightMap, apply_map

state = apply_map(dtr_state, WeightMap.parse(weight_map(document)))
```
