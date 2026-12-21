# Taxonomy

The taxonomy describes the models of a task by the parts researchers already use: STR models
by their transformation, backbone, sequence modeling and prediction; age estimation models by
their backbone and their head. Each pack ships its own `taxonomy.yaml`; the core merges them
and knows no topic.

## 1. The taxonomy file of a pack

```yaml
schema: taxonomy/1
version: 1
tasks:
  cls/toy:
    aliases: [toy/old]          # task names used by graphs before the taxonomy existed
    roles:                      # role: the families that fit it
      backbone: [mlp]
      head: [linear, ordinal]
methods: [toynet]
```

1. A task name has at least two levels: `domain/task`, for example `text/str` or `face/age/real`.
2. Roles, families and methods are lowercase terms: letters, digits and `_`.
3. A task, or an alias, belongs to one file only.
4. `version` is raised when a term changes meaning or is removed.

A pack registers its file when its node plugin is imported, as it registers its nodes:

```python
from importlib.resources import files

from tysirai.core.taxonomy import register_taxonomy

register_taxonomy(files("my_pack") / "taxonomy.yaml")
```

## 2. Node declarations

A node declares its place when it is registered: each role it fills, with its family, and the
method it implements, if any. A node that is a whole model declares several roles.

```python
@register_node("cls.ToyNet@1", roles={"backbone": "mlp", "head": "linear"}, method="toynet")
class ToyNet(Node): ...
```

A node without a declaration, such as glue or a plain `torch.nn` module, is not in the record.

A role that only some arguments give (an optional stage) comes from the class method
`roles_for(args)`, added to the registered roles. `str.ResNetModel@1` registers
`backbone: resnet` and adds `sequence: bilstm` for `variant: ASTER` with `with_lstm: true`, the
configuration of `tysirai/ASTER-STR`.

```python
@classmethod
def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
    lstm = args.get("variant") == "ASTER" and bool(args.get("with_lstm", False))
    return {"sequence": "bilstm"} if lstm else {}
```

## 3. The taxonomy record of a model

The record is derived from the nodes of the graph, never written by hand:

```yaml
task: cls/toy
version: 1
roles:
  backbone:
    - {node: net, family: mlp, method: toynet}
  head:
    - {node: net, family: linear, method: toynet}
```

1. `task` is the task of the graph, or the task its alias names.
2. `version` is the version of the taxonomy of the task.
3. `roles` lists the nodes in each role, in execution order.

A role, family or method that the task does not know is an error. A graph whose task is not in
the taxonomy gets a record with its task and no version: it is marked, not refused.

## 4. Blueprints

A blueprint says how a model of a task is assembled: its roles in execution order, which are
required, and the families allowed in each. A role can be coupled with another: the STR decoder
follows the prediction family.

```yaml
schema: blueprint/1
blueprint: text/str
version: 1
roles:
  processor: {required: true, families: [resize, resize_pad]}
  transformation: {required: false, families: [tps, morn, affine_stn]}
  backbone: {required: true, families: [vgg, resnet, vit, foundation_encoder]}
  sequence: {required: false, families: [bilstm, transformer_encoder]}
  prediction: {required: true, families: [ctc, attention, srn, parallel_lm, decoupled, multi_granularity]}
  decoder: {required: true, coupled_with: prediction}
```

A pack registers its blueprints with `register_blueprint`. The record of a model names the
blueprint it fits (`blueprint: text/str@1`), or lists why it does not (`misfit`): a required
role missing, a role the blueprint does not have, a family not allowed, or roles out of order.
A graph with a `generate` role is a VLM and is checked against the generic `vlm` blueprint
(prompt, generate, parser).

A model that does not fit is allowed and marked: its card gives the reason in `blueprint_note`,
and `check_card` reports a misfit without one. The blueprints of the packs:

| Blueprint | Pack | Roles |
|---|---|---|
| `text/str` | str | processor, transformation, backbone, sequence, prediction, decoder |
| `face/age/real`, `face/age/apparent`, `face/age/group` | age | backbone, neck, head |
| `vlm` | core | prompt, generate, parser |

All 30 models of the STR board fit: the 22 STR models fit `text/str` and the 8 VLMs fit `vlm`.
The board rows carry the families of each role (`families`), and the Space filters the rows by
prediction family.

## 5. Deriving the record

`taxonomy_record(graph)` in `tysirai.core.taxonomy` derives the record. It is written into the
model card (`taxonomy`, see [Model cards](model-cards.md)) and into every run (`taxonomy` in
`run.json`, see [Evaluation and runs](../guides/evaluation.md)).
