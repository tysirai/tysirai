"""Retina pack: classification of color fundus photographs (#397).

The encoders of the photographs are in `tysirai.packs.retina.nodes`.

Built on: the nodes: torchvision, timm, torch.
"""

from __future__ import annotations

from importlib.resources import files

from tysirai.core.taxonomy import register_taxonomy

register_taxonomy(files("tysirai.packs.retina") / "taxonomy.yaml")

from tysirai.packs.retina import nodes as nodes  # noqa: E402  (registers the nodes)
