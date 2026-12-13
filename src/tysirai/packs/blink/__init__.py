"""Blink pack (task video/blink/classification): a short clip of one eye, blink (1) or not (0).

Importing the pack registers its taxonomy and blueprint and the blink nodes
(`tysirai.packs.blink.nodes`): the temporal difference module and the temporal encoder. The
video nodes they follow (VideoMAE, the token pooling, the heads, R3D-18) are generic, in
`tysirai.nodes.video`. The graphs of the pack are in `graphs/`. They need the `video` extra.
"""

from importlib.resources import files

from tysirai.core.taxonomy import register_blueprint, register_taxonomy

register_taxonomy(files("tysirai.packs.blink") / "taxonomy.yaml")
register_blueprint(files("tysirai.packs.blink") / "blueprints" / "video-blink-classification.yaml")

from tysirai.packs.blink import nodes as nodes  # noqa: E402  (registers the nodes)
