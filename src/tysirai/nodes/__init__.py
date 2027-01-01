"""Standard nodes shared by all packs.

This module is the `builtin` entry point of the `tysirai.nodes` group: importing it registers
its nodes.
"""

from importlib.resources import files

from tysirai.core.taxonomy import register_blueprint
from tysirai.data import cifar as cifar
from tysirai.nodes import (
    arrays,
    exported,
    glue,
    heads,
    images,
    library,
    lidar,
    oracle,
    texture,
    video,
)
from tysirai.vlm import generate, prompts, score

register_blueprint(files("tysirai.vlm") / "blueprint.yaml")

__all__ = [
    "arrays",
    "exported",
    "generate",
    "glue",
    "heads",
    "images",
    "library",
    "lidar",
    "oracle",
    "prompts",
    "score",
    "texture",
    "video",
]
