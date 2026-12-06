"""Standard nodes shared by all packs.

This module is the `builtin` entry point of the `tysirai.nodes` group: importing it registers
its nodes.
"""

from importlib.resources import files

from tysirai.core.taxonomy import register_blueprint
from tysirai.nodes import heads
from tysirai.vlm import generate, prompts

register_blueprint(files("tysirai.vlm") / "blueprint.yaml")

__all__ = ["generate", "heads", "prompts"]
