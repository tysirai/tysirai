"""Standard nodes shared by all packs.

This module is the `builtin` entry point of the `tysirai.nodes` group: importing it registers
its nodes.
"""

from tysirai.nodes import heads
from tysirai.vlm import generate, prompts

__all__ = ["generate", "heads", "prompts"]
