"""The face nodes moved to `tysirai.packs.face.nodes`; this name is kept for old imports."""

from tysirai.packs.face.nodes import *  # noqa: F403
from tysirai.packs.face.nodes import FOUND, LANDMARKS
from tysirai.packs.face.nodes import __all__ as _moved

__all__ = [*_moved, "FOUND", "LANDMARKS"]
