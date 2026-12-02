"""STR nodes ported from DTR (DeepTextRecognition): processing, feature extraction,
transformation, sequence modeling, prediction, tokenizers and glue.

This module is the `str` entry point of the `tysirai.nodes` group: importing it registers the
`str.*` node types. The node classes keep the names and the submodule attribute names of
DTR, so that DTR weights (`pipeline_modules.<node>.*`) map one to one to ours
(`nodes.<node>.*`). See docs/str-nodes.md.
"""

from tysirai.packs.str.nodes.backbones import CustomCNNv1, ResNetModel, VGGModel
from tysirai.packs.str.nodes.glue import AdaptiveAvgPoolModule, PermuteModule, SqueezeModule
from tysirai.packs.str.nodes.prediction import TextRecognitionAttentionModel
from tysirai.packs.str.nodes.processing import ImageProcessor
from tysirai.packs.str.nodes.sequence import BiLSTMModel
from tysirai.packs.str.nodes.tokenizers import AttentionTokenizer, CTCTokenizer
from tysirai.packs.str.nodes.transformation import TPSModel

__all__ = [
    "AdaptiveAvgPoolModule",
    "AttentionTokenizer",
    "BiLSTMModel",
    "CTCTokenizer",
    "CustomCNNv1",
    "ImageProcessor",
    "PermuteModule",
    "ResNetModel",
    "SqueezeModule",
    "TPSModel",
    "TextRecognitionAttentionModel",
    "VGGModel",
]
