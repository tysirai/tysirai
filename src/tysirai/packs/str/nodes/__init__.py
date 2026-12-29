"""STR nodes ported from DTR (DeepTextRecognition): processing, feature extraction,
transformation, sequence modeling, prediction, tokenizers and glue; and the parser of VLM
answers.

This module is the `str` entry point of the `tysirai.nodes` group: importing it registers the
`str.*` node types. The node classes keep the names and the submodule attribute names of
DTR, so that DTR weights (`pipeline_modules.<node>.*`) map one to one to ours
(`nodes.<node>.*`). See docs/packs/str/index.md.
"""

from importlib.resources import files

from tysirai.core.taxonomy import register_blueprint, register_taxonomy
from tysirai.packs.str.nodes.abinet import ABINetModel
from tysirai.packs.str.nodes.aster import ASTERSequenceModelingWrapper, ASTERTPSModel
from tysirai.packs.str.nodes.backbones import CustomCNNv1, ResNetModel, VGGModel
from tysirai.packs.str.nodes.clip4str import CLIP4STRModel
from tysirai.packs.str.nodes.dan import CAMModel, DTDModel, ResNet45Model
from tysirai.packs.str.nodes.glue import AdaptiveAvgPoolModule, PermuteModule, SqueezeModule
from tysirai.packs.str.nodes.lmim import MAEEncoderModel
from tysirai.packs.str.nodes.maerec import MAERecModel, MAERecTokenizer
from tysirai.packs.str.nodes.mgp import (
    MGPSTRCharDecoder,
    MGPSTRFusion,
    MGPSTRModel,
    MGPSTRSubwordDecoder,
)
from tysirai.packs.str.nodes.moran import CustomASRNModel, CustomMORNModel
from tysirai.packs.str.nodes.parseq import PARSeqModel, PARSeqTokenizer
from tysirai.packs.str.nodes.pbbn import PBBN
from tysirai.packs.str.nodes.prediction import TextRecognitionAttentionModel
from tysirai.packs.str.nodes.processing import ImageProcessor, ImageProcessorDtype
from tysirai.packs.str.nodes.sequence import BiLSTMModel
from tysirai.packs.str.nodes.srn import SRNDecoder, TransformerEncoderv1
from tysirai.packs.str.nodes.tokenizers import (
    ASTERTokenizer,
    AttentionTokenizer,
    AttentionTokenizerModel,
    CTCTokenizer,
    DANTokenizer,
    SRNTokenizer,
)
from tysirai.packs.str.nodes.transformation import TPSModel
from tysirai.packs.str.nodes.vlm import WordParser, WordParser2

register_taxonomy(files("tysirai.packs.str") / "taxonomy.yaml")
register_blueprint(files("tysirai.packs.str") / "blueprints" / "text-str.yaml")

__all__ = [
    "PBBN",
    "ABINetModel",
    "ASTERSequenceModelingWrapper",
    "ASTERTPSModel",
    "ASTERTokenizer",
    "AdaptiveAvgPoolModule",
    "AttentionTokenizer",
    "AttentionTokenizerModel",
    "BiLSTMModel",
    "CAMModel",
    "CLIP4STRModel",
    "CTCTokenizer",
    "CustomASRNModel",
    "CustomCNNv1",
    "CustomMORNModel",
    "DANTokenizer",
    "DTDModel",
    "ImageProcessor",
    "ImageProcessorDtype",
    "MAEEncoderModel",
    "MAERecModel",
    "MAERecTokenizer",
    "MGPSTRCharDecoder",
    "MGPSTRFusion",
    "MGPSTRModel",
    "MGPSTRSubwordDecoder",
    "PARSeqModel",
    "PARSeqTokenizer",
    "PermuteModule",
    "ResNet45Model",
    "ResNetModel",
    "SRNDecoder",
    "SRNTokenizer",
    "SqueezeModule",
    "TPSModel",
    "TextRecognitionAttentionModel",
    "TransformerEncoderv1",
    "VGGModel",
    "WordParser",
    "WordParser2",
]
