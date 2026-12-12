"""Speaker embedding nodes: one embedding per clip, from the waveform.

Each node reads `audio`, mono float32 waveforms at 16 kHz, as a `(B, T)` batch or as a list
of clips of different lengths (`ragged`), and embeds every clip on its own, whole, without
padding: the outputs do not depend on the other clips of the batch. The embeddings are not
normalized; a verification protocol scores two clips by their cosine similarity.

- `voice.ECAPA@1`: ECAPA-TDNN (Desplanques et al., Interspeech 2020) as SpeechBrain builds it
  for `speechbrain/spkrec-ecapa-voxceleb`: 80 filter banks, sentence mean normalization, the
  ECAPA-TDNN embedding model; the steps of `EncoderClassifier.encode_batch`.
- `voice.WavLMXVector@1` and `voice.UniSpeechSatXVector@1`: the X-vector heads of
  transformers (`WavLMForXVector`, `UniSpeechSatForXVector`), built from the `config.json` of
  the model repository (`config`); the raw waveform, an attention mask of ones, as the
  `Wav2Vec2FeatureExtractor` of `microsoft/wavlm-base-plus-sv` gives them (`do_normalize`
  false).
- `voice.ReDimNet@1`: ReDimNet (Yakovlev et al., Interspeech 2024), the `ReDimNetWrap` of
  IDRnD/ReDimNet (`tysirai.packs.voice.redimnet`), built from the `model_config` of its
  checkpoint (`config`).

The weights are the state of the node (saved with the model); the conversion scripts read
the authors' checkpoints with `load_checkpoint`.

Built on: torch, SpeechBrain (ECAPA), transformers (X-vectors), torchaudio (ReDimNet features).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import torch

from tysirai.core.graph import register_input_type
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag

AUDIO = register_tag("audio")
EMBEDDING = register_tag("speaker.embedding")
_AUDIO = Tensor("B", "T", semantic=AUDIO)
_EMBEDDING = Tensor("B", "D", semantic=EMBEDDING)
register_input_type("audio", _AUDIO)

ECAPA_CHANNELS = [1024, 1024, 1024, 1024, 3072]
ECAPA_KERNELS = [5, 3, 3, 3, 1]
ECAPA_DILATIONS = [1, 2, 3, 4, 1]

__all__ = ["AUDIO", "ECAPA", "EMBEDDING", "ReDimNet", "UniSpeechSatXVector", "WavLMXVector"]


def _clips(audio: Any) -> list[torch.Tensor]:
    """The clips of an `audio` input: rows of a `(B, T)` tensor, or a list of `(T,)` tensors."""
    if isinstance(audio, torch.Tensor):
        if audio.dim() != 2:
            raise ValueError(f"audio: expected (B, T), got {tuple(audio.shape)}")
        return list(audio.float())
    clips = [torch.as_tensor(c).float() for c in audio]
    if any(c.dim() != 1 for c in clips):
        raise ValueError("audio: each clip of a list is one waveform (T,)")
    return clips


class _Speaker(Node):
    """A speaker model: `embed` gives the embedding `(D,)` of one waveform `(T,)`."""

    ragged: ClassVar[frozenset[str]] = frozenset({"audio"})
    inputs: ClassVar[dict[str, Port]] = {"audio": _AUDIO}
    outputs: ClassVar[dict[str, Port]] = {"embedding": _EMBEDDING}
    dim: int

    def embed(self, wave: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, **inputs: Any) -> dict[str, Any]:
        device = next(self.parameters()).device
        clips = _clips(inputs["audio"])
        if not clips:
            return {"embedding": torch.zeros(0, self.dim, device=device)}
        return {"embedding": torch.stack([self.embed(c.to(device)) for c in clips])}


@register_node("voice.ECAPA@1", roles={"backbone": "tdnn"}, method="ecapa")
class ECAPA(_Speaker):
    """ECAPA-TDNN with the features of SpeechBrain (see the module docstring)."""

    def __init__(
        self,
        n_mels: int = 80,
        channels: Sequence[int] = tuple(ECAPA_CHANNELS),
        kernel_sizes: Sequence[int] = tuple(ECAPA_KERNELS),
        dilations: Sequence[int] = tuple(ECAPA_DILATIONS),
        attention_channels: int = 128,
        lin_neurons: int = 192,
    ) -> None:
        super().__init__()
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization

        self.dim = lin_neurons
        self.features = Fbank(n_mels=n_mels)
        self.norm = InputNormalization(norm_type="sentence", std_norm=False)
        self.model = ECAPA_TDNN(
            input_size=n_mels, channels=list(channels), kernel_sizes=list(kernel_sizes),
            dilations=list(dilations), attention_channels=attention_channels,
            lin_neurons=lin_neurons,
        )  # fmt: skip

    def embed(self, wave: torch.Tensor) -> torch.Tensor:
        lens = torch.ones(1, device=wave.device)
        feats = self.norm(self.features(wave[None]), lens)
        return self.model(feats, lens).reshape(-1)


class _XVector(_Speaker):
    """An X-vector head of transformers, built from the `config.json` of its repository."""

    architecture: ClassVar[str]

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        import transformers

        model_class = getattr(transformers, self.architecture)
        settings = model_class.config_class.from_dict(dict(config))
        self.dim = int(settings.xvector_output_dim)
        self.net = model_class(settings).eval()

    def embed(self, wave: torch.Tensor) -> torch.Tensor:
        mask = torch.ones(1, len(wave), dtype=torch.long, device=wave.device)
        return self.net(input_values=wave[None], attention_mask=mask).embeddings.reshape(-1)


@register_node("voice.WavLMXVector@1", roles={"backbone": "ssl_transformer"}, method="wavlm")
class WavLMXVector(_XVector):
    """`WavLMForXVector` of transformers."""

    architecture = "WavLMForXVector"


@register_node(
    "voice.UniSpeechSatXVector@1", roles={"backbone": "ssl_transformer"}, method="unispeech_sat"
)
class UniSpeechSatXVector(_XVector):
    """`UniSpeechSatForXVector` of transformers."""

    architecture = "UniSpeechSatForXVector"


@register_node("voice.ReDimNet@1", roles={"backbone": "redimnet"}, method="redimnet")
class ReDimNet(_Speaker):
    """ReDimNet with the `model_config` of its checkpoint (for example b2, VoxCeleb2, `ptn`)."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        settings = dict(config)
        refused = {  # the embedding path of the port: no classifier head or other variants
            "num_classes": None, "head_activation": None, "return_all_outputs": False,
            "tf_optimized_arch": False,
        }  # fmt: skip
        for key, default in refused.items():
            if settings.get(key, default) != default:
                raise ValueError(f"voice.ReDimNet@1: {key}={settings[key]!r} is not supported")
        if settings.get("feat_type", "pt") not in ("pt", "pt_mel"):
            raise ValueError(f"voice.ReDimNet@1: feat_type={settings['feat_type']!r} is not "
                             "supported; expected 'pt' or 'pt_mel'")  # fmt: skip
        from tysirai.packs.voice.redimnet.model import ReDimNetWrap  # after the checks

        self.dim = int(settings.get("embed_dim", 192))
        self.shortest = 256  # n_fft // 2 of MelBanks: a clip this short cannot be reflect-padded
        self.net = ReDimNetWrap(**settings)
        for module in self.net.modules():  # the STFT window is a view; safetensors saves no views
            for key, buffer in module._buffers.items():
                if buffer is not None:
                    module._buffers[key] = buffer.clone()

    def embed(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.shape[-1] <= self.shortest:  # not scored: the evaluator skips a non-finite one
            return torch.full((self.dim,), float("nan"), device=wave.device)
        return self.net(wave[None]).reshape(-1)
