"""Voice pack (task audio/speaker/embedding): the audio input and the speaker models.

Importing the pack registers its taxonomy and blueprint, the graph input type `audio` (one
mono float32 waveform per sample at 16 kHz: a `(B, T)` batch, or a list of clips of different
lengths) and the speaker nodes (`tysirai.packs.voice.speakers`): ECAPA-TDNN (SpeechBrain), the
X-vector heads of WavLM and UniSpeech-SAT (transformers) and ReDimNet (ported from
IDRnD/ReDimNet). They need the `audio` extra.
"""

from importlib.resources import files

from tysirai.core.taxonomy import register_blueprint, register_taxonomy

register_taxonomy(files("tysirai.packs.voice") / "taxonomy.yaml")
register_blueprint(files("tysirai.packs.voice") / "blueprints" / "audio-speaker-embedding.yaml")

from tysirai.packs.voice import kinship as kinship  # noqa: E402
from tysirai.packs.voice import speakers as speakers  # noqa: E402  (registers the nodes)
