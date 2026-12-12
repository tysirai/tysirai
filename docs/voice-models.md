# Voice models

The voice pack (`tysirai.packs.voice`) reads speech and gives one speaker embedding per clip.
Its nodes need the `audio` extra: `pip install 'tysirai[audio]'` (SpeechBrain, transformers,
torchaudio).

## 1. The `audio` input

A graph input of type `audio` is a batch of mono float32 waveforms at 16 kHz in `[-1, 1)`: a
`(B, T)` tensor, or a list of `(T,)` tensors of different lengths. Every speaker node takes the
list (`ragged`) and embeds each clip on its own, whole, without padding, so an embedding does
not depend on the other clips of the batch. `tysirai.data.audio.decode_audio` reads a clip of a
dataset (a WAV file, or the audio media of a parquet copy) in that form.

## 2. Nodes

| Node | Model | Built from |
|---|---|---|
| `voice.ECAPA@1` | ECAPA-TDNN (Desplanques et al., Interspeech 2020) | SpeechBrain modules: 80 filter banks, sentence mean normalization, ECAPA-TDNN; the steps of `EncoderClassifier.encode_batch` |
| `voice.WavLMXVector@1` | WavLM X-vector (Chen et al., IEEE JSTSP 2022) | `transformers.WavLMForXVector` and the `config.json` of the model repository (`config`) |
| `voice.UniSpeechSatXVector@1` | UniSpeech-SAT X-vector (Chen et al., ICASSP 2022) | `transformers.UniSpeechSatForXVector` and its `config.json` (`config`) |
| `voice.ReDimNet@1` | ReDimNet (Yakovlev et al., Interspeech 2024) | the code of IDRnD/ReDimNet at commit `ce039a6` (MIT, `tysirai.packs.voice.redimnet`) and the `model_config` of the checkpoint (`config`) |

Each node has one input, `audio`, and one output, `embedding` (`B, D`, not normalized). The
weights are the state of the node and are saved with the model.
