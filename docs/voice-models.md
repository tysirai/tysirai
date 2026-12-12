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

## 3. Kinship heads

The heads of KinshipVoice (Bekhouche et al.) take the `embedding` of a speaker model and give
two representations, `left` (the parent clip) and `right` (the child clip); the evaluator
scores a trial with the head's `score` ([Protocols](protocols.md), Section 10). They train
with a `pairs/1` recipe ([Training](training.md), Section 6).

| Node | Head | Score |
|---|---|---|
| `voice.ParentAffine@1` | an affine map of the parent embedding | cosine |
| `voice.KinshipTripletNet@1` | the TripletNet of Sun et al. on standardized embeddings | minus the Euclidean distance |
| `voice.KinshipDisentangle@1` | the residual of a bottleneck that removes gender and language (adversarial, with reconstruction or variance terms) | cosine |
| `voice.KinshipHyperbolic@1` | Poincare-ball cones, after no first stage, the bottleneck or a null-space projection | minus the entailment energy |

The recipes in `tysirai/packs/voice/recipes` give every trained system of the paper for ECAPA
and ReDimNet. With torch 2.7.1 and 8 threads (the default of a `pairs/1` recipe), the heads
give the EER of the paper for the affine map, the bottleneck, the cones and the null-space
projection, which fits its classifiers on one BLAS thread. The TripletNet differs by up to
0.006 EER: the paper code standardizes test negatives with the statistics of the training
negatives, which depends on the label, and the head uses the child statistics for every right
clip. Another torch version or thread count moves the bottleneck results by up to about 0.02
EER.
