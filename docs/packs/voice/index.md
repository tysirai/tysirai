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

## 3. Models

`scripts/voice_models.py` writes the graphs (`catalog/configs/voice/<name>/config.json`), then
loads the authors' checkpoints with `load_checkpoint` (pickles scanned, every file checked
against its SHA-256), saves the model folders, and writes their fidelity sets (4 synthetic
voiced clips of 3 s, no recording of a person) and cards.

| Model | Weights | Dim | Weights license |
|---|---|---|---|
| `tysirai/ECAPA-Speaker@v1` | `embedding_model.ckpt` of speechbrain/spkrec-ecapa-voxceleb at `0f99f2d0` | 192 | Apache-2.0 |
| `tysirai/ReDimNet-B2-Speaker@v1` | `b2-vox2-ptn.pt` of the IDRnD/ReDimNet release `latest` (SHA-256 `c18a4292...`) | 192 | MIT |
| `tysirai/WavLM-XVector-Speaker@v1` | `pytorch_model.bin` of microsoft/wavlm-base-plus-sv at `feb593a6` | 512 | not stated |
| `tysirai/UniSpeechSat-XVector-Speaker@v1` | `pytorch_model.bin` of microsoft/unispeech-sat-base-plus-sv at `a492b4bf` | 512 | not stated |

The model cards of the two Microsoft repositories state no license, so these two models are
not published until it is known.

### Same outputs as the original code

The port was checked against the embeddings that the KinshipVoice code (`extract_embeddings.py`,
SpeechBrain `EncoderClassifier`, transformers `from_pretrained`, ReDimNet through `torch.hub`)
cached on CPU for the 4,475 clips of the released dataset (`scripts/voice_models.py parity`):

| Model | Clips | Lowest cosine (clip) | Mean cosine |
|---|---|---|---|
| `tysirai/ECAPA-Speaker@v1` | 4,475 | 0.9999997 (`S1636_1`) | 0.999999995 |
| `tysirai/ReDimNet-B2-Speaker@v1` | 4,475 | 0.9999998 (`S0032_1`) | 0.999999995 |
| `tysirai/WavLM-XVector-Speaker@v1` | 4,475 | 0.9999998 (`S0046_1`) | 0.999999994 |

UniSpeech-SAT has no cached embeddings in the KinshipVoice runs and was not compared.

### Results on KinshipVoice

Zero-shot cosine scoring on the test split, CPU, `tysirai.evaluate` with the protocols of
[Protocols](../../reference/protocols.md), Section 13, against the numbers of the KinshipVoice paper:

| Model | Matched EER [95% interval] | TAR at FAR 1 / 5 / 10% | Legacy EER (`eer_roc`) | Paper (matched / legacy) |
|---|---|---|---|---|
| `tysirai/ECAPA-Speaker@v1` | 0.3938 [0.3684, 0.4317] | 0.063 / 0.159 / 0.235 | 0.3022 | 0.394 / 0.302 |
| `tysirai/ReDimNet-B2-Speaker@v1` | 0.3971 [0.3684, 0.4312] | 0.063 / 0.149 / 0.229 | 0.2602 | 0.397 / 0.260 |
| `tysirai/WavLM-XVector-Speaker@v1` | 0.4610 [0.4317, 0.4919] | 0.035 / 0.111 / 0.168 | 0.4053 | 0.461 / 0.405 |

The values are equal in every digit to those of the KinshipVoice code run on the released data
(EER, interval and TAR). The matched protocol has 315 positive and 901 negative trials, the
legacy protocol 417 and 417. UniSpeech-SAT is not in the paper and was not evaluated.

## 4. Kinship heads

The heads of KinshipVoice (Bekhouche et al.) take the `embedding` of a speaker model and give
two representations, `left` (the parent clip) and `right` (the child clip); the evaluator
scores a trial with the head's `score` ([Protocols](../../reference/protocols.md), Section 10). They train
with a `pairs/1` recipe ([Training](../../guides/training.md), Section 6).

| Node | Head | Score |
|---|---|---|
| `voice.ParentAffine@1` | an affine map of the parent embedding | cosine |
| `voice.KinshipTripletNet@1` | the TripletNet of Sun et al. on standardized embeddings | minus the Euclidean distance |
| `voice.KinshipDisentangle@1` | the residual of a bottleneck that removes gender and language (adversarial, with reconstruction or variance terms) | cosine |
| `voice.KinshipHyperbolic@1` | Poincare-ball cones, after no first stage, the bottleneck or a null-space projection | minus the entailment energy |

The recipes in `tysirai/packs/voice/recipes` give every trained system of the paper for ECAPA
and ReDimNet. Trained on the embeddings of the paper (`train_pairs(..., embeddings=...)`), with
torch 2.7.1 and 8 threads (the default of a `pairs/1` recipe), the heads give the EER of the
paper for the affine map, the bottleneck, the cones and the null-space
projection, which fits its classifiers on one BLAS thread. The TripletNet differs by up to
0.006 EER: the paper code standardizes test negatives with the statistics of the training
negatives, which depends on the label, and the head uses the child statistics for every right
clip. Another torch version or thread count moves the bottleneck results by up to about 0.02
EER; the embeddings the speaker models of the catalog compute, which match those of the paper
to a cosine similarity above 0.9999997, move the trained heads by up to 0.023 EER (the
null-space projection on ReDimNet).
