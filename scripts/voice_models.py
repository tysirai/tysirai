"""Graphs, model folders, fidelity sets and cards of the speaker models of the voice pack.

    python scripts/voice_models.py configs --weights DIR            # catalog/configs/voice/<name>
    python scripts/voice_models.py stage --weights DIR --staging DIR  # folders, fidelity, cards
    python scripts/voice_models.py parity --staging DIR --name ECAPA-Speaker \\
        --pairs PAIRS.csv --embeddings EMB.pt --root ROOT             # against cached embeddings

1. `configs` writes the graph of every model: one speaker node, the `audio` input, the output
   `embedding`. The node arguments of the X-vector and ReDimNet models are the configurations
   of the authors' files (`config.json`, `model_config`), read from `--weights`.
2. `stage` loads the authors' checkpoint of each model with `load_checkpoint` (pickles are
   scanned, no pickled code runs; every file is checked against its SHA-256), saves the model
   folder `DIR/<name>` with its weights, runs it on 4 synthetic voiced clips (no recording of
   a person) and writes the fidelity set and the card, checked with `check_card`. Files missing
   from `--weights` are downloaded from their pinned sources.
3. `parity` embeds the clips of the KinshipVoice code (`data/kinship_voice_pairs.csv` of
   `prepare_data.py`) with a staged model and compares each embedding with the embedding that
   the paper's code cached for the same file (`extract_embeddings.py`), by cosine similarity.

Built on: tysirai (GraphModel, load_checkpoint, make_fidelity_set, make_card), torch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "voice"
FIDELITY = "fidelity"
TASK = "audio/speaker/embedding"
VOXCELEB = "CC-BY-4.0"  # VoxCeleb1 and 2 (the audio files are not ours to grant)

MODELS: dict[str, dict[str, Any]] = {
    "ECAPA-Speaker": {
        "node": "voice.ECAPA@1",
        "source": {
            "file": "embedding_model.ckpt",
            "url": "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/"
            "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/embedding_model.ckpt",
            "hub": (
                "speechbrain/spkrec-ecapa-voxceleb",
                "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
            ),
            "sha256": "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
        },
        "prefix": "model.",
        "license": "Apache-2.0",
        "paper": (
            "Desplanques, Thienpondt and Demuynck, ECAPA-TDNN: Emphasized Channel Attention, "
            "Propagation and Aggregation in TDNN Based Speaker Verification, Interspeech 2020"
        ),
        "code": "https://github.com/speechbrain/speechbrain",
        "weights": "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb",
        "trained_on": [{"dataset": "VoxCeleb1"}, {"dataset": "VoxCeleb2"}],
        "notes": [
            "`embedding_model.ckpt` of speechbrain/spkrec-ecapa-voxceleb at commit 0f99f2d0 "
            "(Apache-2.0), loaded unchanged; the classifier head of the repository is not used.",
            "The steps of SpeechBrain `EncoderClassifier.encode_batch`: 80 filter banks, "
            "sentence mean normalization, ECAPA-TDNN; the whole clip, without padding.",
        ],
    },
    "ReDimNet-B2-Speaker": {
        "node": "voice.ReDimNet@1",
        "source": {
            "file": "b2-vox2-ptn.pt",
            "url": "https://github.com/IDRnD/ReDimNet/releases/download/latest/b2-vox2-ptn.pt",
            "sha256": "c18a42926878bc8ac079623fbf36f0bc8054cda1199e96fbe1a3f8e131796647",
            "key": "state_dict",
        },
        "prefix": "net.",
        "license": "MIT",
        "paper": (
            "Yakovlev, Makarov, Balykin, Malov, Okhotnikov and Torgashov, Reshape Dimensions "
            "Network for Speaker Recognition, Interspeech 2024"
        ),
        "code": "https://github.com/IDRnD/ReDimNet/tree/ce039a624cb99fe127702ceb94c6080090e5032f",
        "weights": "https://github.com/IDRnD/ReDimNet/releases/tag/latest",
        "trained_on": [{"dataset": "VoxCeleb2"}],
        "notes": [
            "The b2 model trained on VoxCeleb2 (`ptn`), `b2-vox2-ptn.pt` of the IDRnD/ReDimNet "
            "release `latest` (MIT); its SHA-256 is that of the file used in the KinshipVoice "
            "paper. The code is that of commit ce039a62 (`tysirai.packs.voice.redimnet`).",
            "72 mel bands, hop 240 (15 ms); the whole clip, without padding.",
        ],
    },
    "WavLM-XVector-Speaker": {
        "node": "voice.WavLMXVector@1",
        "source": {
            "file": "pytorch_model.bin",
            "url": "https://huggingface.co/microsoft/wavlm-base-plus-sv/blob/"
            "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/pytorch_model.bin",
            "hub": ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"),
            "sha256": "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
            "config_sha256": "c6ac8c0ce55b18d4612677931036fe5ce78093e87361c552a173f00a0bb07514",
        },
        "prefix": "net.",
        "license": "unknown",  # the model card states none; ask before publishing (see notes)
        "paper": (
            "Chen et al., WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech "
            "Processing, IEEE Journal of Selected Topics in Signal Processing 16(6), 2022"
        ),
        "code": "https://github.com/huggingface/transformers",
        "weights": "https://huggingface.co/microsoft/wavlm-base-plus-sv",
        "trained_on": [{"dataset": "VoxCeleb1", "role": "finetune"}],
        "notes": [
            "`pytorch_model.bin` of microsoft/wavlm-base-plus-sv at commit feb593a6, loaded "
            "unchanged. The model card of the repository states no license.",
            "The raw waveform with an attention mask of ones, as Wav2Vec2FeatureExtractor of "
            "the repository gives it (`do_normalize` false); the whole clip, without padding.",
        ],
    },
    "UniSpeechSat-XVector-Speaker": {
        "node": "voice.UniSpeechSatXVector@1",
        "source": {
            "file": "pytorch_model.bin",
            "url": "https://huggingface.co/microsoft/unispeech-sat-base-plus-sv/blob/"
            "a492b4bf41b1bd2fa6e6d07c6eae573b3f711b66/pytorch_model.bin",
            "hub": (
                "microsoft/unispeech-sat-base-plus-sv",
                "a492b4bf41b1bd2fa6e6d07c6eae573b3f711b66",
            ),
            "sha256": "a52dc0c7104acafe08376e4cb97369b2d9ec4875b9b26ac3f134b27e1144a199",
            "config_sha256": "4a8f9ce71ce66eed2b684d11820daa97d33ad7b52b20a852986e787b8dda841a",
        },
        "prefix": "net.",
        "license": "unknown",  # the model card states none; ask before publishing
        "paper": (
            "Chen et al., UniSpeech-SAT: Universal Speech Representation Learning with Speaker "
            "Aware Pre-Training, ICASSP 2022"
        ),
        "code": "https://github.com/huggingface/transformers",
        "weights": "https://huggingface.co/microsoft/unispeech-sat-base-plus-sv",
        "trained_on": [{"dataset": "VoxCeleb1", "role": "finetune"}],
        "notes": [
            "`pytorch_model.bin` of microsoft/unispeech-sat-base-plus-sv at commit a492b4bf, "
            "loaded unchanged. The model card of the repository states no license.",
            "The raw waveform with an attention mask of ones (`do_normalize` false); the whole "
            "clip, without padding.",
        ],
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_file(weights: Path, name: str, file: str, sha256: str) -> Path:
    """The authors' file `file` of model `name` in `weights/<name>/`, downloaded from its
    pinned source when missing; refused when its SHA-256 differs."""
    spec = MODELS[name]["source"]
    path = weights / name / file
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        if "hub" in spec:
            from tysirai.hosts.pinned import fetch_hub

            repo, revision = spec["hub"]
            path.write_bytes(fetch_hub(repo, revision, file, sha256).read_bytes())
        else:
            with urllib.request.urlopen(spec["url"], timeout=120) as response:
                path.write_bytes(response.read())
    if _sha256(path) != sha256:
        raise SystemExit(f"{path} does not have the SHA-256 {sha256}")
    return path


def node_args(name: str, weights: Path) -> dict[str, Any]:
    """The node arguments: the configuration of the authors' files."""
    spec = MODELS[name]
    source = spec["source"]
    if spec["node"] == "voice.ECAPA@1":
        return {}  # the defaults are the hyperparameters of spkrec-ecapa-voxceleb
    if spec["node"] == "voice.ReDimNet@1":
        from tysirai.models.safety import load_checkpoint_bytes

        path = source_file(weights, name, source["file"], source["sha256"])
        load_checkpoint_bytes(path.read_bytes(), path.name, key="state_dict")  # scanned first
        # the config is numbers and lists next to the tensors: the restricted unpickler reads it
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = dict(data["model_config"])
        return {"config": json.loads(json.dumps(config))}  # tuples as lists, as JSON
    path = source_file(weights, name, "config.json", source["config_sha256"])
    config = json.loads(path.read_text(encoding="utf-8"))
    # the 1,211 speaker names of the training set: only their number sizes the loss head
    config["num_labels"] = len(config.pop("id2label"))
    config.pop("label2id")
    return {"config": config}


def graph(name: str, weights: Path) -> dict[str, Any]:
    """The `graph/1` document of one model."""
    return {
        "schema": "graph/1",
        "task": TASK,
        "inputs": {"audio": "audio"},
        "nodes": {
            "speaker": {
                "type": MODELS[name]["node"],
                "args": node_args(name, weights),
                "inputs": {"audio": "audio"},
            }
        },
        "outputs": {"embedding": "speaker:embedding"},
    }


def load_weights(model: Any, name: str, weights: Path) -> None:
    """The authors' tensors, renamed to the node and loaded with `strict=True`."""
    from tysirai.models.safety import load_checkpoint

    spec = MODELS[name]
    source = spec["source"]
    path = source_file(weights, name, source["file"], source["sha256"])
    tensors = load_checkpoint(path, key=source.get("key"))
    if spec["node"] in ("voice.WavLMXVector@1", "voice.UniSpeechSatXVector@1"):
        tensors = _transformers_names(model, tensors)
    node = "executor.nodes.speaker."
    state = {node + spec["prefix"] + k: v for k, v in tensors.items()}
    fixed = {k: v for k, v in model.state_dict().items() if k not in state}
    unexpected = sorted(set(state) - set(model.state_dict()))
    if unexpected:
        raise SystemExit(f"{name}: tensors {unexpected[:5]} are not in the node")
    # tensors that the constructor fixes and the checkpoint does not hold (SpeechBrain's
    # delta kernel) are listed, so that a missing learned tensor is never kept silently
    if spec["node"] == "voice.ECAPA@1":
        assert set(fixed) == {node + "features.compute_deltas.kernel"}, sorted(fixed)
    elif fixed:
        raise SystemExit(f"{name}: no tensors for {sorted(fixed)[:5]}")
    model.load_state_dict({**fixed, **state}, strict=True)


def _transformers_names(model: Any, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The names of an old transformers checkpoint in the current module: the weight norm of
    the positional convolution is a parametrization (`weight_g`, `weight_v` to
    `parametrizations.weight.original0`, `original1`), as `from_pretrained` renames them."""
    names = {k.split("executor.nodes.speaker.net.", 1)[1] for k in model.state_dict()}
    out = {}
    for k, v in tensors.items():
        if k not in names and k.endswith(("weight_g", "weight_v")):
            k = (
                k[: -len("weight_g")]
                + "parametrizations.weight.original"
                + ("0" if k.endswith("_g") else "1")
            )
        out[k] = v
    return out


def synthetic_voices(n: int = 4, seconds: float = 3.0, rate: int = 16000) -> torch.Tensor:
    """`n` voiced clips `(n, T)`: harmonics of a gliding pitch (110 to 240 Hz) under a
    vowel-like envelope, with syllable-rate amplitude and a little noise. No recording of a
    person, so the fidelity set can be published."""
    t = torch.arange(int(seconds * rate), dtype=torch.float64) / rate
    g = torch.Generator().manual_seed(0)
    clips = []
    for i in range(n):
        f0 = 110 + 40 * i + 15 * torch.sin(2 * math.pi * (0.7 + 0.2 * i) * t)
        phase = 2 * math.pi * torch.cumsum(f0, 0) / rate
        formants = (700 + 60 * i, 1200 + 150 * i, 2600)
        wave = torch.zeros_like(t)
        for h in range(1, 30):
            freq = h * (110 + 40 * i)
            gain = sum(math.exp(-(((freq - f) / 150) ** 2)) for f in formants) + 0.05
            wave += gain / h * torch.sin(h * phase)
        wave *= 0.6 + 0.4 * torch.sin(2 * math.pi * 4.0 * t) ** 2
        wave += 0.01 * torch.randn(len(t), generator=g, dtype=torch.float64)
        clips.append(0.3 * wave / wave.abs().max())
    return torch.stack(clips).float()


def select(name: str | None) -> list[str]:
    if name is None:
        return list(MODELS)
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}; one of {list(MODELS)}")
    return [name]


def cmd_configs(options: argparse.Namespace) -> None:
    import tysirai.packs.voice  # noqa: F401  (the speaker nodes)

    for name in select(options.model):
        path = CONFIGS / name / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(graph(name, Path(options.weights)), indent=2) + "\n",
                        encoding="utf-8", newline="\n")  # fmt: skip
        print(f"wrote {path.relative_to(ROOT)}")


def cmd_stage(options: argparse.Namespace) -> None:
    import tysirai.packs.voice  # noqa: F401  (the speaker nodes)
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    weights, staging = Path(options.weights), Path(options.staging)
    clips = synthetic_voices()
    for name in select(options.model):
        spec = MODELS[name]
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        if config != graph(name, weights):
            raise SystemExit(f"{name}: config.json is not up to date; run the configs stage")
        folder = staging / name
        model = GraphModel(config).eval()
        load_weights(model, name, weights)
        model.save_pretrained(folder)
        make_fidelity_set(model, {"audio": clips}, folder / FIDELITY)
        card = make_card(
            folder,
            name=f"tysirai/{name}",
            version="v1",
            licenses={"code": "Apache-2.0", "weights": spec["license"], "training_data": VOXCELEB},
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": spec["weights"],
                "training_data": spec["trained_on"],
            },
            fidelity={"set": FIDELITY, "tolerances": {"embedding": {"atol": 1e-4, "rtol": 1e-4}}},
            notes=[
                *spec["notes"],
                "Input: mono float32 waveforms at 16 kHz, `(B, T)` or a list of clips of "
                "different lengths; output: one embedding per clip, not normalized.",
                "Used for the zero-shot baselines of KinshipVoice (Bekhouche et al.); the "
                "protocol `voice/kinship-matched@v1` scores pairs of clips by cosine similarity.",
                f"The fidelity outputs were produced on {options.device_name} from 4 synthetic "
                "voiced clips of 3 s.",
            ],
        )
        card.save(folder)
        check_card(folder)
        print(f"{name}: staged in {folder}")


def cmd_parity(options: argparse.Namespace) -> None:
    """Cosine similarity between our embedding and the cached one of every clip."""
    import csv

    import tysirai.packs.voice  # noqa: F401  (the speaker nodes)
    from tysirai.core.model import GraphModel
    from tysirai.data.audio import decode_audio
    from tysirai.models.safety import load_checkpoint

    model = GraphModel.from_pretrained(Path(options.staging) / options.name).eval()
    cached = load_checkpoint(options.embeddings, max_bytes=256 * 2**20)  # a few MB per front end
    with open(options.pairs, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = sorted({r[k] for r in rows for k in ("parent_audio_path", "child_audio_path")})
    paths = paths[: options.limit] if options.limit else paths
    sims: list[float] = []
    worst: tuple[float, str] = (2.0, "")
    with torch.inference_mode():
        for i, rel in enumerate(paths):
            ours = model(audio=[decode_audio(Path(options.root) / rel)])["embedding"][0]
            ref = cached[rel].float().reshape(-1)
            sim = float(torch.nn.functional.cosine_similarity(ours, ref, dim=0))
            sims.append(sim)
            worst = min(worst, (sim, rel))
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(paths)} clips, minimum cosine {worst[0]:.8f}")
    report = {
        "model": options.name,
        "clips": len(sims),
        "min_cosine": worst[0],
        "min_clip": worst[1],
        "mean_cosine": sum(sims) / len(sims),
        "below_0.99999": sum(s < 0.99999 for s in sims),
    }
    print(json.dumps(report, indent=1))
    if options.out:
        Path(options.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    commands: dict[str, Callable[[argparse.Namespace], None]] = {
        "configs": cmd_configs, "stage": cmd_stage, "parity": cmd_parity,
    }  # fmt: skip
    configs = sub.add_parser("configs")
    configs.add_argument("--weights", required=True, help="folder of the authors' files")
    configs.add_argument("--model")
    stage = sub.add_parser("stage")
    stage.add_argument("--weights", required=True, help="folder of the authors' files")
    stage.add_argument("--staging", required=True)
    stage.add_argument("--model")
    stage.add_argument("--device-name", default="CPU")
    parity = sub.add_parser("parity")
    parity.add_argument("--staging", required=True)
    parity.add_argument("--name", required=True, choices=list(MODELS))
    parity.add_argument("--pairs", required=True, help="data/kinship_voice_pairs.csv")
    parity.add_argument("--embeddings", required=True, help="cache/embeddings_<frontend>.pt")
    parity.add_argument("--root", required=True, help="folder the clip paths are relative to")
    parity.add_argument("--limit", type=int)
    parity.add_argument("--out")
    options = parser.parse_args()
    commands[options.command](options)


if __name__ == "__main__":
    main()
