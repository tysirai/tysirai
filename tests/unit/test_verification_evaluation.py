"""Verification evaluation: the trial metrics, audio decoding, the protocol checks and a run end
to end on a parquet copy with two audio media per sample."""

from __future__ import annotations

import hashlib
import io
import json
import wave
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file

from tysirai.catalog.cards import Cluster, DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.audio import decode_audio
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.metrics.verification import (
    LOW_FAR,
    MIN_DCF,
    _counts,
    _low_value,
    eer,
    eer_interval,
    eer_interval_clusters,
    eer_roc,
    min_dcf,
    score_trials,
    tar_at_far,
    tar_at_low_far,
)
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.eval.scorers import score_records
from tysirai.hosts.integrity import sha256_file
from tysirai.packs.voice import kinship as kinship
from tysirai.packs.voice.speakers import EMBEDDING
from tysirai.runs.store import RunStore


def _wav(samples: np.ndarray, rate: int = 16000, width: int = 2) -> bytes:
    """A PCM WAV file of `samples` (frames, channels) in [-1, 1)."""
    frames = samples if samples.ndim == 2 else samples[:, None]
    scale = {2: 32768, 4: 2147483648}[width]
    ints = np.round(frames * scale).astype({2: "<i2", 4: "<i4"}[width])
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(frames.shape[1])
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(ints.tobytes())
    return out.getvalue()


# metrics


def test_eer_of_separated_and_reversed_scores() -> None:
    assert eer(np.array([0.9, 0.8]), np.array([0.1, 0.2, 0.3])) == 0.0
    assert eer(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 1.0


def test_eer_counts_each_positive_once_and_pools_the_negatives() -> None:
    # one positive at 0.5 and three negatives: 0.4 below it, 0.6 and 0.7 above. FRR and FAR at
    # the thresholds 0.4, 0.5, 0.6, 0.7: (0, 1), (0, 2/3), (1, 2/3), (1, 1/3); the closest pair
    # is at 0.6, so the EER is (1 + 2/3) / 2
    assert eer(np.array([0.5]), np.array([0.4, 0.6, 0.7])) == pytest.approx(5 / 6)


def test_eer_with_ties() -> None:
    # all scores equal: at that threshold everything is accepted, FRR 0 and FAR 1
    assert eer(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5


def test_eer_of_an_empty_side_is_nan() -> None:
    assert np.isnan(eer(np.array([]), np.array([0.1])))
    assert np.isnan(eer_roc(np.array([0.1]), np.array([])))


def test_eer_roc_drops_collinear_points_as_scikit_learn() -> None:
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.RandomState(1)
    for _ in range(20):
        pos = np.round(rng.normal(0.3, 0.2, 40), 2)  # rounded: many ties
        neg = np.round(rng.normal(0.1, 0.2, 60), 2)
        scores, labels = np.r_[pos, neg], np.r_[np.ones(40), np.zeros(60)]
        fpr, tpr, _ = metrics.roc_curve(labels, scores)
        fnr = 1 - tpr  # in the order of `compute_eer` of the ported code, bit for bit
        i = np.nanargmin(np.abs(fnr - fpr))
        assert eer_roc(pos, neg) == (fpr[i] + fnr[i]) / 2


def test_eer_interval_is_reproducible_and_contains_the_eer() -> None:
    rng = np.random.RandomState(0)
    pos, neg = rng.normal(0.4, 0.1, 50), rng.normal(0.2, 0.1, 150)
    low, high = eer_interval(pos, neg, n=200)
    assert (low, high) == eer_interval(pos, neg, n=200)
    assert low <= eer(pos, neg) <= high


def _speakers(rng: np.random.Generator, speakers: int, clips: int) -> tuple[np.ndarray, ...]:
    """A balanced list over simulated speakers: score, label and the two speakers of a trial."""
    hard = rng.uniform(0.6, 1.4, (speakers, 1, 1))
    x = rng.normal(size=(speakers, 1, 12)) + 1.15 * hard * rng.normal(size=(speakers, clips, 12))
    flat = (x / np.linalg.norm(x, axis=2, keepdims=True)).reshape(-1, 12)
    who = np.repeat(np.arange(speakers), clips)
    i, j = np.triu_indices(len(who), 1)
    same = np.flatnonzero(who[i] == who[j])
    other = rng.choice(np.flatnonzero(who[i] != who[j]), len(same), replace=False)
    i, j = np.r_[i[same], i[other]], np.r_[j[same], j[other]]
    trials = np.stack([who[i], who[j]], axis=1)
    return (flat[i] * flat[j]).sum(1), (who[i] == who[j]).astype(int), trials


def test_the_interval_of_whole_speakers_holds_the_true_eer() -> None:
    rng = np.random.default_rng(0)
    score, label, _ = _speakers(rng, 1000, 10)
    true = eer(score[label == 1], score[label == 0])
    trials_hold = speakers_hold = 0
    for _ in range(40):
        score, label, who = _speakers(rng, 40, 10)
        low, high = eer_interval(score[label == 1], score[label == 0], n=100)
        trials_hold += low <= true <= high
        found, left_out = eer_interval_clusters(score, label, who, n=200)
        assert found is not None and left_out == 0
        speakers_hold += found[0] <= true <= found[1]
    assert trials_hold <= 32 and speakers_hold >= 34  # of 40; 95% is 38


def test_speakers_of_one_trial_each_give_nearly_the_interval_of_the_trials() -> None:
    rng = np.random.default_rng(0)
    label = np.repeat([1, 0], 600)
    score = rng.normal(size=1200) + label
    who = np.arange(1200)
    low, high = eer_interval(score[label == 1], score[label == 0])
    found, _ = eer_interval_clusters(score, label, np.stack([who, who], axis=1))
    assert found == pytest.approx((low, high), abs=0.006)


def test_the_resamples_without_a_kind_of_trial_are_left_out_and_counted() -> None:
    who = np.array([[0, 0], [1, 1], [0, 1]])  # the negative needs both speakers
    found = score_trials([0.9, 0.8, 0.1], [1, 1, 0], metrics=["eer"], clusters=who)
    assert found.interval == (0.0, 0.0)
    assert 800 < found.left_out < 1200  # half of the draws of two speakers hold one only
    alone = score_trials([0.9, 0.1], [1, 0], metrics=["eer"], clusters=np.zeros((2, 2), int))
    assert alone.interval is None  # one speaker
    with pytest.raises(ValueError, match="two cluster numbers per trial"):
        score_trials([0.9, 0.1], [1, 0], metrics=["eer"], clusters=np.zeros(2, int))


def test_tar_at_far_takes_the_negative_of_its_rank_from_the_top() -> None:
    neg = np.arange(100) / 100  # 0.00 to 0.99
    pos = np.array([0.985, 0.95, 0.5])
    # FAR 1%: floor(0.01 * 100) = 1, the threshold is the second highest negative, 0.98
    assert tar_at_far(pos, neg, 0.01) == pytest.approx(1 / 3)
    assert tar_at_far(pos, neg, 0.05) == pytest.approx(2 / 3)  # threshold 0.94


def test_score_trials_counts_the_failed_trials_apart() -> None:
    result = score_trials([0.9, None, 0.1, 0.2], [1, 1, 0, 0], metrics=["eer", "tar@far5"])
    # the failed positive takes the lowest score, 0.1 - 1 (decision 64): it is rejected
    assert (result.n, result.positives, result.negatives, result.failures) == (3, 2, 2, 1)
    assert result.get("eer") == 0.5 and result.get("tar@far5") == 0.5
    assert result.interval is not None
    nothing = score_trials([None, None], [1, 0], metrics=["eer"])
    assert nothing.n == 0 and nothing.get("eer") is None
    with pytest.raises(ValueError, match="not a verification metric"):
        score_trials([0.1], [1], metrics=["mae"])


# audio


def test_decode_audio_reads_pcm_as_soundfile_does() -> None:
    samples = np.array([0.0, 0.5, -0.5, -1.0, 32767 / 32768], dtype=np.float32)
    wave_ = decode_audio({"bytes": _wav(samples), "path": "a.wav"})
    assert wave_.dtype == torch.float32 and wave_.shape == (5,)
    assert torch.equal(wave_, torch.from_numpy(samples))


def test_decode_audio_averages_the_channels_and_reads_32_bits(tmp_path: Path) -> None:
    stereo = np.array([[0.5, 0.0], [0.25, -0.25]], dtype=np.float32)
    path = tmp_path / "s.wav"
    path.write_bytes(_wav(stereo, width=4))
    assert torch.allclose(decode_audio(path), torch.tensor([0.25, 0.0]), atol=1e-7)


def test_decode_audio_reads_float_wav() -> None:
    samples = np.array([0.1, -0.2, 0.3], dtype="<f4")
    body = samples.tobytes()
    fmt = (3).to_bytes(2, "little") + (1).to_bytes(2, "little") + (16000).to_bytes(4, "little")
    fmt += (64000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
    data = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
    data += b"data" + len(body).to_bytes(4, "little") + body
    raw = b"RIFF" + len(data).to_bytes(4, "little") + data
    assert torch.equal(decode_audio(raw), torch.from_numpy(samples))


@pytest.mark.parametrize(("subtype", "step"), [("PCM_U8", 1 / 128), ("PCM_24", 1 / 2**23)])
def test_decode_audio_reads_8_and_24_bit_pcm(subtype: str, step: float) -> None:
    soundfile = pytest.importorskip("soundfile")
    samples = np.array([0.0, 0.5, -0.5, -1.0], dtype=np.float32)
    raw = io.BytesIO()
    soundfile.write(raw, samples, 16000, subtype=subtype, format="WAV")
    assert torch.allclose(decode_audio(raw.getvalue()), torch.from_numpy(samples), atol=step)


def test_decode_audio_resamples() -> None:
    pytest.importorskip("torchaudio")
    wave_ = decode_audio({"array": np.zeros(8000), "sampling_rate": 8000})
    assert wave_.shape == (16000,)


# protocol and run

KEYS = ["A", "B", "C", "D"]
LEVELS = {"A": 0.9, "B": 0.8, "C": -0.7, "D": -0.6}  # A and B sound alike, so do C and D


@register_node("voicetest.Level@1")
class Level(Node):
    """The embedding of a clip is (mean, 1): two clips with means of the same sign have a
    cosine near 1."""

    inputs: ClassVar[dict[str, Port]] = {"audio": Tensor("B", "T")}
    outputs: ClassVar[dict[str, Port]] = {"embedding": Tensor("B", "D", semantic="features")}
    ragged: ClassVar[frozenset[str]] = frozenset({"audio"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        clips = inputs["audio"]
        means = [float(c.mean()) for c in clips]
        return {"embedding": torch.tensor([[m * 10, 1.0] for m in means])}


MODEL = {
    "schema": "graph/1",
    "task": "toy/voice",
    "inputs": {"audio": "tensor"},
    "nodes": {"emb": {"type": "voicetest.Level@1", "inputs": {"audio": "audio"}}},
    "outputs": {"embedding": "emb:embedding"},
}
TRIALS = "left,right,label,pair_type\nA/first,B/second,1,x\nC/first,D/second,1,x\n"
TRIALS += "A/first,C/second,0,x\nC/first,A/second,0,x\nB/first,D/second,0,x\n"


def protocol_data(sha: str) -> dict[str, Any]:
    return {
        "protocol": "protocol/2",
        "name": "toy/kin",
        "version": "v1",
        "title": "Toy kinship",
        "task": "toy/voice",
        "inputs": {"audio": "clip"},
        "target": "relation",
        "prediction": "embedding",
        "preprocessing": "none",
        "verification": {"key": "key", "clips": {"first": "first", "second": "second"}},
        "metrics": ["eer", "tar@far10"],
        "primary": "eer",
        "groups": {"all": {"title": "All"}},
        "datasets": [
            {
                "name": "kin",
                "dataset": "lab/Kin@v1",
                "split": "test",
                "group": "all",
                "trials": {"file": "trials/kin.csv", "sha256": sha},
            }
        ],
    }


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("datasets")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Kin"
    copy.mkdir(parents=True)

    def clip(level: float) -> dict[str, Any]:
        return {"bytes": _wav(np.full(160, level, dtype=np.float32)), "path": None}

    table = pa.table(
        {
            "key": KEYS,
            "relation": ["x"] * 4,
            "first": [clip(LEVELS[k]) for k in KEYS],
            "second": [clip(LEVELS[k]) for k in KEYS],
        }
    )
    pq.write_table(table, copy / "test.parquet")
    card = DatasetCard.parse(
        {
            "name": "lab/Kin",
            "version": "v1",
            "title": "Kin",
            "tasks": ["toy/voice"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-11",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"first": "audio", "second": "audio"}},
            "layers": {
                "key": {"level": "pair", "type": "id.pair", "scheme": "code"},
                "relation": {"level": "pair", "type": "kinship.relation", "scheme": "x"},
            },
            "splits": {"test": {"size": 4}},
            "variants": {
                "parquet": {
                    "format": "parquet",
                    "columns": {k: k for k in ("key", "relation", "first", "second")},
                    "splits": {"test": ["test.parquet"]},
                    "files": {"test.parquet": sha256_file(copy / "test.parquet")},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Kin")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    folder = tmp_path / "protocols"
    (folder / "trials").mkdir(parents=True)
    (folder / "trials" / "kin.csv").write_bytes(TRIALS.encode())
    sha = hashlib.sha256(TRIALS.encode()).hexdigest()
    (folder / "kin-v1.yaml").write_text(yaml.safe_dump(protocol_data(sha)), encoding="utf-8")
    return {
        "catalogs": [catalog],
        "store": RunStore(tmp_path / "runs"),
        "protocol": folder / "kin-v1.yaml",
        "sha": sha,
    }


def test_end_to_end(env: dict[str, Any]) -> None:
    protocol = Protocol.load(env["protocol"])
    assert protocol.is_verification
    assert protocol.check_datasets(env["catalogs"]) == []
    run = evaluate(
        GraphModel(MODEL), protocol, device="cpu", store=env["store"], catalogs=env["catalogs"]
    )
    scores = run.metrics["datasets"]["kin"]
    assert scores["eer"] == 0.0 and scores["tar@far10"] == 1.0
    assert (scores["positives"], scores["negatives"], scores["failures"]) == (2, 3, 0)
    assert "eer_interval" not in scores  # no error in any resample: the interval is not known
    rows = [
        json.loads(x) for x in (run.path / "predictions" / "kin.jsonl").read_text().splitlines()
    ]
    assert rows[0]["left"] == "A/first" and rows[0]["samples"] == ["test/0", "test/1"]
    assert rows[0]["prediction"] == pytest.approx(1.0, abs=0.01) and rows[2]["label"] == 0
    # with a speaker in the card, a trial has the speakers of its two samples
    speaker = Cluster(unit="speaker", pattern="([0-9]+)$")
    wrong = [{**rows[0], "label": 0}, *rows[1:]]  # one error, for an interval
    entry = protocol.datasets[0]
    assert (
        score_records(protocol, entry, wrong, cluster=None)[0].as_dict()["resample_unit"] == "trial"
    )
    found = score_records(protocol, entry, wrong, cluster=speaker)[0].as_dict()
    people = {i for r in rows for i in r["samples"]}
    assert (found["resample_unit"], found["clusters"]) == ("speaker", len(people))
    again = evaluate(
        GraphModel(MODEL), protocol, device="cpu", store=env["store"], catalogs=env["catalogs"]
    )
    assert again.path == run.path  # the same model, protocol and data: the run is reused


def test_the_trials_of_an_earlier_attempt_are_kept_when_complete(env: dict[str, Any]) -> None:
    from tysirai.eval.evaluator import _DATASET_RECORDS

    protocol = Protocol.load(env["protocol"])
    trials = _DATASET_RECORDS[protocol.family]
    kept = [{"prediction": 0.5}] * 5  # one record per trial: no clip is read, no model is run
    args = (None, protocol, protocol.datasets[0], None, None, None, 1, None)
    assert trials(*args, kept)[0] is kept


def test_a_run_stopped_in_the_middle_of_its_trials_scores_them_all_again(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.eval.evaluator as evaluator

    protocol = Protocol.load(env["protocol"])
    embed = evaluator._embed_clips

    def stop(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt  # stopped while the clips are embedded

    monkeypatch.setattr(evaluator, "_embed_clips", stop)
    with pytest.raises(KeyboardInterrupt):
        evaluate(
            GraphModel(MODEL), protocol, device="cpu", store=env["store"], catalogs=env["catalogs"]
        )
    (work,) = [p for p in env["store"].root.glob(".partial/*") if p.is_dir()]  # not the lock
    assert not list(work.glob("predictions/*"))  # the trials are written once all are scored
    # an earlier attempt that kept fewer records than there are trials is scored again
    (work / "predictions").mkdir(exist_ok=True)
    (work / "predictions" / "kin.jsonl").write_text('{"prediction": 0.5}\n' * 2, encoding="utf-8")
    monkeypatch.setattr(evaluator, "_embed_clips", embed)
    run = evaluate(
        GraphModel(MODEL), protocol, device="cpu", store=env["store"], catalogs=env["catalogs"]
    )
    scores = run.metrics["datasets"]["kin"]
    assert scores["eer"] == 0.0 and (scores["positives"], scores["negatives"]) == (2, 3)


@pytest.mark.parametrize("edited", [False, True])
def test_the_complete_trials_of_other_code_are_scored_again(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, edited: bool
) -> None:
    """#838: stopped after the trials were written; the next attempt has other code, or not."""
    import tysirai.eval.evaluator as evaluator

    protocol = Protocol.load(env["protocol"])
    options = {"device": "cpu", "store": env["store"], "catalogs": env["catalogs"]}

    def stop(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "score_records", stop)
        with pytest.raises(KeyboardInterrupt):
            evaluate(GraphModel(MODEL), protocol, **options)
    (file,) = env["store"].root.glob(".partial/*/predictions/kin.jsonl")
    rows = [{**json.loads(x), "prediction": 0.5} for x in file.read_text().splitlines()]
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if edited:
        code = {"commit": "abc", "dirty": True, "sources": "1" * 64}
        monkeypatch.setattr(evaluator, "code", lambda: code)
    run = evaluate(GraphModel(MODEL), protocol, **options)
    assert run.metrics["datasets"]["kin"]["eer"] == (0.0 if edited else 0.5)


def test_a_changed_trials_file_is_refused(env: dict[str, Any]) -> None:
    (env["protocol"].parent / "trials" / "kin.csv").write_bytes(
        (TRIALS + "A/first,D/second,0,x\n").encode()
    )
    with pytest.raises(EvaluationError, match="SHA-256"):
        evaluate(
            GraphModel(MODEL),
            Protocol.load(env["protocol"]),
            device="cpu",
            store=env["store"],
            catalogs=env["catalogs"],
        )


def test_a_trial_clip_outside_the_dataset_is_refused(env: dict[str, Any]) -> None:
    text = TRIALS + "E/first,A/second,0,x\n"
    (env["protocol"].parent / "trials" / "kin.csv").write_bytes(text.encode())
    data = protocol_data(hashlib.sha256(text.encode()).hexdigest())
    env["protocol"].write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(EvaluationError, match="E/first"):
        evaluate(
            GraphModel(MODEL),
            Protocol.load(env["protocol"]),
            device="cpu",
            store=env["store"],
            catalogs=env["catalogs"],
        )


def test_a_trial_label_other_than_0_or_1_is_refused(env: dict[str, Any]) -> None:
    text = TRIALS + "A/first,D/second,2,x\n"
    (env["protocol"].parent / "trials" / "kin.csv").write_bytes(text.encode())
    data = protocol_data(hashlib.sha256(text.encode()).hexdigest())
    env["protocol"].write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(EvaluationError, match="not 0 or 1"):
        evaluate(
            GraphModel(MODEL),
            Protocol.load(env["protocol"]),
            device="cpu",
            store=env["store"],
            catalogs=env["catalogs"],
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"verification": None}, "need `verification`"),
        ({"metrics": ["eer", "mae"]}, "not mixed"),
        ({"inputs": {"audio": "first"}}, "`clip`"),
        ({"metrics": ["mae"], "primary": "mae"}, "only for the verification metrics"),
    ],
)
def test_an_invalid_verification_protocol(change: dict[str, Any], message: str) -> None:
    data = protocol_data("0" * 64) | change
    if data["verification"] is None:
        del data["verification"]
    with pytest.raises(ProtocolError, match=message):
        Protocol.parse(data)


def test_a_dataset_without_trials_is_refused() -> None:
    data = protocol_data("0" * 64)
    del data["datasets"][0]["trials"]
    with pytest.raises(ProtocolError, match="has `trials`"):
        Protocol.parse(data)


def test_the_identity_of_an_older_protocol_does_not_change() -> None:
    data = protocol_data("0" * 64)
    data["datasets"][0].pop("trials")
    data.pop("verification")
    data["metrics"], data["primary"], data["inputs"] = ["mae"], "mae", {"audio": "first"}
    identity = Protocol.parse(data).identity()
    assert "verification" not in identity and "trials" not in identity["datasets"][0]


# speaker nodes


def _speaker_graph(node: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "task": "audio/speaker/embedding",
        "inputs": {"audio": "audio"},
        "nodes": {"speaker": {"type": node, "args": args, "inputs": {"audio": "audio"}}},
        "outputs": {"embedding": "speaker:embedding"},
    }


TINY_WAVLM = {
    "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
    "intermediate_size": 8, "conv_dim": [8, 8], "conv_stride": [5, 2], "conv_kernel": [10, 3],
    "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 2, "num_buckets": 8,
    "tdnn_dim": [8, 8], "tdnn_kernel": [3, 1], "tdnn_dilation": [1, 1], "xvector_output_dim": 6,
    "num_labels": 3, "classifier_proj_size": 8,
}  # fmt: skip
TINY_REDIMNET = {
    "C": 4, "F": 72, "block_1d_type": "conv+att", "block_2d_type": "convnext_like",
    "emb_bn": False, "embed_dim": 8, "global_context_att": True, "group_divisor": 4,
    "hop_length": 240, "out_channels": None, "pooling_func": "ASTP",
    "stages_setup": [[1, 1, 1, [[3, 3]], 4], [2, 1, 1, [[3, 3]], 4]],
}  # fmt: skip


@pytest.mark.parametrize(
    ("node", "args", "extra"),
    [
        ("voice.ECAPA@1", {"channels": [16, 16, 16, 16, 48], "attention_channels": 8,
                           "lin_neurons": 8}, "speechbrain"),
        ("voice.WavLMXVector@1", {"config": TINY_WAVLM}, "transformers"),
        ("voice.ReDimNet@1", {"config": TINY_REDIMNET}, "torchaudio"),
    ],
)  # fmt: skip
def test_a_speaker_node_embeds_each_clip_on_its_own(
    node: str, args: dict[str, Any], extra: str
) -> None:
    pytest.importorskip(extra)
    pytest.importorskip("torchaudio")
    import tysirai.packs.voice  # noqa: F401  (the speaker nodes)
    from tysirai.core.taxonomy import taxonomy_record

    torch.manual_seed(0)
    model = GraphModel(_speaker_graph(node, args)).eval()
    assert taxonomy_record(model.graph).blueprint == "audio/speaker/embedding@1"
    clips = [torch.randn(8000) * 0.1, torch.randn(12000) * 0.1]
    with torch.inference_mode():
        listed = model(audio=clips)["embedding"]
        alone = model(audio=clips[1][None])["embedding"]
        empty = model(audio=[])["embedding"]
    assert listed.shape[0] == 2 and empty.shape == (0, listed.shape[1])
    assert torch.allclose(listed[1], alone[0], atol=1e-5)  # no padding: the batch does not matter


def test_tar_at_far_threshold_rank():
    # 901 negatives at FAR 1%: the threshold is the 10th highest, so 10 negatives pass
    neg = np.arange(901, dtype=np.float64)
    pos = np.array([891.0, 890.5])
    assert tar_at_far(pos, neg, 0.01) == 0.5


def test_empty_clip_refused():
    with pytest.raises(ValueError, match="no samples"):
        decode_audio({"array": np.zeros(0, dtype=np.float32), "sampling_rate": 16000})


def test_a_trials_file_outside_the_protocol_folder_is_refused(env: dict[str, Any]) -> None:
    data = protocol_data("0" * 64)
    data["datasets"][0]["trials"]["file"] = "../outside.csv"
    env["protocol"].write_text(yaml.safe_dump(data), encoding="utf-8")
    protocol = Protocol.load(env["protocol"])
    with pytest.raises(ProtocolError, match="outside"):
        protocol.trials_path(protocol.datasets[0])


def test_a_clip_is_read_only_from_the_bytes_of_the_split() -> None:
    from tysirai.eval.evaluator import _embedded

    clip = {"bytes": b"RIFF", "path": None}
    assert _embedded(clip, "audio") is clip
    for value in ({"bytes": None, "path": "/data/clip.wav"}, "/data/clip.wav", "label"):
        with pytest.raises(EvaluationError, match="no audio bytes"):
            _embedded(value, "audio")


@pytest.mark.parametrize(
    "change",
    [{"num_classes": 2, "head_activation": "nn.Sigmoid()"}, {"feat_type": "tf_mel"},
     {"return_all_outputs": True}, {"tf_optimized_arch": True}],
)  # fmt: skip
def test_redimnet_refuses_the_variants_it_does_not_port(change: dict[str, Any]) -> None:
    import tysirai.packs.voice.speakers as speakers

    with pytest.raises(ValueError, match="not supported"):
        speakers.ReDimNet({**TINY_REDIMNET, **change})


def test_redimnet_gives_no_embedding_for_a_clip_shorter_than_its_window() -> None:
    pytest.importorskip("torchaudio")
    import tysirai.packs.voice.speakers as speakers

    node = speakers.ReDimNet(TINY_REDIMNET).eval()
    with torch.inference_mode():
        assert torch.isnan(node.embed(torch.randn(256))).all()
        assert torch.isfinite(node.embed(torch.randn(300) * 0.1)).all()
        assert torch.isfinite(node.embed(torch.randn(8000) * 0.1)).all()


# kinship heads (tysirai.packs.voice.kinship) and pair training


def _triplets(n: int = 24, dim: int = 8) -> Any:
    from tysirai.packs.voice.kinship import Triplets

    g = torch.Generator().manual_seed(1)
    parent = torch.randn(n, dim, generator=g)
    gender = torch.arange(n) % 2
    parent[:, 0] += 3 * gender  # gender is readable on the first dimension
    child = parent + 0.3 * torch.randn(n, dim, generator=g)
    return Triplets(
        parent, child, torch.randn(n, dim, generator=g), gender, gender,
        torch.arange(n) % 3, torch.arange(n) % 3,
    )  # fmt: skip


def _heads() -> list[tuple[str, Any, dict[str, Any]]]:
    from tysirai.packs.voice import kinship as K

    short = {"disentangle_epochs": 2, "epochs": 2}
    return [
        ("affine", lambda: K.ParentAffine(8), {"epochs": 2}),
        ("disentangle", lambda: K.KinshipDisentangle(8, 2, 3), {"disentangle_epochs": 2}),
        ("hyperbolic", lambda: K.KinshipHyperbolic(8), {"epochs": 2}),
        ("full", lambda: K.KinshipHyperbolic(8, "disentangle", 2, 3), short),
        ("full-variance", lambda: K.KinshipHyperbolic(8, "disentangle", 2, 3),
         {**short, "anti_collapse": "variance"}),
        ("tripletnet", lambda: K.KinshipTripletNet(8), {"epochs": 2}),
    ]  # fmt: skip


@pytest.mark.parametrize("case", range(6))
def test_a_head_trains_the_same_way_twice(case: int) -> None:
    _, make, settings = _heads()[case]
    t = _triplets()
    first, second = make(), make()
    first.fit(t, seed=3, **settings)
    second.fit(t, seed=3, **settings)
    a, b = first.state_dict(), second.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    first.eval()
    out = first(embedding=t.parent[:5])
    assert out["left"].shape[0] == 5 and out["right"].shape == out["left"].shape
    assert first.score(out["left"], out["right"]).shape == (5,)


def test_the_tripletnet_trains_when_one_triplet_is_left_over() -> None:
    from tysirai.packs.voice.kinship import KinshipTripletNet

    head = KinshipTripletNet(8)
    head.fit(_triplets(33), seed=0, epochs=1)  # batches of 32, then one row: skipped


def test_the_null_space_removes_gender() -> None:
    pytest.importorskip("sklearn")
    from tysirai.packs.voice.kinship import KinshipHyperbolic

    t = _triplets()
    head = KinshipHyperbolic(8, "nullspace")
    info = head.fit(t, epochs=1, iterations=3)
    assert info["nullspace_log"][0] > 0.9  # gender is readable before the projection
    projected = t.parent @ head.projection.T
    gap = projected[t.parent_gender == 1, 0].mean() - projected[t.parent_gender == 0, 0].mean()
    assert abs(float(gap)) < 0.5  # 3 before


def test_entailment_energy() -> None:
    from tysirai.packs.voice.kinship import entailment_energy, poincare_distance

    x = torch.tensor([[0.3, 0.1], [0.2, -0.4]])
    y = torch.tensor([[0.5, 0.2], [-0.1, 0.3]])
    assert bool((entailment_energy(x, y) >= 0).all())
    assert not torch.equal(entailment_energy(x, y), entailment_energy(y, x))
    assert torch.allclose(poincare_distance(x, x), torch.zeros(2), atol=1e-3)


@register_node("voicetest.Speaker@1")
class ToySpeaker(Level):
    """`Level` with the tag of speaker embeddings, the input of the kinship heads."""

    outputs: ClassVar[dict[str, Port]] = {"embedding": Tensor("B", "D", semantic=EMBEDDING)}


HEAD_MODEL = {
    "schema": "graph/1",
    "inputs": {"audio": "tensor"},
    "nodes": {
        "emb": {"type": "voicetest.Speaker@1", "inputs": {"audio": "audio"}},
        "head": {"type": "voice.ParentAffine@1", "args": {"dim": 2},
                 "inputs": {"embedding": "emb:embedding"}},
    },
    "outputs": {"embedding": "emb:embedding", "left": "head:left", "right": "head:right"},
}  # fmt: skip


def test_a_head_scores_the_trials(env: dict[str, Any]) -> None:
    model = GraphModel(HEAD_MODEL)
    run = evaluate(
        model, Protocol.load(env["protocol"]), device="cpu", store=env["store"],
        catalogs=env["catalogs"],
    )  # fmt: skip
    rows = [
        json.loads(x) for x in (run.path / "predictions" / "kin.jsonl").read_text().splitlines()
    ]
    head = model.executor.node("head")
    with torch.no_grad():
        a = head.affine(torch.tensor([[LEVELS["A"] * 10, 1.0]]))
        b = torch.tensor([[LEVELS["B"] * 10, 1.0]])
        expected = float(head.score(a, b)[0])
    assert rows[0]["left"] == "A/first" and rows[0]["prediction"] == pytest.approx(
        expected, abs=1e-4
    )  # PCM16 levels


def test_train_pairs(env: dict[str, Any], tmp_path: Path) -> None:
    from tysirai.train.pairs import train_pairs
    from tysirai.train.trainer import train

    text = "left,right,negative,left_gender,right_gender,left_language,right_language,pair_type\n"
    text += "A/first,B/second,C/second,0,1,0,0,x\nC/first,D/second,A/second,1,0,1,1,x\n"
    (env["protocol"].parent / "train").mkdir()
    (env["protocol"].parent / "train" / "kin.csv").write_bytes(text.encode())
    (tmp_path / "head.json").write_text(json.dumps(HEAD_MODEL), encoding="utf-8")
    recipe = {
        "recipe": "pairs/1", "model": "head.json", "protocol": env["protocol"].as_posix(),
        "split": "test", "seed": 0, "settings": {"epochs": 3},
        "triplets": {"file": "train/kin.csv", "sha256": hashlib.sha256(text.encode()).hexdigest()},
    }  # fmt: skip
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(recipe), encoding="utf-8")
    first = train_pairs(tmp_path / "r.yaml", tmp_path / "one", catalogs=env["catalogs"])
    second = train_pairs(tmp_path / "r.yaml", tmp_path / "two", catalogs=env["catalogs"])
    assert (first / "model.safetensors").read_bytes() == (second / "model.safetensors").read_bytes()
    record = json.loads((first / "training.json").read_text(encoding="utf-8"))  # #767
    sha256 = recipe["triplets"]["sha256"]
    assert record["data"] == [
        {"dataset": record["data"][0]["dataset"], "split": "test", "ids": sha256}
    ]
    assert record["data"][0]["dataset"] == Protocol.load(env["protocol"]).datasets[0].dataset
    trained = GraphModel.from_pretrained(first)
    assert not torch.equal(
        trained.executor.node("head").affine.weight,
        GraphModel(HEAD_MODEL).executor.node("head").affine.weight,
    )
    run = evaluate(
        trained, Protocol.load(env["protocol"]), device="cpu", store=env["store"],
        catalogs=env["catalogs"],
    )  # fmt: skip
    assert run.metrics["datasets"]["kin"]["n"] == 5
    with pytest.raises(ValueError, match="not empty"):
        train(tmp_path / "r.yaml", tmp_path / "one")
    recipe["triplets"]["sha256"] = "0" * 64
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        train_pairs(tmp_path / "bad.yaml", tmp_path / "three", catalogs=env["catalogs"])

    # recipe.json is the recipe as it was run: training from it gives the same model (#947)
    other = train_pairs(tmp_path / "r.yaml", tmp_path / "seven", catalogs=env["catalogs"], seed=7)
    kept = json.loads((tmp_path / "seven" / "recipe.json").read_text(encoding="utf-8"))
    assert kept["seed"] == 7
    record = json.loads((tmp_path / "seven" / "train.json").read_text(encoding="utf-8"))
    assert record["embeddings"] == {"device": "cpu"} and record["seed"] == 7
    kept["model"] = str(tmp_path / "head.json")
    (tmp_path / "seven.yaml").write_text(yaml.safe_dump(kept), encoding="utf-8")
    again = train_pairs(tmp_path / "seven.yaml", tmp_path / "again", catalogs=env["catalogs"])
    weights = [load_file(str(f / "model.safetensors")) for f in (first, other, again)]
    assert all(torch.equal(v, weights[2][k]) for k, v in weights[1].items())
    assert any(not torch.equal(v, weights[1][k]) for k, v in weights[0].items())

    # slots fill a graph file only, and only the slots that it has
    slots = {"speaker": "lab/This-Does-Not-Exist@v9"}
    for model, match in ((f"file://{first}", "slots .* is not one"), ("head.json", "speaker")):
        recipe = yaml.safe_load((tmp_path / "r.yaml").read_text(encoding="utf-8"))
        (tmp_path / "slots.yaml").write_text(yaml.safe_dump({**recipe, "model": model}), "utf-8")
        with pytest.raises(ValueError, match=match):
            train_pairs(tmp_path / "slots.yaml", tmp_path / "four", slots=slots,
                        catalogs=env["catalogs"])  # fmt: skip
        assert not (tmp_path / "four").exists()


def _by_search(pos: np.ndarray, neg: np.ndarray, metric: str) -> float:
    """The definitions read literally: every threshold, one after the other."""
    rates = [(np.mean(pos >= t), np.sum(neg >= t)) for t in [*np.unique(np.r_[pos, neg]), np.inf]]
    if metric in LOW_FAR:
        return max(tar for tar, accepted in rates if accepted <= len(neg) // LOW_FAR[metric])
    p = MIN_DCF[metric]
    return min(p * (1 - tar) + (1 - p) * accepted / len(neg) for tar, accepted in rates) / p


@pytest.mark.parametrize("decimals", [1, 6])  # 1: many ties
@pytest.mark.parametrize("metric", ["tar@far0.1", "min_dcf@0.01", "min_dcf@0.05"])
def test_low_far_and_min_dcf_follow_their_definition(metric: str, decimals: int) -> None:
    rng = np.random.default_rng(0)
    for shift in (0.0, 2.0, 5.0):
        pos = np.round(rng.normal(shift, 1, 60), decimals)
        neg = np.round(rng.normal(0, 1, 2500), decimals)
        found = score_trials([*pos, *neg], [1] * 60 + [0] * 2500, metrics=[metric]).get(metric)
        assert found == pytest.approx(_by_search(pos, neg, metric), abs=1e-12)
        assert found is not None and 0 <= found <= 1


def test_min_dcf_by_hand() -> None:
    # t = 0.8: one of two positives missed, no negative accepted: 0.01 * 0.5 / 0.01
    assert min_dcf(np.array([0.9, 0.3]), np.array([0.5, 0.1]), "min_dcf@0.01") == 0.5
    # every positive below every negative: refusing all trials is the best, and costs 1
    assert min_dcf(np.array([0.1]), np.array([0.5]), "min_dcf@0.01") == 1.0


def test_a_low_far_needs_enough_negatives() -> None:
    result = score_trials(
        [0.9, *np.linspace(0, 0.5, 901)], [1] + [0] * 901, metrics=["tar@far0.01", "tar@far1"],
        primary="tar@far0.01",
    )  # fmt: skip
    assert result.get("tar@far0.01") is None and result.get("tar@far1") == 1.0
    assert result.interval is None
    assert "901 negative trials" in str(result.as_dict()["undefined"])
    # the highest FAR of the list: one accepted negative of 1,000 is still 0.1%
    pos, neg = np.array([0.95, 0.85, 0.1]), np.r_[0.9, 0.8, np.linspace(0, 0.5, 998)]
    assert tar_at_low_far(pos, neg, "tar@far0.1") == pytest.approx(2 / 3)
    # two tied negatives at 0.9 are one too many; the rule of `tar@far1` accepts both
    tied = np.r_[0.9, 0.9, np.zeros(998)]
    assert tar_at_low_far(np.array([0.95, 0.9]), tied, "tar@far0.1") == 0.5
    failed = score_trials([None, 0.95, *neg], [1, 1] + [0] * 1000, metrics=["tar@far0.1"])
    assert failed.get("tar@far0.1") == 0.5  # a failed trial is refused


def test_the_interval_is_that_of_a_new_primary_metric() -> None:
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(3, 1, 300), rng.normal(0, 1, 30_000)
    scores, labels = [*pos, *neg], [1] * 300 + [0] * 30_000
    for metric in ("tar@far0.1", "min_dcf@0.05"):
        result = score_trials(scores, labels, metrics=["eer", metric], primary=metric)
        out = result.as_dict()
        assert "eer_interval" not in out and result.interval is not None
        value = result.get(metric)
        assert value is not None and result.interval[0] <= value <= result.interval[1]
        # the scores drawn as one change nothing but the draws
        p, q = _counts(pos, neg)
        draws = np.random.default_rng(1)
        whole = [
            _low_value(
                metric, draws.multinomial(300, p / 300), draws.multinomial(30_000, q / 30_000)
            )
            for _ in range(1000)
        ]
        assert result.interval == pytest.approx(tuple(np.percentile(whole, [2.5, 97.5])), abs=0.02)
        who = np.stack([np.arange(len(scores))] * 2, axis=1)
        drawn, _ = eer_interval_clusters(
            np.array(scores), np.array(labels), who, n=300, metric=metric
        )
        assert drawn == pytest.approx(result.interval, abs=0.03)


@pytest.mark.parametrize("name", ["tar@far0.10", "tar@far1.0", "tar@far0.5", "min_dcf@0.1"])
def test_another_spelling_or_rate_is_refused(name: str) -> None:
    from tysirai.eval.protocol import CORE_METRIC

    assert CORE_METRIC.fullmatch(name) is None
    with pytest.raises(ValueError, match="not a verification metric"):
        score_trials([0.9, 0.1], [1, 0], metrics=[name])
