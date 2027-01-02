"""CLIP and SigLIP models of transformers by folder, against the library (#1169)."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")
import transformers as tf
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

import tysirai
from tysirai.core.executor import ExecutionError
from tysirai.core.model import GraphModel
from tysirai.hosts.outside import PICKLE

WORDS = ["<pad>", "<unk>", "<s>", "</s>", "a", "photo", "of", "cat", "dog", "the", "red"]
TEXTS = ["cat", "a photo of the red dog", "A Cat"]
SMALL = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1}
SMALL |= {"num_attention_heads": 2}
LIMIT = 12


def _tokenizer(folder: Path, kind: str) -> Any:
    made = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    made.normalizer = normalizers.Lowercase()
    made.pre_tokenizer = pre_tokenizers.Whitespace()
    single = "<s> $A </s>" if kind == "clip" else "$A </s>"
    special = [(w, WORDS.index(w)) for w in ("<s>", "</s>")]
    made.post_processor = processors.TemplateProcessing(single=single, special_tokens=special)
    names = ["input_ids", "attention_mask"][: 2 if kind == "clip" else 1]
    fast = tf.PreTrainedTokenizerFast(
        tokenizer_object=made, pad_token="<pad>", unk_token="<unk>", eos_token="</s>",
        model_input_names=names,
    )  # fmt: skip
    fast.save_pretrained(folder)
    return fast


def _make(folder: Path, kind: str) -> Path:
    torch.manual_seed(0)
    text = {**SMALL, "vocab_size": len(WORDS), "max_position_embeddings": LIMIT}
    text |= {"pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 3}
    vision = {**SMALL, "image_size": 32, "patch_size": 8}
    if kind == "clip":
        config = tf.CLIPConfig(text_config=text, vision_config=vision, projection_dim=8)
        tf.CLIPModel(config).save_pretrained(folder)
        sizes = {"size": {"shortest_edge": 32}, "crop_size": {"height": 32, "width": 32}}
        tf.CLIPImageProcessor(**sizes).save_pretrained(folder)
    else:
        tf.SiglipModel(tf.SiglipConfig(text_config=text, vision_config=vision)).save_pretrained(
            folder
        )
        tf.SiglipImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    _tokenizer(folder, kind)
    return folder


def _images() -> list[torch.Tensor]:
    torch.manual_seed(3)
    return [torch.randint(0, 256, (3, h, w), dtype=torch.uint8) for h, w in ((50, 80), (64, 64))]


def _library(folder: Path, kind: str, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    net = tf.AutoModel.from_pretrained(folder).eval()
    pixels = tf.AutoImageProcessor.from_pretrained(folder)(_images(), return_tensors="pt")
    padding: dict[str, Any] = {"padding": True}
    if kind == "siglip":
        padding = {"padding": "max_length", "max_length": LIMIT}
    given = tf.AutoTokenizer.from_pretrained(folder)(texts, return_tensors="pt", **padding)
    with torch.inference_mode():
        out = net(**pixels, **given)
    return out.image_embeds, out.text_embeds


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_the_embeddings_are_those_of_the_library(tmp_path: Path, kind: str) -> None:
    folder = _make(tmp_path / kind, kind)
    model = tysirai.load(f"file://{folder}", task="features")
    images, texts = _library(folder, kind, TEXTS)
    out = model(images=_images(), texts=TEXTS)
    assert torch.allclose(out["images"], images, atol=1e-6)
    assert torch.allclose(out["texts"], texts, atol=1e-6)
    assert torch.allclose(out["texts"].norm(dim=-1), torch.ones(3))
    for i, text in enumerate(TEXTS):  # alone as in a batch with a longer one
        alone = model(texts=[text])
        assert set(alone) == {"texts"}
        assert torch.allclose(alone["texts"], out["texts"][i : i + 1], atol=1e-6)
    only = model(images=_images())
    assert set(only) == {"images"} and torch.equal(only["images"], out["images"])
    with pytest.raises(ExecutionError, match="missing"):
        model()


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_a_saved_model_has_its_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    folder = _make(tmp_path / kind, kind)
    model = tysirai.load(f"file://{folder}")  # without a task: features
    want = model(images=_images(), texts=TEXTS)
    model.save_pretrained(tmp_path / "saved")
    assert len(list((tmp_path / "saved").glob("tokenizer-*/tokenizer.json"))) == 1
    for path in folder.iterdir():
        path.unlink()
    monkeypatch.setattr(socket, "socket", None)
    again = GraphModel.from_pretrained(tmp_path / "saved")
    for name, value in again(images=_images(), texts=TEXTS).items():
        assert torch.equal(value, want[name])
    again.save_pretrained(tmp_path / "twice")
    assert torch.equal(
        GraphModel.from_pretrained(tmp_path / "twice")(texts=TEXTS)["texts"], want["texts"]
    )


def test_a_pickle_file_loads_too(tmp_path: Path) -> None:
    folder = _make(tmp_path / "clip", "clip")
    want = tysirai.load(f"file://{folder}")(texts=TEXTS)["texts"]
    torch.save(tf.AutoModel.from_pretrained(folder).state_dict(), folder / PICKLE)
    (folder / "model.safetensors").unlink()
    assert torch.equal(tysirai.load(f"file://{folder}")(texts=TEXTS)["texts"], want)


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_texts_that_the_model_cannot_read(tmp_path: Path, kind: str) -> None:
    model = tysirai.load(f"file://{_make(tmp_path / kind, kind)}")
    with pytest.raises(ExecutionError, match=f"the model reads {LIMIT}: 'cat cat"):
        model(texts=["dog", "cat " * LIMIT])
    for texts in ("cat", []):
        with pytest.raises(ExecutionError, match="texts must be a list"):
            model(texts=texts)


def test_other_graphs_still_need_every_input(classifier_doc: dict[str, Any]) -> None:
    with pytest.raises(ExecutionError, match=r"missing \['x'\]"):
        GraphModel(classifier_doc)()


def test_lower_case_of_the_settings_holds(tmp_path: Path) -> None:
    """SigLIP 2: `do_lower_case` is set, and the class of its tokenizer does not apply it."""
    folder = _make(tmp_path / "siglip", "siglip")
    path = folder / "tokenizer.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "normalizer": None}))
    upper = tysirai.load(f"file://{folder}")(texts=["A Cat", "a cat"])["texts"]
    assert not torch.allclose(upper[0], upper[1])
    path = folder / "tokenizer_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "do_lower_case": True}))
    lower = tysirai.load(f"file://{folder}")(texts=["A Cat", "a cat"])["texts"]
    assert torch.equal(lower[0], lower[1]) and torch.allclose(lower[1], upper[1])


def test_a_stack_copies_the_tokenizer(tmp_path: Path) -> None:
    model = tysirai.load(f"file://{_make(tmp_path / 'clip', 'clip')}")
    model.save_pretrained(tmp_path / "saved")
    stack = tysirai.build(
        {
            "schema": "graph/1", "inputs": {"images": "image", "texts": "text"},
            "nodes": {
                "both": {
                    "type": "graph", "source": f"file://{tmp_path / 'saved'}",
                    "inputs": {"images": "images", "texts": "texts"},
                }
            },
            "outputs": {"a": "both:images", "b": "both:texts"},
        }
    )  # fmt: skip
    want = model(images=_images(), texts=TEXTS)
    stack.save_pretrained(tmp_path / "stack")
    for made in (stack, GraphModel.from_pretrained(tmp_path / "stack")):
        out = made(images=_images(), texts=TEXTS)
        assert torch.equal(out["a"], want["images"]) and torch.equal(out["b"], want["texts"])
        assert set(made(texts=TEXTS)) == {"b"}
