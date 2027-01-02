"""Hugging Face README generated from model cards, and regenerated at every publish."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from huggingface_hub import ModelCard as HubCard
from test_huggingface_host import FakeHub

from tysirai.core.model import GraphModel
from tysirai.hosts.exporters.huggingface import (
    GENERATED,
    check_readme,
    export_readme,
    readme_metadata,
)
from tysirai.hosts.huggingface import HuggingFaceHost
from tysirai.models.cards import (
    CardError,
    ExternalModel,
    ModelCard,
    TrainingData,
    check_card,
    make_card,
)

LICENSES = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "mixed"}


@pytest.fixture
def folder(tmp_path: Path, classifier_doc: dict) -> Path:
    path = GraphModel(classifier_doc).save_pretrained(tmp_path / "toy")
    card = make_card(
        path,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        lineage={
            "paper": "[CITATION NEEDED]",
            "original_code": "https://example.org/code",
            "training_data": [{"dataset": "MJSynth"}, {"dataset": "SynthText"}],
        },
    )
    card.save(path)
    return path


@pytest.fixture
def card(folder: Path) -> ModelCard:
    return ModelCard.load(folder)


def test_readme_has_license_tags_task_and_lineage(card: ModelCard) -> None:
    text = export_readme(card)
    meta = HubCard(text).data.to_dict()
    assert meta["license"] == "apache-2.0"
    assert meta["library_name"] == "tysirai"
    assert meta["tags"] == ["tysirai", "hosted", "cls/toy"]
    assert "pipeline_tag" not in meta  # cls/toy has no Hub task
    str_card = card.model_copy(update={"task": "str/recognition"})
    str_text = export_readme(str_card)
    assert HubCard(str_text).data.to_dict()["pipeline_tag"] == "image-to-text"
    older = "\n".join(x for x in str_text.splitlines() if not x.startswith("pipeline_tag:"))
    assert "pipeline_tag" not in older and check_readme(older, str_card) == []
    wrong = str_text.replace("pipeline_tag: image-to-text", "pipeline_tag: fill-mask")
    assert check_readme(wrong, str_card) == [
        "README.md: pipeline_tag is 'fill-mask', the card gives 'image-to-text'"
    ]
    assert meta["datasets"] == ["MJSynth", "SynthText"]
    assert meta["tysirai"]["name"] == "tysirai/toy" and meta["tysirai"]["task"] == "cls/toy"
    assert meta["tysirai"]["licenses"] == LICENSES
    assert GENERATED in text
    assert "- Original code: <https://example.org/code>" in text
    assert "- Training data: MJSynth (train), SynthText (train)" in text
    assert "| In | `x` | `features` |" in text
    assert check_readme(text, card) == []


def test_other_license_and_undisclosed_data(card: ModelCard) -> None:
    other = card.model_copy(
        update={
            "licenses": card.licenses.model_copy(update={"weights": "Research only"}),
            "lineage": card.lineage.model_copy(update={"training_data": "undisclosed"}),
        }
    )
    meta = HubCard(export_readme(other)).data.to_dict()
    assert meta["license"] == "other" and meta["license_name"] == "research-only"
    assert "datasets" not in meta


def test_only_hub_dataset_ids_enter_the_metadata(card: ModelCard) -> None:
    named = card.lineage.model_copy(
        update={
            "training_data": [
                TrainingData(dataset=d)
                for d in ("tysirai/NIH-ChestXray14", "RSNA Pneumonia", "PadChest", "café")
            ]
        }
    )
    text = export_readme(card.model_copy(update={"lineage": named}))
    assert HubCard(text).data.to_dict()["datasets"] == ["tysirai/NIH-ChestXray14", "PadChest"]
    assert "RSNA Pneumonia" in text and "café" in text  # the body lists every dataset
    rsna = [TrainingData(dataset="RSNA Pneumonia")]
    only = card.lineage.model_copy(update={"training_data": rsna})
    assert "datasets" not in readme_metadata(card.model_copy(update={"lineage": only}))


def test_validator_finds_disagreements(card: ModelCard) -> None:
    text = export_readme(card)
    assert check_readme(text.replace("license: apache-2.0", "license: mit"), card) == [
        "README.md: license is 'mit', the card gives 'apache-2.0'"
    ]
    problems = check_readme(text.replace("- Weights: Apache-2.0", "- Weights: MIT"), card)
    assert problems == ["README.md: the body differs from the one generated from the card"]
    assert any("tags" in p for p in check_readme(text.replace("- hosted\n", ""), card))
    assert check_readme("no header", card)


def test_publish_regenerates_the_readme(
    folder: Path, card: ModelCard, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "dl").mkdir()
    monkeypatch.setenv("FAKE_HUB_DIR", str(tmp_path / "dl"))
    hub = FakeHub()
    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=hub)
    (folder / "README.md").write_text("hand-written", encoding="utf-8")  # ignored
    published = host.publish(folder, "tysirai/toy", "v1")
    _oid, tree = hub.repos["tysirai/toy"][-1]
    assert tree["README.md"].decode("utf-8") == export_readme(card)
    assert "README.md" not in published.files
    assert "README.md" not in json.loads(tree["manifest.json"])["files"]
    fetched = host.fetch(host.resolve("tysirai/toy", "v1"))
    assert check_card(fetched).name == "tysirai/toy"
    assert not (fetched / "README.md").exists()


def test_publish_without_card_keeps_the_folder_readme(tmp_path: Path) -> None:
    hub = FakeHub()
    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=hub)
    src = tmp_path / "src"
    src.mkdir()
    (src / "README.md").write_text("mine", encoding="utf-8")
    assert "README.md" in host.publish(src, "tysirai/data", "v1").files


def test_hub_license_ids_are_kept(card: ModelCard) -> None:
    for weights in ("GPL-2.0", "mpl-2.0", "cc-by-nc-4.0"):
        other = card.model_copy(
            update={"licenses": card.licenses.model_copy(update={"weights": weights})}
        )
        assert HubCard(export_readme(other)).data.license == weights.lower()


def test_appended_section_is_a_disagreement(card: ModelCard) -> None:
    text = export_readme(card) + "\n## Licenses\n\n- Weights: MIT\n"
    assert check_readme(text, card) == [
        "README.md: the body differs from the one generated from the card"
    ]
    assert check_readme(export_readme(card).replace("\n", "\r\n"), card) == []


def test_publish_refuses_a_card_of_another_version(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=FakeHub())
    with pytest.raises(ValueError, match="describes tysirai/toy@v1, not tysirai/toy@v2"):
        host.publish(folder, "tysirai/toy", "v2")
    with pytest.raises(ValueError, match="not tysirai/other@v1"):
        host.publish(folder, "tysirai/other", "v1")


def test_publish_uploads_the_card_bytes_it_read(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.huggingface as hfmod
    from tysirai.hosts.integrity import IntegrityError

    hub = FakeHub()
    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=hub)
    real = hfmod.manifest

    def then_change(path: Path) -> dict[str, str]:
        files = real(path)
        (Path(path) / "tysirai_card.yaml").write_text("changed: true\n", encoding="utf-8")
        return files

    monkeypatch.setattr(hfmod, "manifest", then_change)
    with pytest.raises(IntegrityError, match="changed while it was published"):
        host.publish(folder, "tysirai/toy", "v1")
    assert "tysirai/toy" not in hub.repos or not hub.repos["tysirai/toy"]


def test_publish_refuses_a_card_that_does_not_list_the_folder(folder: Path, tmp_path: Path) -> None:
    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=FakeHub())
    (folder / "extra.bin").write_bytes(b"x")
    with pytest.raises(CardError, match=r"\['extra\.bin'\]"):
        host.publish(folder, "tysirai/toy", "v1")


def test_card_text_is_literal(card: ModelCard) -> None:
    lineage = card.lineage.model_copy(
        update={"paper": "<img src=x onerror=alert(1)> [click](https://evil) | x\n# Title"}
    )
    text = export_readme(card.model_copy(update={"lineage": lineage}))
    line = next(t for t in text.splitlines() if t.startswith("- Paper:"))
    assert line == (
        r"- Paper: &lt;img src=x onerror=alert(1)&gt; \[click\](https://evil) \| x \# Title"
    )
    assert "\n# Title" not in text
    assert 'tysirai.load("hf://tysirai/toy@v1")' in text


def test_code_spans_outlast_backticks(card: ModelCard) -> None:
    iface = card.interface.model_copy(update={"inputs": {"x": "a``b`"}})
    text = export_readme(card.model_copy(update={"interface": iface}))
    assert "| In | `x` | ``` a``b` ``` |" in text


def test_publish_checks_the_card_against_the_graph(folder: Path, tmp_path: Path) -> None:
    import yaml

    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=FakeHub())
    data = yaml.safe_load((folder / "tysirai_card.yaml").read_text(encoding="utf-8"))
    data["task"] = "str/recognition"
    (folder / "tysirai_card.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(CardError, match="task: card says 'str/recognition'"):
        host.publish(folder, "tysirai/toy", "v1")


def test_readme_shows_how_to_run_the_model(card: ModelCard) -> None:
    text = export_readme(card)
    start = text.index("```python")
    code = text[start : text.index("```\n", start + 3)].splitlines()[1:]
    assert code == [
        "import tysirai",
        "",
        'model = tysirai.load("hf://tysirai/toy@v1")',
        "outputs = model(x=x)",
        'outputs["cls:logits"]',
        'outputs["cls:probs"]',
    ]
    assert "`x` is an input of type `features`." in text
    assert check_readme(text, card) == []


def _example_card(card: ModelCard, name: str, task: str, **inputs: str) -> ModelCard:
    iface = card.interface.model_copy(update={"inputs": inputs or {"images": "image"}})
    return card.model_copy(update={"name": f"tysirai/{name}", "task": task, "interface": iface})


@pytest.mark.parametrize(
    ("name", "task", "image"),
    [
        ("CRNN-STR", "str/recognition", "str/word.png"),
        ("YuNet-FaceDet", "face/detection", "face/portrait.jpg"),
        ("ResNet18-CIFAR-10", "image-classification", "cifar/cat.jpg"),
        ("ResNet18-CIFAR-100", "image-classification", "cifar/leopard.jpg"),
        ("Virchow", "medical/histopathology/embedding", "histo/colon.png"),
        ("Virchow-NCT-CRC", "medical/classification/multiclass", "histo/colon.png"),
        ("Virchow-PCam", "medical/classification/multiclass", "histo/lymph-node.png"),
        ("FLAIR-IDRiD-DR", "medical/classification/multiclass", "retina/diabetic-retinopathy.jpg"),
        ("FLAIR-RFMiD", "medical/classification/multilabel", "retina/diabetic-retinopathy.jpg"),
        ("BiomedCLIP-NIH-CXR", "medical/classification/multilabel", "cxr/chest-pa.jpg"),
        ("BiomedCLIP-Figshare-fold2", "medical/classification/multiclass", "brain/meningioma.jpg"),
        ("BiomedCLIP-ZeroShot-Brain", "medical/classification/multiclass", "brain/meningioma.jpg"),
        ("Other-Skin", "medical/classification/multiclass", None),
        ("Other-ImageNet", "image-classification", None),
    ],
)
def test_example_loads_the_image_of_the_topic(
    card: ModelCard, name: str, task: str, image: str | None
) -> None:
    import ast

    shown = _example_card(card, name, task)
    text = export_readme(shown)
    code = text[text.index("```python\n") + 10 :].split("```", 1)[0]
    ast.parse(code)
    assert ("urlopen" in code) == (image is not None)
    if image is not None:
        tag = "samples-v2" if image == "cifar/leopard.jpg" else "samples-v1"
        assert f"/tysirai/examples/{tag}/samples/{image}" in code
        assert f"/blob/{tag}/samples/README.md" in text  # CC BY: where the credit is
    assert ("not a diagnosis" in text) == (image is not None and task.startswith("medical/"))
    assert check_readme(text, shown) == []


def test_example_asks_a_question_of_a_vqa_model(card: ModelCard) -> None:
    vqa = _example_card(card, "X-MedVQA", "medical/vqa", images="image", questions="text")
    text = export_readme(vqa)
    assert 'questions = ["Is there a pleural effusion?"]' in text
    assert "outputs = model(images=images, questions=questions)" in text
    pair = _example_card(card, "X-MedVQA", "medical/vqa", images="image", other="image")
    assert "urlopen" not in export_readme(pair)  # inputs that one image does not fill


def test_page_from_before_the_examples_had_inputs_stays_valid(card: ModelCard) -> None:
    from tysirai.hosts.exporters.huggingface import _body

    shown = _example_card(card, "CRNN-STR", "str/recognition")
    header = export_readme(shown).split("\n\n<!--")[0]
    older = f"{header}\n\n{_body(shown, call_only=True)}"
    assert "urlopen" not in older and check_readme(older, shown) == []
    assert check_readme(older.replace("model(images", "model(x"), shown) != []


def test_another_modality_is_one_loader_and_its_samples(
    card: ModelCard, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.hosts.exporters import huggingface as exporter

    voice = _example_card(card, "X-Voice", "voice/toy", clip="audio", prompts="text")
    assert "urlopen" not in export_readme(voice)  # no loader and no sample yet: the call alone
    entry = (r"voice/toy .*", {"clip": "voice/one.wav", "prompts": ['Say "a"']})
    monkeypatch.setattr(exporter, "EXAMPLES", (entry,))
    assert "urlopen" not in export_readme(voice)  # a sample, but nothing that reads it
    loaders = {"audio": (("import reader",), "{name} = reader.read(urlopen(url))")}
    monkeypatch.setattr(exporter, "EXAMPLE_LOADERS", loaders)
    text = export_readme(voice)
    code = text[text.index("```python\n") + 10 :].split("```", 1)[0]
    assert "import reader\n" in code and "PIL" not in code
    assert '/samples/voice/one.wav"\nclip = reader.read(urlopen(url))\n' in code
    assert 'prompts = ["Say \\"a\\""]\n' in code and "model(clip=clip, prompts=prompts)" in code
    assert check_readme(text, voice) == []


def test_example_says_how_a_rebuild_model_gets_its_weights(card: ModelCard) -> None:
    from tysirai.models.cards import Rebuild

    def text(*urls: str) -> str:
        sources = [{"url": u, "sha256": "0" * 64} for u in urls]
        made = Rebuild.model_validate({"method": "remap", "sources": sources, "map": "m.yaml"})
        shown = _example_card(card, "X-CXR", "medical/classification/multilabel")
        return export_readme(shown.model_copy(update={"kind": "rebuild", "rebuild": made}))

    hub = "https://huggingface.co/org/name/resolve/" + "a" * 40 + "/model.bin"
    assert "the first load downloads them from Hugging Face" in text(hub)
    other = text(hub, "https://example.org/w.pt")  # one file that `load` cannot fetch
    assert (
        "`tysirai models rebuild tysirai/X-CXR@v1 --original FILE`, with one `--original` per file."
        in other
    )
    assert "first load downloads" not in other


def test_usage_keeps_odd_names_literal(card: ModelCard) -> None:
    iface = card.interface.model_copy(
        update={
            "inputs": {"class": "image", "a b\n```": "te`xt"},
            "outputs": {'o"ut\n```': "Tensor"},
        }
    )
    text = export_readme(card.model_copy(update={"interface": iface}))
    assert r'outputs = model(**{"class": x0}, **{"a b\n```": x1})' in text
    assert r"""outputs['o"ut\n```']""" in text
    assert "`x0` is the input `class`, of type `image`; `x1` is the input" in text
    assert "`x1` is the input ```` a b ``` ````, of type `` te`xt ``." in text
    assert text.count("```python") == 1 and "\n```\n" in text


def test_notes_are_a_literal_section(card: ModelCard) -> None:
    assert "## Notes" not in export_readme(card)
    noted = card.model_copy(update={"notes": ["Converted from <b>x</b> | see [here](y)", "Two"]})
    text = export_readme(noted)
    section = text[text.index("## Notes") :].split("\n\n")[1]
    assert section.splitlines() == [
        r"- Converted from &lt;b&gt;x&lt;/b&gt; \| see \[here\](y)",
        "- Two",
    ]
    assert check_readme(text, noted) == []
    assert check_readme(export_readme(card), noted) == [
        "README.md: the body differs from the one generated from the card"
    ]


@pytest.mark.parametrize(
    ("value", "line"),
    [
        (
            "https://www.dropbox.com/sh/abc/AAA_b?dl=0",
            "- Original weights: <https://www.dropbox.com/sh/abc/AAA_b?dl=0>",
        ),
        ("http://example.org/a_b", "- Original weights: <http://example.org/a_b>"),
        (
            "https://example.org/a_b and more",
            r"- Original weights: https://example.org/a\_b and more",
        ),
        ("https://example.org/<b>", r"- Original weights: https://example.org/&lt;b&gt;"),
        ('https://example.org/"x"', r'- Original weights: https://example.org/"x"'),
        ("ftp://example.org/a_b", r"- Original weights: ftp://example.org/a\_b"),
        ("see https://example.org/a_b", r"- Original weights: see https://example.org/a\_b"),
    ],
)
def test_single_urls_are_autolinks(card: ModelCard, value: str, line: str) -> None:
    lineage = card.lineage.model_copy(update={"original_weights": value})
    changed = card.model_copy(update={"lineage": lineage})
    text = export_readme(changed)
    assert line in text.splitlines()
    assert check_readme(text, changed) == []


@pytest.mark.parametrize(
    ("inputs", "call"),
    [
        ({"x0": "features", "class": "features"}, 'model(**{"x0": x0}, **{"class": x1})'),
        ({"model": "features"}, 'model(**{"model": x0})'),
        ({"\u212a": "features", "K": "features"}, 'model(**{"\\u212a": x0}, K=K)'),
        ({"\uff49\uff46": "features"}, 'model(**{"\\uff49\\uff46": x0})'),
    ],
)
def test_usage_names_never_collide(card: ModelCard, inputs: dict, call: str) -> None:
    from tysirai.hosts.exporters.huggingface import _usage

    iface = card.interface.model_copy(update={"inputs": inputs})
    first = _usage(card.model_copy(update={"interface": iface}))[0]
    assert first == f"outputs = {call}"


def test_usage_keys_are_exact_python_literals(card: ModelCard) -> None:
    import ast

    from tysirai.hosts.exporters.huggingface import _usage

    names = {"\U0001f600": "features", "__debug__": "features", "x": "features"}
    iface = card.interface.model_copy(update={"inputs": names, "outputs": {"\U0001f600": "y"}})
    lines = _usage(card.model_copy(update={"interface": iface}))
    call = ast.parse(lines[0]).body[0].value  # type: ignore[attr-defined]
    keys = [k.value for kw in call.keywords if kw.arg is None for k in kw.value.keys]
    named = [kw.arg for kw in call.keywords if kw.arg is not None]
    assert keys == ["\U0001f600", "__debug__"] and named == ["x"]
    assert ast.parse(lines[1]).body[0].value.slice.value == "\U0001f600"  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["a", "it's", 'say "hi"', "both ' and \"", "\\", "\U0001f600\n"])
def test_literal_is_exact(name: str) -> None:
    import ast

    from tysirai.hosts.exporters.huggingface import _literal

    text = _literal(name)
    assert ast.literal_eval(text) == name and text.isascii()


def test_board_results_become_the_model_index(card: ModelCard) -> None:
    from huggingface_hub.repocard_data import model_index_to_eval_results

    from tysirai.eval.protocol import load_protocol
    from tysirai.hosts.exporters.huggingface import board_results

    protocol = load_protocol("str/benchmark@v1")
    scores = {"word_accuracy": 0.12345, "one_minus_ned": 0.5}
    row = {
        "run": "r1",
        "task": "str/recognition",
        "datasets": {d.name: dict(scores) for d in protocol.datasets},
        "average": {"word_accuracy": 0.9, "one_minus_ned": 0.95},
    }
    results = board_results(
        row, protocol, board="str", repo="tysirai/STR-Leaderboard-results", snapshot="2026.2"
    )
    assert len(results) == 2 * len(protocol.datasets) + 2
    text = export_readme(card, results)
    data = HubCard(text).data
    assert data.model_name == card.name and len(data.eval_results) == len(results)
    first, average = data.eval_results[0], data.eval_results[-2]
    assert (first.dataset_type, first.dataset_name, first.dataset_split) == (
        "tysirai/IIIT5K-STR",
        "IIIT5K",
        "test",
    )
    assert first.dataset_revision == "v1" and first.metric_value == 12.35
    assert first.task_type == "image-to-text" and "run r1" in first.source_name
    assert average.dataset_type == "tysirai/STR-Leaderboard-results"
    assert average.dataset_revision == "2026.2" and average.metric_value == 90.0
    assert average.source_url.endswith("/datasets/tysirai/STR-Leaderboard-results/tree/2026.2")
    _, again = model_index_to_eval_results(HubCard(text).data.to_dict()["model-index"])
    assert len(again) == len(results)
    assert check_readme(text, card) == []  # the results do not change what the card gives
    assert export_readme(card, []) == export_readme(card)


def test_board_results_of_several_protocols(card: ModelCard) -> None:
    from tysirai.eval.protocol import load_protocol
    from tysirai.hosts.exporters.huggingface import board_results

    protocols = [load_protocol("age/fg-net@v1"), load_protocol("age/cacd@v1")]
    names = [d.name for p in protocols for d in p.datasets]
    row = {
        "run": {"age/fg-net@v1": "r1", "age/cacd@v1": "r2"},
        "task": "vision/age-estimation",
        "datasets": {n: {"mae": 3.456, "cs@5": 0.7} for n in names},
        "average": {"mae": 3.5, "cs@5": 0.75},
    }
    results = board_results(
        row, protocols, board="age", repo="tysirai/Age-results", snapshot="2026.1"
    )
    assert len(results) == sum(len(p.datasets) * len(p.metrics) for p in protocols) + 2
    mae = [r for r in results if r.metric_type == "mae"]
    assert {r.metric_value for r in mae} == {3.46, 3.5}  # an error stays in its unit
    assert {r.metric_value for r in results if r.metric_type == "cs@5"} == {70.0, 75.0}
    assert "run r2" in next(r for r in mae if r.dataset_name == "CACD").source_name
    assert mae[-1].dataset_name == "age board average" and "r1, r2" in mae[-1].source_name
    assert check_readme(export_readme(card, results), card) == []
    # a display-only protocol: not in the citation of the average, and a missing score is left out
    row["datasets"]["CACD"]["mae"] = None
    shown = board_results(
        row, protocols, board="age", repo="tysirai/Age-results", snapshot="2026.1",
        averaged=["age/fg-net@v1"],
    )  # fmt: skip
    assert len(shown) == len(results) - 1
    assert shown[-1].source_name.endswith("run r1")


def test_a_vlm_readme_lists_its_external_weights(card: ModelCard) -> None:
    source = {"repository": "org/vlm", "revision": "a" * 40, "license": "Apache-2.0"}
    vlm = card.model_copy(update={"model_type": "vlm", "external": [ExternalModel(**source)]})
    text = export_readme(vlm)
    assert "vlm" in HubCard(text).data.to_dict()["tags"]
    assert "| <https://huggingface.co/org/vlm> | `" + "a" * 40 + "` | Apache-2.0 |" in text
    assert check_readme(text, vlm) == []
    assert "## External weights" not in export_readme(card)  # a specialized model: unchanged
    assert "vlm" not in HubCard(export_readme(card)).data.to_dict()["tags"]


def test_license_name_uses_the_characters_the_hub_allows(card: ModelCard) -> None:
    licenses = card.licenses.model_copy(update={"weights": "other (Qwen license)"})
    text = export_readme(card.model_copy(update={"licenses": licenses}))
    meta = HubCard(text).data.to_dict()
    assert meta["license"] == "other" and meta["license_name"] == "other-qwen-license"


def test_dataset_readme_is_the_card_without_data() -> None:
    from huggingface_hub import DatasetCard

    from tysirai.catalog.cards import load_catalog
    from tysirai.hosts.exporters.huggingface import export_dataset_readme

    catalog = Path(__file__).parents[2] / "catalog" / "datasets"
    cards = load_catalog(catalog)
    for dataset in cards.values():  # every card of the catalog gives a readable header
        assert DatasetCard(export_dataset_readme(dataset)).data.to_dict()["tysirai"]["name"]
    card = cards["tysirai/IIIT5K-STR"]
    text = export_dataset_readme(card)
    meta = DatasetCard(text).data.to_dict()
    assert meta["license"] == "unknown" and meta["task_categories"] == ["image-to-text"]
    assert meta["tysirai"] == {"name": "tysirai/IIIT5K-STR", "version": "v1"}
    assert "holds the card only, not the data" in text
    assert "| `test` | 3000 | yes |" in text and "## Protocols" not in text
    used = {"name": "a/p@v1", "task": "x/y", "label": "age", "splits": ["a", "b"]}
    assert "| `a/p@v1` | `x/y` | `age` | `a`, `b` |" in export_dataset_readme(card, [used])
    other = card.model_copy(
        update={"license": card.license.model_copy(update={"name": "VGG Terms of Access"})}
    )
    meta = DatasetCard(export_dataset_readme(other)).data.to_dict()
    assert meta["license"] == "other" and meta["license_name"] == "vgg-terms-of-access"
    age = DatasetCard(export_dataset_readme(cards["tysirai/AgeDB"])).data.to_dict()
    assert "task_categories" not in age and "facial-age-estimation" in age["tags"]  # no Hub task
    wider = DatasetCard(export_dataset_readme(cards["tysirai/WIDER-FACE"])).data
    assert wider.to_dict()["task_categories"] == ["object-detection"]


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("TYSIRAI_HF_TEST") != "1", reason="set TYSIRAI_HF_TEST=1")
def test_dataset_readmes_pass_the_hub_check() -> None:
    from huggingface_hub import DatasetCard

    from tysirai.catalog.cards import load_catalog
    from tysirai.hosts.exporters.huggingface import export_dataset_readme

    for card in load_catalog(Path(__file__).parents[2] / "catalog" / "datasets").values():
        DatasetCard(export_dataset_readme(card)).validate(repo_type="dataset")  # a Hub request


def test_publish_refuses_a_record_changed_between_reads(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.huggingface as hfmod
    from tysirai.hosts.integrity import IntegrityError

    assert ModelCard.load(folder).taxonomy is not None
    real = hfmod.check_card

    def corrected(path: Path) -> ModelCard:  # the record on disk differs from the bytes read
        checked = real(path)
        assert checked.taxonomy is not None
        record = checked.taxonomy.model_copy(update={"task": "cls/corrected"})
        return checked.model_copy(update={"taxonomy": record})

    monkeypatch.setattr(hfmod, "check_card", corrected)
    with pytest.raises(IntegrityError, match="changed while it was published"):
        HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=FakeHub()).publish(
            folder, "tysirai/toy", "v1"
        )


def _training_record(card: ModelCard) -> dict[str, Any]:
    from tysirai.hosts.exporters.huggingface import TRAINING_SCHEMA

    recipe_file = "src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml"
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2] / recipe_file).read_text())
    return {
        "schema": TRAINING_SCHEMA,
        "model": card.name,
        "version": card.version,
        "recipe_file": recipe_file,
        "code_commit": "4608ae041c5e27805eecda2375f3b9eb8e746e01",
        "recipe": recipe,
        "environment": {"GPU": "NVIDIA L4", "CUDA": "13.2"},
        "loss": {"final": 0.0693, "mean_last_1000": 0.125},
    }


def test_the_training_section_names_the_adam_settings_that_were_changed(card: ModelCard) -> None:
    record = _training_record(card)
    record["recipe"]["optimizer"] = {"name": "adamw", "lr": 0.001}
    assert "`adamw`: lr 0.001, weight decay 0.0 |" in export_readme(card, None, record)
    record["recipe"]["optimizer"]["betas"] = [0.9, 0.99]
    assert "weight decay 0.0, betas (0.9, 0.99) |" in export_readme(card, None, record)


def test_a_training_record_adds_a_training_section(card: ModelCard) -> None:
    record = _training_record(card)
    text = export_readme(card, None, record)
    body = HubCard(text).text
    assert body.index("## Training") > body.index("## Interface")
    assert "`adadelta`: lr 1.0, rho 0.95, eps 1e-08, weight decay 0.0" in body
    assert "momentum" not in body.split("## Training")[1].split("```json")[0]  # not used
    assert "300,000, batch 192" in body and "0.0693" in body and "`4608ae0`" in body
    assert "blob/4608ae041c5e27805eecda2375f3b9eb8e746e01/src/tysirai/packs/str/recipes/" in body
    early = {"step": 1200, "of": 300000, "reason": "patience"}
    ended = export_readme(card, None, {**record, "stopped_early": early})
    assert "1,200 of 300,000 (stopped early: patience), batch 192" in ended
    record = _training_record(card)
    assert check_readme(text, card, record) == []
    assert check_readme(text.replace("\n", "\r\n"), card, record) == []  # CRLF as well
    assert check_readme(text, card)  # a Training section without its record
    assert check_readme(text + "\n## Other\n\nLicense: MIT\n", card, record)  # extra text


@pytest.mark.parametrize(
    "source",
    [
        "file://model",
        "/home/x/model.yaml",
        "C:/runs/model",
        "..\\model",
        "~/m",
        "private/customer/graph.yaml",
        "graph.json",
        "org/graph.yaml",
        "src/tysirai/../../private/graph.json",
        "src/other/graph.json",
    ],
)
def test_a_recipe_with_a_local_source_is_refused(card: ModelCard, source: str) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    record = _training_record(card)
    record["recipe"] = {**record["recipe"], "model": source}
    with pytest.raises(ValueError, match="local sources"):
        training_section(record, card)


def test_an_epoch_recipe_and_its_sample_lists(card: ModelCard) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    record = _training_record(card)
    data = {
        **record["recipe"]["data"],
        "id": "path",
        "val": [{"dataset": "org/Clips@v1", "split": "train", "ids": "splits/val.txt"}],
    }
    loss = {**record["recipe"]["loss"], "type": "cross_entropy"}  # validation scores classes
    recipe = {**record["recipe"], "steps": None, "epochs": 5, "data": data, "loss": loss}
    text = training_section({**record, "recipe": recipe}, card)
    assert "5 epochs, batch 192" in text
    group = {"nodes": ["head"], "lr_scale": 0.1, "layer_decay": 0.75}
    optimizer = {**recipe["optimizer"], "groups": [group], "no_decay": ["bias", "norm", "model"]}
    grouped = training_section({**record, "recipe": {**recipe, "optimizer": optimizer}}, card)
    assert (
        "no weight decay on bias and norm and the weights that the model names; "
        "`head`: lr x 0.1, layer decay 0.75 |"
    ) in grouped
    for bad in ({"ids": "/home/x/val.txt"}, {"ids": "../val.txt"}, {"dataset": "C:/data"}):
        val = [{"dataset": "org/Clips@v1", "split": "train", "ids": "splits/val.txt", **bad}]
        changed = {**recipe, "data": {**data, "val": val}}
        with pytest.raises(ValueError, match="local sources"):
            training_section({**record, "recipe": changed}, card)


@pytest.mark.parametrize(
    "change",
    [
        {"version": "v9"},
        {"code_commit": "4608ae0"},
        {"loss": {"final": 0.1}},
        {"schema": "training-record/0"},
        {"stopped_early": {"step": "<b>", "of": 9, "reason": "patience"}},
        {"stopped_early": {"step": 3, "of": 9, "reason": "a signal"}},
        {"recipe_file": "../outside.yaml"},
        {"loss": {"final": "low", "mean_last_1000": 0.1}},
        {"loss": [0.1]},
        {"environment": ["NVIDIA L4"]},
        {"environment": {"GPU": {"name": "NVIDIA L4"}}},
    ],
)
def test_a_bad_training_record_is_refused(card: ModelCard, change: dict[str, Any]) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    with pytest.raises(ValueError):
        training_section({**_training_record(card), **change}, card)


@pytest.mark.parametrize(
    "source",
    [
        "org/m.yaml@v1",
        "hf://org/m.yaml@v1",
        "tysirai/CRNN-STR@v1",
        "src/tysirai/packs/str/graphs/pbbn-p4b2-ctc.json",  # a graph file of the repository
    ],
)
def test_a_recipe_with_a_host_source_is_accepted(card: ModelCard, source: str) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    record = _training_record(card)
    record["recipe"] = {**record["recipe"], "model": source}
    assert "## Training" in training_section(record, card)


def _probe_training(card: ModelCard, **changes: Any) -> dict[str, Any]:
    recipe = {
        "recipe": "probe/1",
        "model": "tysirai/FLAIR@v1",
        "features": "enc:features",
        "data": {"train": [{"dataset": "tysirai/RFMiD-Cls@v1", "split": "train"}], "val": []},
        "classes": 2,
        "C": [0.1, 1.0],
        "seed": 3,
    }
    fit = {"C": 0.1, "metric": "balanced_accuracy", "score": 0.91234, "rows": 100}
    record = _training_record(card)
    del record["loss"], record["code_commit"]
    record |= {"recipe": recipe, "recipe_commit": "a" * 40, "fit": {**fit, "train_rows": 1920}}
    return {**record, **changes}


def test_the_training_section_of_a_probe(card: ModelCard) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    text = training_section(_probe_training(card), card)
    assert (
        "A linear probe fitted" in text
        and "| Seed | 3 |" in text
        and "C = 0.1, of 0.1, 1" in text
        and "1,920 rows" in text
    )
    assert "10% of the training rows; 100 rows, `balanced_accuracy` 0.9123" in text
    folds = _probe_training(card)
    folds["recipe"] |= {"folds": 5, "holdout_group": "card"}
    assert "5 folds of the training rows, whole groups; 100" in training_section(folds, card)
    assert "did not record a commit" in text and f"blob/{'a' * 40}/" in text
    assert "local copy" not in text and "in place of" not in text
    changed = _probe_training(
        card, code_commit="b" * 40, local_encoder=True, other_training_data=True
    )
    text = training_section(changed, card)
    assert "code at commit `bbbbbbb`" in text and "local copy" in text and "in place of" in text
    readme = export_readme(card, None, changed)
    assert check_readme(readme, card, changed) == []


@pytest.mark.parametrize(
    "change",
    [
        {"recipe_commit": "a" * 7},
        {"code_commit": "main"},
        {"fit": {"C": 0.1}},
        {"recipe_file": "../r.yaml"},
    ],
)
def test_a_bad_probe_record_is_refused(card: ModelCard, change: dict[str, Any]) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    with pytest.raises(ValueError):
        training_section(_probe_training(card, **change), card)


def test_a_probe_record_names_no_local_encoder(card: ModelCard) -> None:
    from tysirai.hosts.exporters.huggingface import training_section

    record = _probe_training(card)
    record["recipe"]["model"] = "file:///data/staged/FLAIR"
    with pytest.raises(ValueError, match="local sources"):
        training_section(record, card)


def test_the_output_of_a_run_stays_only_with_its_example(card: ModelCard) -> None:
    from tysirai.hosts.exporters.huggingface import keep_output, with_output

    page = export_readme(card)
    shown = with_output(page, "\n### Output\n\n```text\nlabel  [0]\n```\n")
    assert shown.count("### Output") == 1 and check_readme(shown, card) == []
    assert keep_output(page, shown) == shown  # generated again, for example with new results
    assert keep_output(page, page) == keep_output(page, None) == page
    newer = export_readme(card.model_copy(update={"version": "v9"}))
    assert keep_output(newer, shown) == newer  # the output of another version
