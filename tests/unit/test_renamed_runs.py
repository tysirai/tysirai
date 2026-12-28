"""Saved runs of a dataset renamed since (#891): accepted when only the name changed."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import yaml
from test_evaluator import env, run  # noqa: F401  (fixtures shared with the evaluator tests)
from test_leaderboard import CARD, FILES, as_published, build, spec

from tysirai.catalog.cards import Cluster, DatasetCard
from tysirai.catalog.names import NAMES_FILE, Names
from tysirai.catalog.source import CatalogUnavailableError
from tysirai.catalog.tiers import find_card
from tysirai.eval.protocol import Protocol
from tysirai.models.cards import ModelCard
from tysirai.runs import renamed
from tysirai.runs.compare import _check
from tysirai.runs.leaderboard import BoardError, PublishedModel
from tysirai.runs.leaderboard.build import _data_differences
from tysirai.runs.renamed import current_data, protocol_hashes
from tysirai.runs.store import canonical_hash

MODELS = {
    "lab/toy@v1": PublishedModel(ModelCard.parse(CARD), dict(FILES)),
    "lab/worse@v1": PublishedModel(ModelCard.parse({**CARD, "name": "lab/worse"}), dict(FILES)),
}


def rename(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, **changes: Any) -> None:  # noqa: F811
    """`lab/Toy-STR` becomes `lab/Toy` in the core catalog and in the protocol; `changes` are
    other fields of the new card."""
    old = DatasetCard.load(env["catalogs"][0] / "Toy-STR")
    core = env["tmp"] / "core"
    old.model_copy(update={"name": "lab/Toy", **changes}).save(core / "datasets" / "Toy")
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    names = {"renamed": {"lab/Toy-STR": "lab/Toy"}}
    (core / NAMES_FILE).write_text(yaml.safe_dump(names), encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    env["catalogs"] = [core / "datasets"]
    doc = env["protocol"].model_dump(mode="json", exclude_none=True)
    for entry in doc["datasets"]:
        entry["dataset"] = "lab/Toy@v1"
    env["protocol"] = Protocol.parse(doc)


def second_model(env: dict[str, Any]) -> Any:  # noqa: F811
    env["model"].loaded_from = "lab/worse@v1"
    env["model"].provenance = {**env["model"].provenance, "name": "lab/worse@v1"}
    with torch.no_grad():
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    return run(env)


def test_a_board_takes_runs_from_before_and_after_the_rename(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_published(env)
    before = run(env)
    (alone,) = build(env, env["tmp"] / "before").rows
    rename(env, monkeypatch)
    (again,) = build(env, env["tmp"] / "after").rows  # the saved run, the renamed protocol
    assert again["run"] == before.id
    assert again == alone
    after = second_model(env)  # the copy scanned under the old name is read
    assert {d["dataset"] for d in after.record["identity"]["data"]} == {"lab/Toy@v1"}
    board = spec(models=list(MODELS))
    rows = build(env, env["tmp"] / "both", board, models=MODELS.__getitem__).rows
    assert {r["run"] for r in rows} == {before.id, after.id}


def test_another_change_of_the_card_is_still_refused(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_published(env)
    run(env)
    rename(env, monkeypatch, title="Another title")
    second_model(env)
    with pytest.raises(BoardError, match="read other data"):
        build(env, env["tmp"] / "both", spec(models=list(MODELS)), models=MODELS.__getitem__)


def change_card(env: dict[str, Any], **changes: Any) -> None:  # noqa: F811
    folder = env["catalogs"][0]
    DatasetCard.load(folder / "Toy-STR").model_copy(update=changes).save(folder / "Toy-STR")


def drop_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cards are dumped as before they had the field `samples.cluster`."""
    dump = DatasetCard.model_dump

    def old(self: DatasetCard, **kwargs: Any) -> dict[str, Any]:
        doc = dump(self, **kwargs)
        del doc["samples"]["cluster"]
        return doc

    monkeypatch.setattr(DatasetCard, "model_dump", old)


@pytest.mark.parametrize("field", [True, False])
def test_a_board_takes_runs_from_before_the_card_had_a_cluster(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    field: bool,
) -> None:
    monkeypatch.setattr(renamed, "find_card", lambda ref: find_card(ref, env["catalogs"]))
    as_published(env)
    with monkeypatch.context() as patch:
        if not field:
            drop_field(patch)
        before = run(env)
    card = find_card("lab/Toy-STR@v1", env["catalogs"]).card
    cluster = Cluster(unit="page", pattern="([0-9]+)$")
    change_card(env, samples=card.samples.model_copy(update={"cluster": cluster}))
    after = second_model(env)
    old, new = (env["store"].get(r.id).record["identity"]["data"] for r in (before, after))
    assert old != new and current_data(old) == new
    board = spec(models=list(MODELS))
    rows = build(env, env["tmp"] / "both", board, models=MODELS.__getitem__).rows
    assert {r["run"] for r in rows} == {before.id, after.id}


def test_another_label_column_is_refused_and_named(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(renamed, "find_card", lambda ref: find_card(ref, env["catalogs"]))
    data = run(env).record["identity"]["data"]
    card = find_card("lab/Toy-STR@v1", env["catalogs"]).card
    layers = {k: v.model_copy(update={"scheme": "another"}) for k, v in card.layers.items()}
    change_card(env, layers=layers)
    assert current_data(data) == data  # the hash of the run is not one of the card today
    other = [{**d, "card_sha256": "0" * 64} for d in data]
    assert _data_differences(data, other) == ["card"]
    assert _data_differences(data, [{**d, "variant": "x"} for d in data]) == ["variant"]
    assert _data_differences(data, data[:-1]) == ["datasets"]


def test_the_hashes_of_a_renamed_protocol_and_card(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = env["protocol"]
    saved = run(env)
    assert protocol_hashes(old) == {canonical_hash(old.identity())}  # nothing is renamed yet
    data = saved.record["identity"]["data"]
    assert current_data(data) == data and current_data(None) is None
    rename(env, monkeypatch)
    new = env["protocol"]
    assert protocol_hashes(new) == {canonical_hash(p.identity()) for p in (old, new)}
    other = new.model_copy(update={"title": "Another"})
    assert canonical_hash(old.identity()) not in protocol_hashes(other)
    card = find_card("lab/Toy@v1").card
    assert {d["card_sha256"] for d in current_data(data)} == {
        canonical_hash(card.model_dump(mode="json"))
    }


def test_two_runs_across_the_rename_are_compared(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.runs import compare

    as_published(env)
    first = env["store"].get(run(env).id)
    rename(env, monkeypatch)
    second = env["store"].get(second_model(env).id)
    monkeypatch.setattr(compare, "load_protocol", lambda ref: env["protocol"])
    assert _check([first, second]) == []
    second.record["identity"]["protocol"]["prefix"] = "another graph"
    assert any("another copy of the protocol" in p for p in _check([first, second]))
    del second.record["identity"]["protocol"]["prefix"]
    changed = env["protocol"].model_copy(update={"title": "Another"})
    monkeypatch.setattr(compare, "load_protocol", lambda ref: changed)
    assert any("another copy of the protocol" in p for p in _check([first, second]))


def test_a_private_card_with_the_old_name_is_the_same_data(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = run(env).record["identity"]["data"]
    private = env["catalogs"][0]
    rename(env, monkeypatch)
    want = current_data(data)
    monkeypatch.setattr(renamed, "find_card", lambda ref: find_card(ref, [private]))
    monkeypatch.setattr(renamed, "load_names", lambda: Names(renamed={"lab/Toy-STR": "lab/Toy"}))
    (private.parent / NAMES_FILE).write_text(
        yaml.safe_dump({"renamed": {"lab/Toy-STR": "lab/Toy"}}), encoding="utf-8"
    )
    assert find_card("lab/Toy@v1", [private]).card.name == "lab/Toy-STR"
    assert current_data(data) == want != data


def test_the_core_catalog_is_not_needed(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = run(env).record["identity"]["data"]

    def offline() -> Names:
        raise CatalogUnavailableError("offline")

    monkeypatch.setattr(renamed, "load_names", offline)
    assert protocol_hashes(env["protocol"]) == {canonical_hash(env["protocol"].identity())}
    assert current_data(data) == data
