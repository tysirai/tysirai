"""The records of a generation protocol: sets of samples drawn from the model and compared with
a split of a dataset (#881).

The samples of all sets are drawn by `tysirai.sampling.sample` into one folder, so an
interrupted run draws only what is missing, and a folder of `tysirai sample` with the settings of
the protocol is scored as it is. Set `s` has the seeds `first_seed + s * samples` and following.
Each record is one set: `set`, `first_seed`, `n`, the values of the metrics (`prediction`) and
the ids of the reference samples (`samples`). With `generation.features`, both sides go through
an encoder; the features of the reference are cached as those of frozen nodes
(`tysirai.train.features`).

Built on: torch, the sampler, the feature cache and `tysirai.eval.metrics.generation`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from tysirai.core.model import GraphModel
    from tysirai.eval.protocol import Generation, Protocol

__all__ = ["draw_sets", "encoder_of", "score_generated"]


def encoder_of(spec: Generation) -> GraphModel | None:
    """The model that gives the features, at the version of the protocol."""
    if spec.features is None:
        return None
    from tysirai.api import load

    return load(spec.features.model)


def draw_sets(
    model: GraphModel,
    spec: Generation,
    out: Path,
    *,
    limit: int | None,
    batch_size: int,
    device: str,
    say: Callable[[str], None],
) -> Any:
    """The samples of all sets of the protocol in the folder `out`: those that it lacks are
    drawn. Settings other than those of the protocol are refused."""
    from tysirai.sampling import SamplingError, load_samples, sample

    if (model.generation or {}).get("objective", {}).get("condition"):
        # shortcut: the protocol does not say which classes to draw; add it when a board needs it
        raise SamplingError("a generation protocol cannot draw from a model with a condition yet")
    n = min(spec.samples, limit or spec.samples)
    sample(
        model, out, n=n * spec.sets, first_seed=spec.first_seed, solver=spec.solver,
        steps=spec.steps, batch_size=batch_size, device=device, resume=True, progress=say,
        precision=spec.precision,
    )  # fmt: skip
    return load_samples(out)


def _flat(batches: Iterable[list[torch.Tensor]]) -> torch.Tensor:
    rows = [t.reshape(-1).float() for batch in batches for t in batch]
    if len({len(r) for r in rows}) != 1:
        raise ValueError(
            "the samples differ in size: compare the features of an encoder (`generation.features`)"
        )
    return torch.stack(rows)


def score_generated(
    model: GraphModel,
    protocol: Protocol,
    entry: Any,
    data: Any,
    limit: int | None,
    device: torch.device,
    batch_size: int,
    check: Callable[[list[str]], None],
    kept: list[dict[str, Any]],
    *,
    srcs: list[Any],
    drawn: Any,
    encoder: GraphModel | None,
    say: Callable[[str], None],
) -> tuple[list[dict[str, Any]], None]:
    """The records of the sets of one dataset; `drawn` holds the samples of all sets."""
    from tysirai.data.broken import Place
    from tysirai.eval.metrics.generation import set_metrics
    from tysirai.eval.prefix import EvaluationError, read_batch, to_tensor
    from tysirai.train.features import encoded, source_identity

    spec = protocol.generation
    assert spec is not None
    if len(kept) == spec.sets:
        return kept, None
    (input_name, media), = protocol.inputs.items()  # fmt: skip
    assert model.generation is not None
    if input_name != (reads := model.generation["objective"]["input"]):
        raise EvaluationError(
            f"the protocol feeds {input_name!r}; the model was trained on {reads!r}"
        )
    n = len(data) if limit is None else min(limit, len(data))
    ids = [str(i) for i in data["sample_id"][:n]]
    check(ids)
    array = srcs[0].card.samples.arrays.get(media)
    place = Place.any_of(Place.of(s.card, s.split) for s in srcs)

    def reference() -> Iterable[list[torch.Tensor]]:
        for at in range(0, n, batch_size):
            _, values = read_batch(data, at, n, batch_size, media, array, place)
            yield [to_tensor(v) for v in values]

    def generated(rows: Any) -> Iterable[list[torch.Tensor]]:
        for at in range(0, len(rows), batch_size):
            yield [
                torch.as_tensor(v) if array is not None else to_tensor(v)
                for v in rows[at : at + batch_size]["sample"]
            ]

    if array is not None:
        drawn = drawn.with_format("numpy")
    try:
        if encoder is None or spec.features is None:
            wanted = _flat(reference())
        else:
            output = spec.features.output
            key = {**source_identity(srcs), "media": media, "n": n}
            wanted, cached = encoded(encoder, output, reference(), device, ids=ids, data_id=key)
            say(f"{entry.name}: features of {n} reference samples" + (" from the cache" * cached))
        size = len(drawn) // spec.sets
        if "frechet" in protocol.metrics and min(n, size) <= wanted.shape[1]:
            say(
                f"{entry.name}: warning: {min(n, size)} samples for {wanted.shape[1]} features; "
                "the covariance is singular and the Fréchet distance unreliable"
            )
        records = []
        for s in range(spec.sets):
            rows = generated(drawn.select(range(s * size, (s + 1) * size)))
            found = (
                _flat(rows)
                if encoder is None or spec.features is None
                else encoded(encoder, spec.features.output, rows, device)[0]
            )
            values = set_metrics(wanted, found, protocol.core_metrics)
            records.append(
                {
                    "set": s, "first_seed": spec.first_seed + s * size, "n": size,
                    "prediction": values, "samples": ids,
                }
            )  # fmt: skip
            shown = ", ".join(f"{k} {v:.4g}" for k, v in values.items())
            say(f"{entry.name}: set {s + 1} of {spec.sets}: {shown}")
    except ValueError as exc:
        raise EvaluationError(f"{entry.name}: {exc}") from exc
    return records, None
