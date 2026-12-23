"""Metrics of the age pack: the cards of this folder, registered in the entry-point group
`tysirai.metrics`, and their scorers (decision 62, item 12).

- `epsilon_error` (apparent age, ChaLearn LAP 2015): per sample `1 - exp(-(x - mu)^2 /
  (2 sigma^2))`, with `mu` and `sigma` the mean and standard deviation of the annotators' votes
  (`label` and `label_std` of the record); a sample with `sigma = 0` scores 0 when `x = mu`
  and 1 otherwise. The prediction is clipped as the protocol says. A sample without a usable
  prediction, or where the prefix found no face, has no value (`missing: excluded`).

Built on: the standard library.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tysirai.eval.protocol import Protocol

__all__ = ["epsilon_error"]


def epsilon_error(protocol: Protocol, records: list[dict[str, Any]]) -> list[float | None]:
    """The epsilon-error of each record, `None` for a record without a usable prediction."""
    out: list[float | None] = []
    for r in records:
        mu, sigma = float(r["label"]), float(r["label_std"])
        if not (math.isfinite(mu) and math.isfinite(sigma)):
            raise ValueError("labels and stds must be finite numbers")
        if sigma < 0:
            raise ValueError("a standard deviation is negative")
        x = r["prediction"]
        if (protocol.prefix_found and not r["found"]) or x is None or not math.isfinite(x):
            out.append(None)
            continue
        if protocol.clip is not None:
            x = min(max(float(x), protocol.clip[0]), protocol.clip[1])
        diff = float(x) - mu
        z = (
            diff / sigma if sigma > 0 else 0.0
        )  # not `sigma**2`: it underflows to 0; z * z goes to inf
        out.append(1 - math.exp(-z * z / 2) if sigma > 0 else float(diff != 0))
    return out
