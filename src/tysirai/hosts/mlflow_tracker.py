"""MLflow backend of the `Tracker` interface: the curves of a training run (#427).

1. One MLflow run per training folder, in the experiment `tysirai` (or `TYSIRAI_MLFLOW_EXPERIMENT`).
   Its id is kept in `<out>/mlflow.json`, so a resumed run logs into the same MLflow run.
2. Where the curves go is MLflow's choice: `MLFLOW_TRACKING_URI` (a tracking server that
   collects the runs of several machines), or else MLflow's local default.
3. Logged: the recipe as parameters, then per step the loss and the learning rate, and per
   epoch the validation scores (`val/<score>`). No checkpoint, sample or dataset image: the run
   folder keeps them (#423, rule 2).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import TracebackType
from typing import Any

EXPERIMENT = "tysirai"
_MAX_VALUE = 6000  # the longest parameter value MLflow stores


class MLflowTracker:
    """Log the curves of the training run of `out` to MLflow."""

    def __init__(self, out: Path, recipe: dict[str, Any]) -> None:
        try:
            from mlflow.tracking import MlflowClient
        except ImportError as exc:
            raise ImportError(f"{exc}; --track mlflow needs the mlflow extra") from None
        self.client = MlflowClient()
        file = out / "mlflow.json"
        if file.is_file():  # a resume: the same MLflow run
            self.run_id = json.loads(file.read_text(encoding="utf-8"))["run_id"]
            self.client.update_run(self.run_id, status="RUNNING")
            return
        name = os.environ.get("TYSIRAI_MLFLOW_EXPERIMENT", EXPERIMENT)
        found = self.client.get_experiment_by_name(name)
        experiment = found.experiment_id if found else self.client.create_experiment(name)
        run = self.client.create_run(experiment, run_name=out.name)
        self.run_id = run.info.run_id
        from mlflow.entities import Param

        params = [Param(k, str(v)[:_MAX_VALUE]) for k, v in sorted(_flat(recipe).items())]
        for start in range(0, len(params), 100):  # MLflow takes 100 parameters per call
            self.client.log_batch(self.run_id, params=params[start : start + 100])
        out.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"run_id": self.run_id}) + "\n", encoding="utf-8")

    def log(self, step: int, values: dict[str, float]) -> None:
        """Log scalar values at a step; a value that is not a finite number is skipped."""
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        metrics = [
            Metric(k, float(v), now, step)
            for k, v in values.items()
            if isinstance(v, int | float) and not isinstance(v, bool) and abs(v) < float("inf")
        ]
        if metrics:
            self.client.log_batch(self.run_id, metrics=metrics)

    def __enter__(self) -> MLflowTracker:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.client.set_terminated(self.run_id, status="FAILED" if kind else "FINISHED")


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    """The leaves of a nested recipe, as `a.b.c` keys; a list is kept whole, as JSON."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    if isinstance(value, list):
        value = json.dumps(value)
    return {prefix[:-1]: value} if prefix else {}
