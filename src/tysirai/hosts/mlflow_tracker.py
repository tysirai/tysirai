"""MLflow backend of the `Tracker` interface: the curves of a training run (#427).

1. One MLflow run per training folder, named after the folder, in the experiment `tysirai` (or
   `TYSIRAI_MLFLOW_EXPERIMENT`). Its id is kept in `<out>/mlflow.json` as soon as the run is
   made, so a resumed run logs into the same MLflow run.
2. The curves go to `MLFLOW_TRACKING_URI` (a tracking server that collects the runs of several
   machines), or else to the database `mlflow.db` of the TysirAI home, the same whatever the
   current folder.
3. Logged: the recipe as parameters, then per step the loss and the learning rate, and per
   epoch the validation scores (`val/<score>`). No checkpoint, sample or dataset image: the run
   folder keeps them (#423, rule 2).
4. The values are buffered and sent in batches, so a remote server does not slow every step.
5. The curves are a side record: once MLflow fails (a server that stops answering), the
   tracker warns once through `say` and logs nothing more, and training goes on, on every
   process alike (`log.jsonl` and `val.jsonl` stay the record).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from tysirai.files import replace
from tysirai.hosts.config import home
from tysirai.hosts.names import redact_text

EXPERIMENT = "tysirai"
_MAX_VALUE = 6000  # the longest parameter value MLflow stores
_BATCH = 1000  # the most metrics MLflow takes in one call
_EVERY = 100  # buffered values sent together


def tracking_uri() -> str:
    """`MLFLOW_TRACKING_URI`, or the database of the TysirAI home."""
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(home() / 'mlflow.db').as_posix()}"


class MLflowTracker:
    """Log the curves of the training run of `out` to MLflow."""

    def __init__(self, out: Path, recipe: dict[str, Any], say: Any = print) -> None:
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient

        if not os.environ.get("MLFLOW_TRACKING_URI"):
            home().mkdir(parents=True, exist_ok=True)
        self.client = MlflowClient(tracking_uri=tracking_uri())
        self.pending: list[Any] = []
        self.say, self.broken = say, False
        file = out / "mlflow.json"
        if file.is_file():  # a resume: the same MLflow run, if it is the run of this folder
            self.run_id = json.loads(file.read_text(encoding="utf-8"))["run_id"]
            run = self.client.get_run(self.run_id)
            if run.info.run_name != out.name:
                raise ValueError(
                    f"{file}: MLflow run {self.run_id} is named {run.info.run_name!r}, "
                    f"not {out.name!r}"
                )
            self.client.update_run(self.run_id, status="RUNNING")
            return
        name = os.environ.get("TYSIRAI_MLFLOW_EXPERIMENT", EXPERIMENT)
        found = self.client.get_experiment_by_name(name)
        if found is not None:
            experiment = found.experiment_id
        else:
            try:
                experiment = self.client.create_experiment(name)
            except MlflowException:  # made meanwhile by another run
                again = self.client.get_experiment_by_name(name)
                if again is None:
                    raise
                experiment = again.experiment_id
        self.run_id = self.client.create_run(experiment, run_name=out.name).info.run_id
        out.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(f".{file.name}.tmp")
        tmp.write_text(json.dumps({"run_id": self.run_id}) + "\n", encoding="utf-8")
        replace(tmp, file)  # kept before anything else, so a retry finds the run
        from mlflow.entities import Param

        try:
            params = [Param(k, str(v)[:_MAX_VALUE]) for k, v in sorted(_flat(recipe).items())]
            for start in range(0, len(params), 100):  # MLflow takes 100 parameters per call
                self.client.log_batch(self.run_id, params=params[start : start + 100])
        except BaseException:
            self.end("FAILED")
            raise

    def log(self, step: int, values: dict[str, float]) -> None:
        """Buffer scalar values at a step; a value that is not a finite number is skipped."""
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        self.pending += (
            [
                Metric(k, float(v), now, step)
                for k, v in values.items()
                if isinstance(v, int | float) and not isinstance(v, bool) and abs(v) < float("inf")
            ]
            if not self.broken
            else []
        )
        if len(self.pending) >= _EVERY:
            self.flush()

    def flush(self) -> None:
        """Send the buffered values."""
        try:
            while self.pending and not self.broken:
                batch, self.pending = self.pending[:_BATCH], self.pending[_BATCH:]
                self.client.log_batch(self.run_id, metrics=batch)
        except Exception as exc:
            self._break(exc)

    def end(self, status: str) -> None:
        """Send what is buffered, then end the run with `status` (FINISHED, FAILED)."""
        self.flush()
        try:
            if not self.broken:
                self.client.set_terminated(self.run_id, status=status)
        except Exception as exc:
            self._break(exc)

    def _break(self, exc: Exception) -> None:
        self.broken, self.pending = True, []
        self.say(
            f"MLflow: {redact_text(str(exc))}; the curves are no longer logged, training goes on"
        )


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
