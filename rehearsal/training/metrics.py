# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Where a run's step metrics go.

After each update the loop hands that update's scalars to a
:class:`MetricWriter`, keyed by the number of updates completed (the number in
a checkpoint's ``global_step_<N>``). The writer always appends a JSON line to
``<log_path>/metrics.jsonl`` and feeds the backends the recipe names in
``runner.logger.logger_backends``: ``tensorboard`` and ``wandb``.

Only numbers pass. Videos, datasets and checkpoints never reach a backend
through a writer; uploading one is a decision of its own.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from omegaconf import OmegaConf

#: The W&B metric every chart is plotted against.
WANDB_STEP = "logger/step"
WANDB_MODES = (None, "online", "offline", "disabled")


class MetricSink(Protocol):
    """One destination of the step metrics."""

    def log(self, metrics: Mapping[str, float], step: int) -> None: ...

    def close(self, *, failed: bool = False) -> None: ...


class JsonLines:
    """Appends ``{"global_step": step, ...metrics}`` as one line per step."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"global_step": int(step), **metrics}) + "\n")

    def close(self, *, failed: bool = False) -> None:
        del failed


class TensorBoard:
    """Scalars as TensorBoard events under ``directory``, flushed every step."""

    def __init__(self, directory: str | Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        Path(directory).mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(directory))

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, int(step))
        self.writer.flush()

    def close(self, *, failed: bool = False) -> None:
        del failed
        self.writer.close()


class WandbRun:
    """One W&B run owned by this process.

    Charts are plotted against :data:`WANDB_STEP`, so the run's own history
    row may advance freely. Credentials and connection settings are the SDK's
    own (``wandb login``, ``WANDB_API_KEY``, ``WANDB_HTTPS_PROXY``).

    Args:
        directory: Where the SDK keeps the run's files.
        project, name: The run's project and display name.
        config: The resolved recipe, shown with the run.
        mode: ``online``, ``offline``, ``disabled``, or ``None`` to leave it
            to the SDK (``WANDB_MODE``, the login).
        init_timeout: Seconds the SDK may take to start the run.
    """

    def __init__(
        self,
        *,
        directory: str | Path,
        project: str,
        name: str,
        config: Mapping[str, Any],
        mode: str | None = None,
        init_timeout: float = 300.0,
    ) -> None:
        import wandb

        options: dict[str, Any] = {"init_timeout": float(init_timeout)}
        if mode is not None:
            options["mode"] = mode
        settings = wandb.Settings(**options)
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.run = wandb.init(
            project=project,
            name=name,
            config=dict(config),
            settings=settings,
            dir=str(directory),
            reinit="create_new",
        )
        self._closed = False
        try:
            self.run.define_metric(WANDB_STEP)
            self.run.define_metric("*", step_metric=WANDB_STEP)
        except BaseException:
            self.close(failed=True)
            raise

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        self.run.log({**metrics, WANDB_STEP: int(step)}, commit=True)

    def close(self, *, failed: bool = False) -> None:
        """Finish the run once; a failed run is marked as failed."""
        if not self._closed:
            self._closed = True
            self.run.finish(exit_code=1 if failed else 0)


def scalars(metrics: Mapping[str, Any]) -> dict[str, float]:
    """``metrics`` as floats.

    Raises:
        TypeError: A value is not a number.
    """
    result = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"Metric {key!r} is a {type(value).__name__}; step metrics are numbers."
            )
        result[str(key)] = float(value)
    return result


class MetricWriter:
    """Hands each step's metrics to every sink."""

    def __init__(self, sinks: Sequence[MetricSink]) -> None:
        self.sinks = list(sinks)
        self._closed = False

    def log(self, metrics: Mapping[str, Any], step: int) -> None:
        values = scalars(metrics)
        for sink in self.sinks:
            sink.log(values, int(step))

    def close(self, *, failed: bool = False) -> None:
        """Close every sink once; the first failure is raised after all closed."""
        if self._closed:
            return
        self._closed = True
        errors = []
        for sink in self.sinks:
            try:
                sink.close(failed=failed)
            except Exception as error:  # Close the rest before reporting.
                errors.append(error)
        if errors:
            raise errors[0]


def _backends(logger: Any) -> list[str]:
    names = logger.logger_backends
    if names is None:
        return []
    names = [names] if isinstance(names, str) else [str(name) for name in names]
    unknown = sorted(set(names) - {"tensorboard", "wandb"})
    if unknown:
        raise ValueError(
            f"Unsupported runner.logger.logger_backends {unknown}; "
            "the supported backends are tensorboard and wandb."
        )
    return list(dict.fromkeys(names))


def _wandb_options(logger: Any) -> dict[str, Any]:
    mode = logger.wandb_mode
    if mode not in WANDB_MODES:
        raise ValueError("wandb_mode must be null, online, offline or disabled.")
    timeout = logger.wandb_init_timeout
    try:
        seconds = float(timeout)
    except (TypeError, ValueError):
        seconds = math.nan
    if isinstance(timeout, bool) or not (math.isfinite(seconds) and seconds > 0):
        raise ValueError("wandb_init_timeout must be finite and positive.")
    return {
        "mode": mode,
        "init_timeout": seconds,
    }


def metric_writer(cfg: Any) -> MetricWriter:
    """The writer of a recipe: ``metrics.jsonl`` and the backends of
    ``runner.logger``, with their files under ``runner.logger.log_path``.

    Opening W&B starts the run, so this fails before any model loads when
    the connection or the login is wrong.
    """
    logger = cfg.runner.logger
    log_path = Path(str(logger.log_path))
    backends = _backends(logger)
    # Check every option before a backend opens anything.
    wandb_options = _wandb_options(logger) if "wandb" in backends else {}
    sinks: list[MetricSink] = [JsonLines(log_path / "metrics.jsonl")]
    try:
        for backend in backends:
            if backend == "tensorboard":
                sinks.append(TensorBoard(log_path / "tensorboard"))
            else:
                sinks.append(
                    WandbRun(
                        directory=log_path / "wandb",
                        project=str(logger.project_name),
                        name=str(logger.experiment_name),
                        config=OmegaConf.to_container(cfg),
                        **wandb_options,
                    )
                )
    except BaseException:
        MetricWriter(sinks).close(failed=True)
        raise
    return MetricWriter(sinks)
