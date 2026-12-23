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

"""Step metrics reach the JSON lines file, TensorBoard and W&B as numbers."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rehearsal.embodiment_config import resolve_config, save_configs
from rehearsal.examples import compose_example
from rehearsal.training import metrics as module
from rehearsal.training.metrics import (
    JsonLines,
    MetricWriter,
    TensorBoard,
    metric_writer,
    scalars,
)


@pytest.fixture
def fake_wandb(monkeypatch):
    """A stand-in SDK: no service starts and the global run is never used."""
    sdk = ModuleType("wandb")
    sdk.runs = []
    sdk.setup = Mock()
    sdk.Settings = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    sdk.log = Mock(side_effect=AssertionError("Do not call global wandb.log."))
    sdk.finish = Mock(side_effect=AssertionError("Do not call global wandb.finish."))

    def init(**kwargs):
        del kwargs
        run = Mock(spec=["define_metric", "log", "finish"])
        sdk.runs.append(run)
        return run

    sdk.init = Mock(side_effect=init)
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    return sdk


def recipe(tmp_path, **logger):
    return OmegaConf.create(
        {
            "seed": 1,
            "embodiments": {"robodojo": {}},
            "runner": {
                "logger": {
                    "log_path": str(tmp_path / "run"),
                    "project_name": "rehearsal-test",
                    "experiment_name": "exp",
                    "logger_backends": [],
                    "wandb_mode": None,
                    "wandb_init_timeout": 300,
                    **logger,
                }
            },
        }
    )


def test_metrics_must_be_numbers():
    values = scalars({"a": 1, "b": np.float32(0.5), "c": 2.5})
    assert values == {"a": 1.0, "b": 0.5, "c": 2.5}
    assert all(type(value) is float for value in values.values())
    for value in ("video.mp4", torch.zeros(()), True, None, [1.0]):
        with pytest.raises(TypeError, match="'bad'"):
            scalars({"bad": value})


def test_without_backends_a_run_writes_json_lines_only(tmp_path):
    writer = metric_writer(recipe(tmp_path))
    writer.log({"train/loss": 0.5, "rollout/branches": 8}, 1)
    writer.log({"train/loss": 0.25}, 2)
    writer.close()
    writer.close()
    lines = (tmp_path / "run/metrics.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"global_step": 1, "train/loss": 0.5, "rollout/branches": 8.0},
        {"global_step": 2, "train/loss": 0.25},
    ]
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["metrics.jsonl"]
    # A resumed run appends.
    JsonLines(tmp_path / "run/metrics.jsonl").log({"train/loss": 0.1}, 3)
    assert len((tmp_path / "run/metrics.jsonl").read_text().splitlines()) == 3


def test_toy_logs_locally_even_with_wandb_online(tmp_path, fake_wandb, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "online")
    cfg = resolve_config(compose_example("robodojo/toy"))
    cfg.runner.logger.log_path = str(tmp_path)

    writer = metric_writer(cfg)
    writer.log({"train/loss": 0.5}, 1)
    writer.close()

    fake_wandb.init.assert_not_called()
    assert not (tmp_path / "wandb").exists()
    assert (tmp_path / "metrics.jsonl").is_file()
    assert any((tmp_path / "tensorboard").glob("events.out.tfevents.*"))


def test_tensorboard_events_can_be_read_back(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    writer = metric_writer(recipe(tmp_path, logger_backends="tensorboard"))
    assert isinstance(writer.sinks[1], TensorBoard)
    writer.log({"train/loss": 0.5}, 1)
    writer.log({"train/loss": 0.25}, 2)
    # Each step is on disk before the run ends.
    events = EventAccumulator(str(tmp_path / "run/tensorboard"))
    events.Reload()
    assert [(e.step, e.value) for e in events.Scalars("train/loss")] == [
        (1, 0.5),
        (2, 0.25),
    ]
    writer.close()
    assert len((tmp_path / "run/metrics.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("mode", [None, "online", "offline", "disabled"])
def test_wandb_run_uses_private_settings_and_its_own_step(tmp_path, fake_wandb, mode):
    cfg = recipe(
        tmp_path,
        logger_backends=["wandb"],
        wandb_mode=mode,
        wandb_init_timeout=125.5,
    )
    writer = metric_writer(cfg)

    kwargs = fake_wandb.init.call_args.kwargs
    assert kwargs["project"] == "rehearsal-test" and kwargs["name"] == "exp"
    assert kwargs["config"] == OmegaConf.to_container(cfg, resolve=True)
    assert Path(kwargs["dir"]) == tmp_path / "run/wandb"
    assert Path(kwargs["dir"]).is_dir()
    assert kwargs["reinit"] == "create_new"
    settings = fake_wandb.Settings.call_args.kwargs
    assert settings["init_timeout"] == 125.5
    assert settings.get("mode") == mode
    assert set(settings) <= {"init_timeout", "mode"}
    run = fake_wandb.runs[0]
    run.define_metric.assert_has_calls(
        [call("logger/step"), call("*", step_metric="logger/step")]
    )

    writer.log({"train/loss": 0.5}, 3)
    run.log.assert_called_once_with({"train/loss": 0.5, "logger/step": 3}, commit=True)
    writer.close()
    writer.close()
    run.finish.assert_called_once_with(exit_code=0)
    fake_wandb.log.assert_not_called()
    fake_wandb.finish.assert_not_called()


def test_a_failed_run_is_marked_failed(tmp_path, fake_wandb):
    writer = metric_writer(recipe(tmp_path, logger_backends=["wandb"]))
    assert fake_wandb.Settings.call_args.kwargs["init_timeout"] == 300.0
    writer.close(failed=True)
    fake_wandb.runs[0].finish.assert_called_once_with(exit_code=1)


def test_options_are_checked_before_any_backend_opens(tmp_path, fake_wandb):
    with pytest.raises(ValueError, match=r"\['swanlab'\]"):
        metric_writer(recipe(tmp_path, logger_backends=["wandb", "swanlab"]))
    with pytest.raises(ValueError, match="wandb_mode"):
        metric_writer(
            recipe(
                tmp_path, logger_backends=["tensorboard", "wandb"], wandb_mode="dryrun"
            )
        )
    for timeout in (0, -1, "soon", float("inf"), True):
        with pytest.raises(ValueError, match="wandb_init_timeout"):
            metric_writer(
                recipe(tmp_path, logger_backends=["wandb"], wandb_init_timeout=timeout)
            )
    fake_wandb.init.assert_not_called()
    assert not (tmp_path / "run/tensorboard").exists()


def test_a_backend_that_fails_to_open_closes_the_ones_before_it(
    tmp_path, fake_wandb, monkeypatch
):
    closed = []

    class Board:
        def __init__(self, directory):
            del directory

        def close(self, *, failed=False):
            closed.append(failed)

    monkeypatch.setattr(module, "TensorBoard", Board)
    fake_wandb.init.side_effect = RuntimeError("no network")
    with pytest.raises(RuntimeError, match="no network"):
        metric_writer(recipe(tmp_path, logger_backends=["tensorboard", "wandb"]))
    assert closed == [True]


def test_every_sink_closes_even_if_one_fails():
    first, second = Mock(), Mock()
    first.close.side_effect = RuntimeError("first")
    writer = MetricWriter([first, second])
    with pytest.raises(RuntimeError, match="first"):
        writer.close()
    second.close.assert_called_once_with(failed=False)
    with pytest.raises(TypeError):
        writer.log({"video": object()}, 1)
    first.log.assert_not_called()


def test_wandb_receives_the_saved_run_without_rebuilding_member_defaults(
    tmp_path, fake_wandb
):
    from _fakes.mixed import compose_mixed

    raw = compose_mixed()
    raw.runner.logger.log_path = str(tmp_path)
    raw.runner.logger.logger_backends = ["wandb"]
    raw.actor.micro_batch_size = "${actor.model.action_dim}"
    cfg = resolve_config(raw)
    save_configs(cfg, tmp_path)
    metric_writer(cfg).close()
    saved = OmegaConf.load(tmp_path / "config.yaml")
    assert fake_wandb.init.call_args.kwargs["config"] == OmegaConf.to_container(saved)
    assert saved.actor.micro_batch_size == 7
    assert saved.embodiments.realworld.actor.model.action_dim == 14
