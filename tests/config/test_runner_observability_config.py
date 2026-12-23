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

"""Offline runs save checkpoints by default. Multi-task evaluation stays disabled."""

import logging

import pytest
from omegaconf import OmegaConf

from rehearsal.config import warn_if_run_produces_no_artifacts


def test_config_saves_checkpoints(component_cfg):
    assert int(component_cfg.runner.save_interval) > 0


def test_config_keeps_multitask_evaluation_disabled(component_cfg):
    assert component_cfg.runner.imagined_eval_interval == 0
    assert component_cfg.runner.eval_at_start is False


def test_warning_fires_when_nothing_is_produced(caplog):
    runner_cfg = OmegaConf.create(
        {
            "save_interval": 0,
            "eval_at_start": False,
            "imagined_eval_interval": 0,
            "max_epochs": 50,
        }
    )
    with caplog.at_level(logging.WARNING):
        warn_if_run_produces_no_artifacts(runner_cfg)
    assert "without writing a checkpoint" in caplog.text


@pytest.mark.parametrize(
    "overrides",
    [
        {"save_interval": 1},
        {"imagined_eval_interval": 2},
    ],
)
def test_warning_stays_silent_when_anything_is_produced(overrides, caplog):
    runner_cfg = OmegaConf.create(
        {
            "save_interval": 0,
            "eval_at_start": False,
            "imagined_eval_interval": 0,
            "max_epochs": 50,
            **overrides,
        }
    )
    with caplog.at_level(logging.WARNING):
        warn_if_run_produces_no_artifacts(runner_cfg)
    assert caplog.text == ""


def test_config_carries_no_token_sampling_config(component_cfg):
    """The policy is a flow-matching action expert, not a token decoder.

    ``algorithm.sampling_params`` / ``algorithm.length_params`` are
    autoregressive-generation knobs with no consumer: ``predict_action_batch``
    swallows extra kwargs and ``sample_actions`` takes no temperature. Keeping
    them in a recipe advertises tunables that silently do nothing.
    """

    cfg = component_cfg
    assert "sampling_params" not in cfg.algorithm
    assert "length_params" not in cfg.algorithm
