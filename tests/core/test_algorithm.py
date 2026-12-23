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

import pytest
import torch
from _fakes.recipe import on_defaults

from rehearsal.rollout.manager import groups_per_step
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.training.actor import trainer_spec
from rehearsal.training.advantages import compute_advantages
from rehearsal.training.loop import loop_options
from rehearsal.training.objective import PolicyGradient


def _recipe(recipe):
    return on_defaults(
        {
            "runner": {"logger": {"experiment_name": "toy", "log_path": "logs"}},
            "algorithm": {"rollout_epoch": 1},
            "world_model_env": {"total_num_envs": 8},
            "embodiments": {"robodojo": {"env": {"train": {"env_type": "robodojo"}}}},
            "actor": {"model": {"model_type": "_fakes.toy_policy:ToyBackend"}},
        },
        algorithm=recipe,
    )


@pytest.mark.parametrize(
    "recipe, function, count, bootstrap, chunks, reduction, critic",
    [
        ("ppo", "gae", 1, True, "every", "chunk_mean", True),
        (
            "sequence_advantage",
            "sequence_advantage",
            1,
            False,
            "first",
            "chunk_mean",
            True,
        ),
        ("grpo", "grpo", 4, False, "every", "branch_mean", False),
    ],
)
def test_recipe_defaults_reach_sampling_and_training(
    recipe, function, count, bootstrap, chunks, reduction, critic
):
    cfg = _recipe(recipe)
    options = loop_options(cfg)
    assert groups_per_step(cfg) == 8 // count
    assert (
        options.algorithm["advantage_fn"] == f"rehearsal.training.advantages:{function}"
    )
    assert options.algorithm["bootstrap"] is bootstrap
    assert options.algorithm["value_chunks"] == chunks
    assert options.algorithm["reduction"] == reduction
    trainer = trainer_spec(cfg, algorithm_cfg=options.algorithm)
    objective = trainer.loss.build()
    assert isinstance(objective, PolicyGradient)
    assert objective.cfg.critic == options.critic == critic
    assert ("critic" in trainer.optim.groups) is critic


def test_external_advantage_needs_no_registration():
    samples = [
        Sample(
            f"b{branch}",
            (branch,),
            0,
            0,
            [
                ChunkStep(
                    policy_inputs=None,
                    actions=torch.zeros(2, 1),
                    logprob=torch.tensor(-1.0),
                    value=None,
                    reward=float(branch),
                    terminated=chunk == length - 1,
                    truncated=False,
                    policy_version=0,
                )
                for chunk in range(length)
            ],
            embodiment="robodojo",
        )
        for branch, length in enumerate([1, 2, 2, 1, 2, 1, 1, 2])
    ]
    cfg = _recipe("grpo")
    cfg.algorithm.advantage_fn = "_fakes.algorithm:constant"
    cfg.algorithm.group_size = 1
    options = loop_options(cfg)
    estimated = compute_advantages(samples, options.algorithm, critic=options.critic)
    assert torch.equal(estimated.advantages, estimated.valid.float())
    assert estimated.returns is None
    assert estimated.metrics["constant/branches"] == 8.0
    assert set(trainer_spec(cfg).optim.groups) == {"policy"}
