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

"""Algorithm recipes supply defaults. The driver checks only active operations."""

import pytest
from _fakes.recipe import named_run, on_defaults

from rehearsal.config import check_algorithm, validate_model_based_cfg
from rehearsal.offline_config import validate_rollout_settings
from rehearsal.rollout.manager import groups_per_step


@pytest.mark.parametrize(
    "recipe,estimator,group_size,bootstrap,reduction,value_chunks,critic",
    [
        ("ppo", "gae", 1, True, "chunk_mean", "every", True),
        ("grpo", "grpo", 4, False, "branch_mean", "every", False),
        (
            "sequence_advantage",
            "sequence_advantage",
            1,
            False,
            "chunk_mean",
            "first",
            True,
        ),
    ],
)
def test_recipe_defaults(
    recipe, estimator, group_size, bootstrap, reduction, value_chunks, critic
):
    cfg = on_defaults({}, algorithm=recipe)
    algorithm = cfg.algorithm
    assert algorithm.advantage_fn == f"rehearsal.training.advantages:{estimator}"
    assert algorithm.objective == "rehearsal.training.objective:PolicyGradient"
    assert algorithm.policy_loss_fn is None
    assert algorithm.group_size == group_size
    assert algorithm.bootstrap is bootstrap
    assert algorithm.reduction == reduction
    assert algorithm.value_chunks == value_chunks
    assert algorithm.advantage_normalize_scope == "global"
    assert cfg.actor.model.add_value_head is critic


def test_ppo_can_sample_multiple_branches_and_choose_its_reduction(
    aloha_config_factory,
):
    cfg = aloha_config_factory(
        overrides=[
            "algorithm.group_size=4",
            "algorithm.reduction=branch_mean",
            "algorithm.value_chunks=first",
        ]
    )
    cfg = validate_model_based_cfg(named_run(cfg))
    assert cfg.algorithm.reduction == "branch_mean"
    assert cfg.algorithm.value_chunks == "first"
    assert (
        groups_per_step(cfg)
        == cfg.algorithm.rollout_epoch * cfg.world_model_env.total_num_envs // 4
    )


def test_custom_estimator_owns_its_parameters_and_can_whiten_per_task(
    aloha_config_factory,
):
    cfg = aloha_config_factory(
        overrides=[
            "algorithm=grpo",
            "algorithm.group_size=1",
            "algorithm.advantage_fn=_fakes.algorithm:constant",
            "algorithm.gamma=0.99",
            "algorithm.gae_lambda=null",
            "algorithm.grpo.advantage_epsilon=null",
            "algorithm.normalize_advantages=true",
            "algorithm.advantage_normalize_scope=task",
            "algorithm.filter_rewards=true",
        ]
    )
    cfg = validate_model_based_cfg(named_run(cfg))
    assert cfg.algorithm.group_size == 1
    assert cfg.algorithm.advantage_fn == "_fakes.algorithm:constant"
    assert cfg.algorithm.normalize_advantages
    assert cfg.algorithm.filter_rewards


def test_disabled_normalization_ignores_the_scope():
    cfg = on_defaults({"algorithm": {"advantage_normalize_scope": "custom"}})
    check_algorithm(cfg)
    cfg.algorithm.normalize_advantages = True
    with pytest.raises(ValueError, match="advantage_normalize_scope"):
        check_algorithm(cfg)


def test_unknown_loss_reduction_is_rejected():
    cfg = on_defaults({"algorithm": {"reduction": "unknown"}})
    with pytest.raises(ValueError, match="reduction"):
        check_algorithm(cfg)


@pytest.mark.parametrize("size", [0, -1, True])
def test_sampling_needs_a_positive_group_size(size):
    cfg = on_defaults({"algorithm": {"group_size": size}})
    with pytest.raises(ValueError, match="group_size"):
        validate_rollout_settings(cfg)


def test_bootstrap_requires_a_value_head(aloha_config_factory):
    cfg = aloha_config_factory(overrides=["algorithm=grpo", "algorithm.bootstrap=true"])
    with pytest.raises(ValueError, match="bootstrap"):
        validate_model_based_cfg(named_run(cfg))


def test_value_chunks_is_only_consumed_when_training_a_critic(aloha_config_factory):
    cfg = aloha_config_factory(overrides=["algorithm.value_chunks=unknown"])
    with pytest.raises(ValueError, match="value_chunks"):
        validate_model_based_cfg(named_run(cfg))
    validate_model_based_cfg(named_run(cfg), training=False)
    cfg.actor.model.add_value_head = False
    cfg.algorithm.bootstrap = False
    cfg.algorithm.advantage_fn = "_fakes.algorithm:constant"
    validate_model_based_cfg(named_run(cfg))
