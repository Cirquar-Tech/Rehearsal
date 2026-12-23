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
from _fakes.recipe import compose_case, named_run
from omegaconf import OmegaConf

from rehearsal.critics.qwen.config import CriticConfig
from rehearsal.embodiment_config import resolve_config
from rehearsal.policies.openpi.backend import OpenPIBackend
from rehearsal.training.actor import trainer_spec


@pytest.mark.parametrize(
    "body, algorithm, critic",
    [
        ("aloha", "ppo", True),
        ("robodojo", "ppo", True),
        ("robocasa", "grpo", False),
    ],
)
def test_trainer_spec_reads_the_actor_and_algorithm(body, algorithm, critic):
    cfg = compose_case(body, algorithm)
    spec = trainer_spec(resolve_config(named_run(cfg)))
    assert spec.backend == "openpi"
    assert (
        spec.embodiments
        == tuple(spec.model_cfg.embodiments)
        == (cfg.env.train.env_type,)
    )
    expected = {"policy": ("actor", cfg.actor.optim.lr)}
    if critic:
        expected["critic"] = ("critic", cfg.actor.optim.value_lr)
        expected["critic_backbone"] = ("critic", cfg.actor.model.critic.backbone_lr)
    assert spec.optim.groups == expected
    assert spec.optim.betas == (cfg.actor.optim.adam_beta1, cfg.actor.optim.adam_beta2)
    assert spec.optim.clip_grad == cfg.actor.optim.clip_grad
    assert spec.gradient_checkpointing is cfg.actor.fsdp_config.gradient_checkpointing
    assert spec.reshard_after_forward is cfg.actor.fsdp_config.reshard_after_forward
    assert "attn_implementation" not in spec.model_cfg.openpi
    assert spec.seed == cfg.actor.seed


def test_openpi_shares_the_widest_loss_mask_without_changing_member_widths():
    members = OmegaConf.create(
        {
            "bajie": {"openpi": {"action_env_dim": 11}},
            "unitree": {"openpi": {"action_env_dim": 18}},
        }
    )
    model = OpenPIBackend().model_config(members)
    assert model.openpi.action_env_dim == 18
    assert model.embodiments.bajie.openpi.action_env_dim == 11
    assert model.embodiments == members


@pytest.mark.parametrize(
    "override",
    [
        "~actor.model.critic.backbone_lr",
        "actor.model.critic.backbone_lr=3e-5",
    ],
)
def test_qwen_backbone_lr_matches_the_critic_config(override):
    cfg = compose_case("robodojo", "ppo", overrides=[override])
    critic = CriticConfig.from_mapping(cfg.actor.model.critic)
    assert trainer_spec(resolve_config(named_run(cfg))).optim.groups[
        "critic_backbone"
    ] == (
        "critic",
        critic.backbone_lr,
    )


def test_external_critic_uses_value_lr_by_default():
    cfg = compose_case(
        "robodojo",
        overrides=[
            "critic=custom",
            "actor.model.critic.type=_fakes.critic:StateCriticBackend",
            "actor.optim.value_lr=7e-5",
        ],
    )
    groups = trainer_spec(resolve_config(named_run(cfg))).optim.groups
    assert groups["critic_backbone"] == groups["critic"] == ("critic", 7e-5)


@pytest.mark.parametrize("strategy", ["full_shard", "no_shard"])
def test_trainer_uses_the_selected_sharding_strategy(strategy):
    cfg = compose_case(
        "robodojo", overrides=[f"actor.fsdp_config.sharding_strategy={strategy}"]
    )
    assert trainer_spec(resolve_config(named_run(cfg))).sharding == strategy


def test_unsupported_sharding_strategies_are_rejected():
    cfg = compose_case(
        "robodojo", overrides=["actor.fsdp_config.sharding_strategy=hybrid_shard"]
    )
    with pytest.raises(ValueError, match="hybrid_shard"):
        trainer_spec(resolve_config(named_run(cfg)))
