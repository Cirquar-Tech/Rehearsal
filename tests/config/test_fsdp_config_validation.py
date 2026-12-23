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

"""Run validation fills FSDP defaults and catches incompatible options."""

from _fakes.recipe import named_run
from _paths import REPO_ROOT
from omegaconf import OmegaConf

from rehearsal.config import validate_model_based_cfg

FSDP_COMPONENTS = ("actor",)


def _base_sharding():
    base = OmegaConf.load(REPO_ROOT / "configs/base.yaml")
    return base.actor.fsdp_config.sharding_strategy


def _validated(aloha_config_factory, **kwargs):
    return validate_model_based_cfg(named_run(aloha_config_factory(**kwargs)))


def test_actor_sharding_strategy_is_explicit(aloha_config_factory):
    """A run can opt into FSDP without changing the unsharded default."""
    assert _base_sharding() == "no_shard"
    cfg = _validated(
        aloha_config_factory,
        overrides=["actor.fsdp_config.sharding_strategy=full_shard"],
    )
    assert cfg.actor.fsdp_config.sharding_strategy == "full_shard"
    assert (
        cfg.embodiments.realworld.world_model_env.model.serving.release_memory is True
    )
    assert cfg.actor.fsdp_config.gradient_checkpointing is True
    assert "world_model_trainer" not in cfg
    assert "reward_model_trainer" not in cfg


def test_removed_liger_kernel_option_is_not_materialized(aloha_config_factory):
    """Nothing reads a Liger kernel switch; the option no longer exists."""
    cfg = _validated(aloha_config_factory)
    assert "use_liger_kernel" not in cfg.actor.fsdp_config
